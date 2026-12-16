"""Offline training on measured follower/image transitions."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .pinn import ImagePINN, loss_terms
from .records import RECORDING_VERSION, arm_for_recording, servo_point_count, validate_setup

FIELDS = ("s0", "z0", "tcp_xyz_m", "v_cam", "dt_s", "s1", "z1")
LOSS_NAMES = ("data", "physics", "initial", "jacobian")
DEFAULT_WEIGHTS = (1.0, 0.10, 1.0)
DEFAULT_JACOBIAN_WEIGHT = 0.05
COLLOCATION_POINTS = 2


def load_data(
    paths: list[Path], expected: dict[str, Any] | None = None, *, urdf_path: Path | None = None
) -> tuple[dict[str, Any], TensorDataset]:
    """Read measured transitions and validate their shapes and experiment setup."""
    samples: list[dict[str, Any]] = []
    arm = None
    for path in paths:
        with path.open(encoding="utf-8") as file:
            first_line = file.readline()
            if not first_line.strip():
                raise ValueError(f"Missing recording header in {path}.")
            header = json.loads(first_line)
            version = header["version"]
            if version not in (1, RECORDING_VERSION):
                raise ValueError(f"Unsupported data format in {path}")
            if expected is None:
                expected = header["setup"]
            validate_setup(expected, header["setup"])
            for line in file:
                if not line.strip():
                    continue
                sample = json.loads(line)
                if version == 1:
                    q = np.asarray(sample.get("q_rad"), dtype=float)
                    if q.shape != (7,) or not np.isfinite(q).all():
                        raise ValueError(f"Malformed field q_rad in {path}.")
                    if arm is None:
                        arm = arm_for_recording(expected, urdf_path)
                    sample["tcp_xyz_m"] = arm.fk(q)[1]
                samples.append(sample)
    if not samples or expected is None:
        files = ", ".join(str(path) for path in paths)
        raise ValueError(
            f"No usable transitions in {files}. In teach --record, engage the leader with C and move "
            "with all target points visible until the recorded transition count increases."
        )
    corners = servo_point_count(expected)
    shapes = [(corners, 2), (corners,), (3,), (6,), (), (corners, 2), (corners,)]
    arrays = [np.array([row[field] for row in samples], dtype=np.float32) for field in FIELDS]
    for field, array, shape in zip(FIELDS, arrays, shapes, strict=True):
        if array.shape[1:] != shape or not np.isfinite(array).all():
            raise ValueError(f"Malformed field {field}")
    if (arrays[1] <= 0).any() or (arrays[6] <= 0).any() or (arrays[4] <= 0).any():
        raise ValueError("Training depth and time intervals must be positive.")
    arrays[4] = arrays[4][:, None]
    return expected, TensorDataset(*(torch.from_numpy(array) for array in arrays))


def train(
    kind: str,
    paths: list[Path],
    validation: list[Path],
    output: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    weights: tuple[float, float, float],
    seed: int,
    device: str,
    urdf_path: Path | None = None,
    *,
    jacobian_weight: float = DEFAULT_JACOBIAN_WEIGHT,
) -> None:
    """Fit the PINN and save its weights, loss history and recording provenance."""
    if output.exists():
        raise FileExistsError(output)
    if len({p.resolve() for p in [*paths, *validation]}) != len(paths) + len(validation):
        raise ValueError("Each recording must appear once, in training or validation.")
    loss_weights = np.array((*weights, jacobian_weight))
    if (
        not np.isfinite(loss_weights).all()
        or (loss_weights < 0).any()
        or not (loss_weights[[0, 1, 3]] > 0).any()
    ):
        raise ValueError(
            "Loss weights must be finite and non-negative, with positive data, physics, or Jacobian weight."
        )
    torch.manual_seed(seed)
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    setup, training = load_data(paths, urdf_path=urdf_path)
    loader = DataLoader(training, batch_size=batch_size, shuffle=True)
    val_loader = None
    if validation:
        _, val = load_data(validation, setup, urdf_path=urdf_path)
        val_loader = DataLoader(val, batch_size=batch_size)

    model = ImagePINN(kind, servo_point_count(setup)).to(device)
    focal = torch.tensor(setup["camera"]["k"], device=device, dtype=torch.float32).reshape(3, 3).diag()[:2]
    if not torch.isfinite(focal).all() or (focal <= 0).any():
        raise ValueError("Training camera focal lengths must be finite and positive.")
    strata = torch.arange(COLLOCATION_POINTS, device=device, dtype=torch.float32)[:, None, None]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_state = None
    best_score = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, epochs + 1):
        results = {}
        for split, batches in [("train", loader), ("validation", val_loader)]:
            if batches is None:
                continue
            is_training = split == "train"
            model.train(is_training)
            totals = np.zeros(len(LOSS_NAMES))
            error_sum = 0.0
            for batch in batches:
                batch = tuple(t.to(device) for t in batch)
                t = batch[4]
                offset = torch.rand((COLLOCATION_POINTS, *t.shape), device=device) if is_training else 0.5
                t_physics = t * (strata + offset) / COLLOCATION_POINTS
                with torch.set_grad_enabled(is_training):
                    losses, squared_error = loss_terms(model, batch, t_physics, focal)
                    loss = sum(weight * term for weight, term in zip(loss_weights, losses, strict=True))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss.")
                if is_training:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                    optimizer.step()
                totals += np.array([term.item() for term in losses]) * len(t)
                error_sum += squared_error.item() * len(t)
            parts = totals / len(batches.dataset)
            rmse = (error_sum / len(batches.dataset)) ** 0.5
            results[split] = dict(zip(LOSS_NAMES, parts.tolist(), strict=True))
            results[split].update(total=float(parts @ loss_weights), rmse_px=rmse)
            if (split == "validation" and rmse < best_score) or (val_loader is None and epoch == epochs):
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                best_score, best_epoch = rmse, epoch
        history.append({"epoch": epoch, **results})
        print(json.dumps(history[-1]), flush=True)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        torch.save(
            {
                "version": 2,
                "kind": kind,
                "corners": model.corners,
                "state_input": model.state_input,
                "setup": setup,
                "state": best_state,
                "history": history,
                "best_epoch": best_epoch,
                "weights": dict(zip(LOSS_NAMES, loss_weights.tolist(), strict=True)),
                "collocation_points": COLLOCATION_POINTS,
                "seed": seed,
                "train_paths": [str(p) for p in paths],
                "validation_paths": [str(p) for p in validation],
            },
            file,
        )


def load_checkpoint(path: Path) -> tuple[ImagePINN, dict[str, Any]]:
    """Restore an inference model and the setup used during training."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    version = checkpoint["version"]
    if version not in (1, 2):
        raise ValueError(f"Unsupported checkpoint format in {path}")
    model = ImagePINN(
        checkpoint["kind"], checkpoint["corners"], checkpoint.get("state_input", "q_rad"), legacy=version == 1
    )
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint["setup"]
