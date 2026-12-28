"""Offline, post-leveling wrist comparison. No policy, hardware, or saved controller changes.

Run from the repo root with OPENARM_URDF set:
python -m openarm_src.grasp.sim_compare --jobs 6 --seeds 20
"""

from __future__ import annotations

import argparse
import csv
import logging
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .detector import Box, Detection
from .kinematics import ArmModel
from .servo import CAMERA_RESERVE_M, ArmGraspServo, GeometricTarget, Intrinsics, Phase, ServoConfig

HERE = Path(__file__).resolve().parent
TRACE = HERE / "runs/20261228_001820/right_trace.csv"
CAM = Intrinsics(215.0, 215.0, 212.0, 120.0)
WH = (424, 240)
FPS = 30
METHODS = ("base", "width", "world", "reject", "visual", "width+reject", "fusion", "fusion+visual")
CASES = (
    "clean",
    "depth",
    "pitch",
    "both",
    "bursts",
    "shift",
    "occlude",
    "bias",
    "edge",
    "ideal_width",
    "lost_edges",
    "obstacle",
)
# Scores use ground truth. Estimators only receive image features, depth, and measured q.
TARGET = GeometricTarget.from_camera(CAM, WH, "bottle", 0.10, False)


def load_trace(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Extract post-jump depth change and pitch samples from the right-wrist run."""
    with path.open() as f:
        frames = {int(r["frame"]): r for r in csv.DictReader(f) if r["frame"]}
    # Use the change from the last five near-surface samples as a disturbance,
    # not as ground-truth range. Resample by frame ID, not by row number.
    ids = np.array(sorted(frames))
    samples = np.arange(381, ids[-1] + 1)
    depth = np.array([float(frames[i]["z"]) for i in ids])
    pitch = np.array([float(frames[i]["pitch_deg"]) for i in ids])
    return (
        np.interp(samples, ids, depth) - np.median(depth[(ids >= 376) & (ids <= 380)]),
        np.interp(samples, ids, pitch),
    )


def finger_features(
    forward: float, lateral: float, radius: float, opening: float, noise: np.ndarray
) -> tuple[float, float]:
    """Rectified pinhole scanline. Project cylinder tangents and both inner finger edges.

    Returns angular half-width sine and the smaller left/right clearance in pixels.
    Does not give physical distance, diameter or TCP error to the controller.
    """
    theta = np.arctan2(lateral, forward)
    alpha = np.arcsin(np.clip(radius / np.hypot(lateral, forward), 0.0, 0.999))
    left, right = CAM.fx * np.tan([theta - alpha, theta + alpha]) + noise[:2]
    finger_l, finger_r = CAM.fx * np.array([-opening, opening]) / (0.080 * 2) + noise[2:]
    return float(np.sin((np.arctan(right / CAM.fx) - np.arctan(left / CAM.fx)) / 2)), float(
        min(left - finger_l, finger_r - right)
    )


class ComparisonServo(ArmGraspServo):
    """Adapt only the observed center/radius. The production servo makes motion and close decisions."""

    def __init__(self, model: ArmModel, method: str) -> None:
        """Keep each variant isolated from the production controller and other trials."""
        super().__init__("right", model, TARGET, CAM, WH, ServoConfig())
        self.method = method
        self.history: deque[np.ndarray] = deque(maxlen=25)
        self.surfaces: deque[np.ndarray] = deque(maxlen=7)
        self.reference: np.ndarray | None = None
        self.visual: tuple[float, float] | None = None
        self.raw_depth = 0.0
        self.rejects = 0

    def _check_range(self, det: Detection, pixel: np.ndarray, depth: float) -> bool:
        # Corrected estimates must never replace the raw camera/obstacle check.
        return super()._check_range(det, pixel, self.raw_depth)

    def _pick_locked(
        self, cands: list[tuple[Box, float]], q: np.ndarray, gate_m: float
    ) -> tuple[tuple[Box, float, np.ndarray, np.ndarray] | None, float | None]:
        pick, lock = super()._pick_locked(cands, q, gate_m)
        if pick is None:
            return None, lock
        box, z, uv, surface = pick
        self.raw_depth = z
        if self.method == "base":
            return pick, lock
        rot, pos = self.model.fk(q)
        cam = (pos + rot @ TARGET.cam_p_tcp)[:2]
        ray = surface[:2] - cam
        gap = float(np.linalg.norm(ray))
        direction = ray / gap
        radius = box.size[0] * z / (2 * CAM.fx)
        center = surface[:2] + direction * radius
        if self.reference is None:
            if gap > 0.092 or len(self.history) < 12:
                sine = self.visual[0] if self.visual else np.nan
                self.history.append(np.r_[center, radius, gap * sine / (1 - sine)])
                self.surfaces.append(surface[:2])
                return pick, lock
            self.reference = np.nanmedian(np.array(self.history), axis=0)

        # All strategies use the *current* image bearing for lateral feedback.
        ref = self.reference
        world_range = float((ref[:2] - cam) @ direction)
        scale = gap / z
        estimated_gap = gap
        fixed = self.method in ("width", "width+reject", "fusion", "fusion+visual")
        if self.method == "world":
            # Only the axial center is locked. Solve for z retaining the observed angular width.
            estimated_gap = world_range / (1 + radius / gap)
        if self.method in ("reject", "width+reject", "fusion", "fusion+visual"):
            # Innovations are relative to camera motion, not to the prior raw depth.
            prediction = float((np.median(np.array(self.surfaces), axis=0) - cam) @ direction)
            if abs(gap - prediction) > 0.008:
                self.rejects += 1
                estimated_gap = prediction
            else:
                self.surfaces.append(surface[:2])
            if self.method.startswith("fusion"):
                estimated_gap = 0.5 * estimated_gap + 0.5 * (world_range - ref[2])
        if self.method == "visual" or (self.method == "fusion+visual" and self.visual is not None):
            # Use relative projected edges as an independent closure cue. Require both
            # fingers to straddle the observed object, with a 2 px margin near contact.
            if self.visual is None:
                return None, lock
            sine, margin = self.visual
            visual_range = ref[3] / max(sine, 0.01)
            if visual_range < 0.095 and margin < 2:
                return None, lock
            if self.method == "visual":
                estimated_gap = visual_range - ref[3]
            else:
                estimated_gap = 0.5 * estimated_gap + 0.5 * (visual_range - ref[2])
        corrected = estimated_gap / scale
        if corrected <= 0:
            return None, lock
        if fixed or self.method == "visual":
            r = ref[3] if self.method == "visual" else ref[2]
            half = CAM.fx * r / corrected
            box = Box(uv[0] - half, box.y0, uv[0] + half, box.y1, box.score)
        return (box, corrected, uv, self._box_point_w(uv, corrected, q)), lock


def render_wrist(
    rotation: np.ndarray,
    toward: np.ndarray,
    radius: float,
    opening: float,
    noise: np.ndarray,
    missing: bool,
    box: Box,
) -> np.ndarray:
    """Synthetic RGB pads and a bottle mask. Exercise production pixel extraction, including missing pads."""
    rgb = np.full((*WH[::-1], 3), 200, dtype=np.uint8)
    # Intersect the cylinder tangent planes with the horizontal scanline at the pads.
    ray = rotation[:2] @ CAM.backproject(CAM.cx, round(0.61 * WH[1]), 1.0)
    angle = np.arctan2(toward[1], toward[0])
    delta = np.arcsin(radius / np.linalg.norm(toward))
    tangents = angle + np.array([-delta, delta])
    normals = np.column_stack((-np.sin(tangents), np.cos(tangents)))
    bounds = np.sort(CAM.cx - CAM.fx * (normals @ ray) / (normals @ rotation[:2, 0])) + noise[:2]
    lo, hi = np.rint(np.clip(bounds, 0, WH[0] - 1)).astype(int)
    box.mask = np.zeros(WH[::-1], dtype=bool)
    box.mask[: round(box.y1) + 1, lo : hi + 1] = True
    if not missing:
        left, right = np.rint(CAM.cx + CAM.fx * np.array([-opening, opening]) / 0.16 + noise[2:]).astype(int)
        rgb[110:, : left + 1] = 20
        rgb[110:, right:] = 20
    return rgb


def trial(
    model: ArmModel,
    method: str,
    case: str,
    seed: int,
    noise_profile: tuple[np.ndarray, np.ndarray],
    steps: int,
    tol_mm: float,
) -> dict:
    """Forward model, distinct from the estimator. Each method receives the same seed."""
    rnd = np.random.default_rng(20261228 + seed)
    radius = rnd.uniform(0.027, 0.033)
    opening = rnd.uniform(0.079, 0.084)
    lateral = rnd.uniform(-0.008, 0.008)
    initial = rnd.uniform(0.073, 0.087)
    bias = rnd.choice([-1.0, 1.0]) * rnd.uniform(0.002, 0.004) if case == "bias" else 0.0
    shift = rnd.choice([-1.0, 1.0]) * 0.006 if case == "shift" else 0.0
    edge_bias = rnd.choice([-1.0, 1.0]) * 5 if case == "edge" else 0.0
    noise = rnd.normal(size=(steps, 9))
    depth_error, pitch = noise_profile
    if method in ("deployed", "tcp", "pinn"):
        config = ServoConfig(bottle_fusion=True, tcp_finish=method != "deployed",
                             pinn_seed=124 if method == "pinn" else 0, pinn_shadow=False)
        servo = ArmGraspServo("right", model, TARGET, CAM, WH, config)
    else:
        servo = ComparisonServo(model, method)
    servo.cfg.tol_m = tol_mm / 1000
    # Post-leveling right wrist. The TCP used here is the controller's nominal pinch center.
    obs = np.array([-30.0, 0.0, 0.0, 85.0, 0.0, 0.0, 35.0])
    q = model.deg_to_q(obs)
    rot, start = model.fk(q)
    center = start + rot[:, 2] * initial + rot[:, 1] * lateral
    grip = -62.0
    servo._enter(Phase.SERVO, 0.0, obs, grip)
    servo._pitch_trim_deg = 2.0
    onset = None
    min_gap = np.inf
    min_axial = np.inf
    close_error = np.nan
    confirmed = False
    waits = 0
    at_confirmation = np.nan
    threshold = {"range_pause": 0.008, "pitch_sag": 0.027}.get(case, 0.009)
    for frame, n in enumerate(noise):
        rot, pos = model.fk(q)
        axis = rot[:2, 2].copy()
        axis /= np.linalg.norm(axis)
        side = np.array([-axis[1], axis[0]])
        tcp_error = center - pos
        axial = float(tcp_error[:2] @ axis)
        if onset is None and axial <= threshold:
            onset = frame
            center[:2] += shift * axis
            tcp_error = center - pos
            axial += shift
        k = -1 if onset is None else frame - onset
        cam = pos + rot @ TARGET.cam_p_tcp + np.r_[bias * axis, 0.0]
        toward = center[:2] - cam[:2]
        dist = np.linalg.norm(toward)
        gap = dist - radius
        min_gap = min(min_gap, gap)
        min_axial = min(min_axial, axial)
        # Observe a cropped upright bottle on the image row of the logged centroid.
        v = np.clip(109 - (gap - 0.06) * 330, 72, 115) + n[0] * 0.6
        normal = np.r_[-toward[1], toward[0], 0.0]
        rc = rot @ TARGET.r_tcp_cam
        line = normal @ rc
        u = CAM.cx - CAM.fx * (line[1] * (v - CAM.cy) / CAM.fy + line[2]) / line[0]
        z_true = gap / np.linalg.norm((rc @ CAM.backproject(u, v, 1.0))[:2])
        u += 0.6 * n[1]
        z = z_true + 0.00065 * n[2]
        if k >= 0 and case in (
            "depth",
            "both",
            "shift",
            "occlude",
            "bias",
            "edge",
            "ideal_width",
            "lost_edges",
        ):
            z += depth_error[min(k, len(depth_error) - 1)]
        if case == "bursts" and frame % 19 in (4, 5, 6):
            z += 0.024
        # Observed 001820 apparent diameter falls from ~61 to ~54 mm before the jump.
        factor = np.clip(0.90 + 2.1 * (gap - 0.060), 0.88, 1.025)
        if case == "ideal_width":
            factor = 1.0
        half = radius * factor * CAM.fx / z_true + 0.7 * n[3]
        det_box = Box(u - half, 0, u + half, 2 * v, 0.95)
        edges = n[4:8] * 1.1
        if k >= 0:
            edges[:2] += np.array([-edge_bias, edge_bias])
        missing = k >= 0 and (case == "lost_edges" or (case == "occlude" and k % 10 < 6))
        rgb = None
        if isinstance(servo, ComparisonServo):
            servo.visual = (
                None
                if missing
                else finger_features(float(toward @ axis), float(toward @ side), radius, opening, edges)
            )
        else:
            rgb = render_wrist(rc, toward, radius, opening, edges, missing, det_box)
        depth = np.full(WH[::-1], z, dtype=np.float32)
        if case == "blind" and gap <= 0.070:
            depth[:, 50:-50] = 0.0
        # 003811: foreground trips at frames 451, 452 and 455 after an 8 mm approach.
        if (case == "obstacle" and k >= 0) or (case == "range_pause" and k in (0, 1, 4)):
            depth[4:12, 4:12] = 0.032
        det = Detection("wrist_right", frame, 0.0, [det_box], depth, rgb=rgb)
        if frame == 0:
            servo._lock_w = servo._box_point_w(det_box.center, z, q)
        cmd = servo.update(model.q_to_deg(q), grip, det, 1 / FPS, frame_age_s=0.055)
        waits += int(servo.motion_paused or servo._waiting_for_wrist or servo.waiting_for_track)
        if cmd is None:
            raise RuntimeError("unexpected handback")
        if servo.phase == Phase.CLOSE and servo._reached and np.isnan(at_confirmation):
            at_confirmation = float(np.linalg.norm(tcp_error))
        if cmd["right_gripper.pos"] > grip + 0.01:
            close_error = float(np.linalg.norm(tcp_error))
            confirmed = True
            break
        grip = cmd["right_gripper.pos"]
        q = model.deg_to_q([cmd[f"right_joint_{i}.pos"] for i in range(1, 8)])
        # The external load persists even when the controller drops its trim.
        q[6] -= np.deg2rad(2.0)
        p = -0.35 + 0.10 * n[8]
        if k >= 0 and case == "pitch_sag":
            # 004554 showed persistent pitch near -1.3 degrees. The exact
            # joint loads are unknown. Split the residual over two pitch axes.
            q[3] -= np.deg2rad(0.65)
            p = -0.65 + 0.04 * n[8]
        if k >= 0 and case in ("pitch", "both"):
            p = pitch[min(k, len(pitch) - 1)]
        q[6] += np.deg2rad(p)
    ok = confirmed and close_error < 0.003 and min_gap > CAMERA_RESERVE_M and case != "obstacle"
    handoff = next((row for row in servo.trace if row.get("tcp_lock")), {})
    return {
        "case": case,
        "seed": seed,
        "method": method,
        "tol_mm": tol_mm,
        "close": int(confirmed),
        "ok": int(ok),
        "bad_close": int(confirmed and not ok),
        "time_s": round(frame / FPS, 3),
        "waits": waits,
        "plan_mm": handoff.get("tcp_plan_mm"),
        "lock_gap_mm": handoff.get("camera_range_mm"),
        "lock_z_m": handoff.get("z"),
        "last_reason": servo.reason,
        "pitch_nudge_deg": round(servo._pitch_nudge_deg, 4),
        "confirm_err_mm": round(at_confirmation * 1000, 3),
        "close_err_mm": round(close_error * 1000, 3),
        "axial_mm": round(axial * 1000, 3),
        "min_axial_mm": round(min_axial * 1000, 3),
        "min_gap_mm": round(min_gap * 1000, 3),
        "reserve_breach": int(min_gap <= CAMERA_RESERVE_M),
        "past_center": int(min_axial < -servo.cfg.tol_m),
        "rejects": servo.rejects
        if isinstance(servo, ComparisonServo)
        else sum(row.get("depth_rejected", 0) for row in servo.trace),
        "pinn_frames": sum(row.get("pinn_mode") == "active" for row in servo.trace),
        "visual_frames": sum(row.get("fusion") == "visual" for row in servo.trace),
        "onset": onset,
        "diameter_mm": round(2000 * radius, 2),
    }


def run_seed(args: tuple[int, int, Path, list[str], float, list[str]]) -> list[dict]:
    """Use a shared set of matched disturbances across methods for a single trial seed."""
    seed, steps, path, cases, tol, methods = args
    model = ArmModel("right")
    disturbance = load_trace(path)
    return [trial(model, method, case, seed, disturbance, steps, tol) for case in cases for method in methods]


def main() -> None:
    """Write one CSV record per trial, including unsuccessful and obstructed attempts."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tol-mm", nargs="+", type=float, default=[3.0, 2.0])
    cli.add_argument("--seeds", type=int, default=20)
    cli.add_argument("--jobs", type=int, default=6)
    cli.add_argument("--steps", type=int, default=360)
    cli.add_argument("--trace", type=Path, default=TRACE)
    cli.add_argument("--methods", nargs="+", default=list(METHODS), choices=(*METHODS, "deployed", "tcp", "pinn"))
    cli.add_argument("--cases", nargs="+", default=list(CASES), choices=(*CASES, "range_pause", "pitch_sag", "blind"))
    cli.add_argument("--output", type=Path, default=HERE / "sim_results" / "001820.csv")
    args = cli.parse_args()
    logging.disable(logging.INFO)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = (
            (i, args.steps, args.trace, args.cases, tol, args.methods)
            for tol in args.tol_mm
            for i in range(args.seeds)
        )
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("w", newline="") as f:
            writer = None
            for rows in pool.map(run_seed, jobs):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
    print(args.output)


if __name__ == "__main__":
    main()
