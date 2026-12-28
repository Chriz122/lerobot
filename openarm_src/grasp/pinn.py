"""Stable13 PINN-IBVS adapter for constrained wrist alignment, in metres."""

import json
from pathlib import Path

import numpy as np


class Stable13:
    """Use the portable model's depth network and a translation-only image Jacobian."""

    def __init__(self, seed: int) -> None:
        if seed not in (124, 386, 791):
            raise ValueError("Stable13 seed must be 124, 386 or 791")
        path = Path(__file__).with_name("stable13") / f"depth_{seed}.json"
        weights = json.loads(path.read_text(encoding="utf-8"))
        self.w1, self.b1, self.w2, self.b2 = (
            np.asarray(weights[key], dtype=float) for key in ("w1", "b1", "w2", "b2")
        )
        if not np.isfinite(self.compensate(np.linspace(0.07, 0.42, 32))).all():
            raise ValueError("Non-finite PINN depth weights")

    def compensate(self, raw: np.ndarray) -> np.ndarray:
        """Stable13 OpenArm/model/ibvs.py compensate, without synthetic sensor bias."""
        x = (raw[:, None] - 0.30) / 0.2
        h = np.tanh(x @ self.w1.T + self.b1)
        return raw * np.exp((h @ self.w2.T + self.b2).ravel())

    def align(
        self,
        point: np.ndarray,
        camera: np.ndarray,
        forward: np.ndarray,
        error: np.ndarray,
        width: float,
        focal: np.ndarray,
    ) -> np.ndarray | None:
        """Fit four virtual surface points in the horizontal lateral / world Z plane.

        Inputs: camera-frame visible point, camera-to-base rotation, horizontal unit
        approach axis, transverse TCP error in base coordinates, bottle width and fx/fy.
        The axial and wrist controllers retain exclusive ownership of their axes.
        """
        up = np.array([0.0, 0.0, 1.0])
        basis = np.column_stack((np.cross(up, forward), up))
        axes = camera.T @ basis
        corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        xyz = point + (corners * [width * 0.27, min(0.020, width * 0.4)]) @ axes.T
        target = xyz - error @ camera
        if (
            not np.isfinite([xyz, target]).all()
            or np.min(target[:, 2]) <= 0.07
            or np.min(xyz[:, 2]) <= 0.07
            or np.max(xyz[:, 2]) > 0.42
        ):
            return None
        z = self.compensate(xyz[:, 2])
        if not np.isfinite(z).all() or np.any(z <= 0.07) or np.any(abs(z - xyz[:, 2]) > 0.008):
            return None
        uv = xyz[:, :2] / xyz[:, 2:]
        residual = (target[:, :2] / target[:, 2:] - uv) * focal
        jac = (uv[:, :, None] * axes[2] - axes[:2]) * focal[None, :, None] / z[:, None, None]
        jac = jac.reshape(8, 2)
        # Stable13's TCP regularizer, adapted from 640x360 to measured intrinsics.
        weight = 1300 * focal.mean() / (180 / np.tan(np.deg2rad(29)))
        normal = jac.T @ jac + (weight**2 + 36.0) * np.eye(2)
        rhs = jac.T @ residual.ravel() + weight**2 * (basis.T @ error)
        result = basis @ np.linalg.solve(normal, rhs)
        if not np.isfinite(result).all() or np.linalg.norm(result - error) > 0.002:
            return None
        return result
