"""Encoder-referenced right-arm transfer after lift. All distances in metres."""

from __future__ import annotations

import numpy as np

from .kinematics import ArmModel, dls_solve

LEFT = .220  # EGO image left = base +Y
DOWN = .035
SPACING = .0025


class FixedPath:
    """Check both legs against measured and load-biased limits before the first step."""

    def __init__(self, model: ArmModel, measured: np.ndarray, sent: np.ndarray):
        self.rotation, self.origin = model.fk(measured)
        self.bias = sent-measured
        self.progress = 0.
        q = measured.copy()
        self.points = [sent.copy()]
        for i in range(1, round((LEFT+DOWN)/SPACING)+1):
            distance = i*SPACING
            target = self.origin + [0., min(distance, LEFT), -max(0., distance-LEFT)]
            for _ in range(12):
                r, pos = model.fk(q)
                diff = target-pos
                # Preserve the vertical gripper axis; allow yaw to accommodate the elbow.
                tilt = r.T @ np.cross(r[:, 0], self.rotation[:, 0])
                if np.linalg.norm(diff) < .0001 and np.linalg.norm(tilt) < .002:
                    break
                jac = model.jacobian_local(q).copy()
                jac[3] *= .02
                degrees = np.stack([model.q_to_deg(q), model.q_to_deg(q+self.bias)])
                margin = np.minimum(model.upper_deg-degrees, degrees-model.lower_deg).min(axis=0)
                weight = np.clip(margin/18., .001, 1.)
                dq = weight*dls_solve(jac*weight, np.r_[r.T@diff, 0., tilt[1:]], .005)
                q += dq
            else:
                raise ValueError(f"IK at {distance*1000:.1f} mm")
            for joint_pose in (q, q+self.bias):
                degrees = model.q_to_deg(joint_pose)
                bad = ~np.isfinite(degrees) | (degrees != model.clip_deg(degrees))
                if bad.any():
                    raise ValueError(f"LIMIT J{np.flatnonzero(bad)[0]+1} at {distance*1000:.1f} mm")
            if np.max(abs(q+self.bias-self.points[-1])) > np.deg2rad(5):
                raise ValueError(f"IK STEP at {distance*1000:.1f} mm")
            self.points.append(q+self.bias)

    def advance(self, last: np.ndarray, measured_distance: float, lowering: bool, dt: float) -> np.ndarray:
        """Bound command lead, speed and joint increments even after a delayed feedback cycle."""
        speed, lead, end = (.010, .003, LEFT+DOWN) if lowering else (.035, .005, LEFT)
        dt = min(dt, .05)
        goal = max(self.progress, min(end, measured_distance+lead, self.progress+speed*dt))
        idx = min(int(goal/SPACING), len(self.points)-2)
        fraction = goal/SPACING-idx
        target = self.points[idx] + fraction*(self.points[idx+1]-self.points[idx])
        step = target-last
        scale = min(1., np.deg2rad(12*dt)/max(1e-9, np.max(abs(step))))
        self.progress += (goal-self.progress)*scale
        return last+scale*step
