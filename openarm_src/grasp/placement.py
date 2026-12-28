"""Ego RGB-D placement for the forward-facing camera, brown tray and blue bottles."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .kinematics import ARM_JOINTS, ArmModel
from .pinn import Stable13
from .servo import Intrinsics


def tray_mask(rgb: np.ndarray) -> np.ndarray:
    """Threshold the brown tray in the current tabletop setup."""
    return cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (0, 65, 30), (22, 230, 185))


def tray_corners(rgb: np.ndarray) -> np.ndarray | None:
    """Find the four corners of the unobscured tray, far edge first."""
    h, w = rgb.shape[:2]
    mask = cv2.morphologyEx(tray_mask(rgb), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, width, height = cv2.boundingRect(c)
        if (
            not 0.04 < cv2.contourArea(c) / (h * w) < 0.45
            or y < 0.25 * h
            or min(x, w - x - width, h - y - height) < 3
            or not 1.05 < width / height < 3
            or cv2.contourArea(c) < 0.72 * width * height
        ):
            continue
        hull = cv2.convexHull(c)
        corners = cv2.approxPolyDP(hull, 0.035 * cv2.arcLength(hull, True), True).reshape(-1, 2)
        if len(corners) == 4:
            top, bottom = np.split(corners[np.argsort(corners[:, 1])], 2)
            return np.vstack((top[np.argsort(top[:, 0])], bottom[np.argsort(bottom[:, 0])]))
    return None


@dataclass
class Tray:
    """Fixed placement references in ego camera coordinates."""

    intr: Intrinsics
    up: np.ndarray
    distance: float
    basis: np.ndarray
    corners: np.ndarray
    targets: dict[str, np.ndarray]
    surface_offset: float = 0.0

    @classmethod
    def locate(cls, rgb: np.ndarray, depth: np.ndarray, intr: Intrinsics) -> Tray | None:
        """Fit the tray plane and the adjacent table height from aligned depth."""
        corners = tray_corners(rgb)
        if corners is None:
            return None
        inside = np.zeros(depth.shape, np.uint8)
        cv2.fillConvexPoly(inside, cv2.convexHull(corners), 1)
        inside = cv2.erode(inside, np.ones((29, 29), np.uint8))
        v, u = np.where((inside != 0) & (depth > 0.15) & (depth < 1.5))
        if len(u) < 800 or len(u) < 0.6 * inside.sum():
            return None
        rays = np.stack(((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, np.ones(len(u))), axis=1)
        points = rays * depth[v, u, None]
        for _ in range(3):
            center = points.mean(axis=0)
            normal = np.linalg.eigh(np.cov(points.T))[1][:, 0]
            points = points[np.abs((points - center) @ normal) < 0.006]
            if len(points) < 0.7 * len(u):
                return None
        up = normal if normal[2] < 0 else -normal
        if up[1] >= -0.2 or up[2] >= -0.25:
            return None
        # Camera right is base -Y; projected optical forward is base +X.
        right = np.cross(up, [0.0, 0.0, -1.0])
        right /= np.linalg.norm(right)
        basis = np.stack([np.cross(up, right), -right])
        tray = cls(intr, up, float(-center @ up), basis, corners, {})
        # Estimate tray floor height above the table using the adjacent background.
        # Exclude the rim, the occupied side and points away from the table plane.
        footprint = np.zeros_like(inside)
        cv2.fillConvexPoly(footprint, cv2.convexHull(corners), 1)
        ring = cv2.dilate(footprint, np.ones((91, 91), np.uint8)) - cv2.dilate(
            footprint, np.ones((43, 43), np.uint8)
        )
        v, u = np.where((ring != 0) & (depth > 0.15) & (depth < 1.5))
        rays = np.stack(((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, np.ones(len(u))), axis=1)
        offsets = -(rays @ up) * depth[v, u] - tray.distance
        table = offsets[(offsets > -0.008) & (offsets < 0.03)]
        if len(table) < 600 or np.median(np.abs(table - np.median(table))) > 0.005:
            return None
        tray.surface_offset = max(0.0, float(np.median(table)))
        a, b, c, d = [tray.intersect(pixel, 0.0) for pixel in corners]
        width, length = np.linalg.norm(a - b), np.linalg.norm(c - a)
        if not (0.18 < width < 0.65 and 0.13 < length < 0.55 and abs(np.linalg.norm(c - d) - width) < 0.04):
            return None
        for side, fraction in (("left", 0.25), ("right", 0.75)):
            tray.targets[side] = ((a + c) * (1 - fraction) + (b + d) * fraction) / 2
        return tray

    def intersect(self, pixel: np.ndarray, height: float) -> np.ndarray:
        """Intersect a pixel ray with a plane parallel to the tray."""
        ray = self.intr.backproject(*pixel, 1.0)
        return ray * ((self.distance - height) / max(1e-6, -self.up @ ray))

    def project(self, point: np.ndarray) -> tuple[int, int]:
        """Project a camera-space position onto the color frame."""
        x, y, z = point
        return round(self.intr.fx * x / z + self.intr.cx), round(self.intr.fy * y / z + self.intr.cy)

    def visible(self, rgb: np.ndarray, depth: np.ndarray) -> bool:
        """Check support for the locked tray across multiple corners."""
        mask = tray_mask(rgb)
        hits = 0
        for corner in self.corners:
            pixel = np.rint(0.8 * corner + 0.2 * self.corners.mean(axis=0)).astype(int)
            u, v = pixel
            z = depth[v - 4 : v + 5, u - 4 : u + 5]
            if mask[v, u] and abs(np.median(z) - self.intersect(pixel, 0.0)[2]) < 0.015:
                hits += 1
        return hits >= 2

    def supports_bottle(self, side: str, error: np.ndarray, radius: float) -> bool:
        """Check that the projected bottle footprint fits inside the tray."""
        polygon = np.array([self.basis @ self.intersect(self.corners[i], 0.)
                            for i in (0, 1, 3, 2)], dtype=np.float32)
        center = self.basis @ self.targets[side] - error
        return cv2.pointPolygonTest(polygon, tuple(center), True) >= radius + .004

    def body_error(
        self, side: str, rgb: np.ndarray, depth: np.ndarray, radius: float, gap: float,
        *, pinn: Stable13 | None = None, diagnostics: dict | None = None,
    ) -> np.ndarray | None:
        """Fit a vertical cylinder to the visible blue surface, irrespective of its lower edge."""
        if not 0.015 <= radius <= 0.055:
            return None
        mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (85, 78, 40), (127, 255, 255))
        v, u = np.where((cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0) & (depth > 0.15) & (depth < 1.5))
        z = depth[v, u]
        pinn_used = False
        if pinn is not None:
            valid = z <= .42
            if np.any(valid):
                corrected = pinn.compensate(z[valid])
                if np.all(np.isfinite(corrected)) and np.max(abs(corrected - z[valid])) <= .008:
                    z[valid] = corrected
                    pinn_used = True
        points = np.column_stack(
            ((u - self.intr.cx) * z / self.intr.fx, (v - self.intr.cy) * z / self.intr.fy, z)
        )
        height = points @ self.up + self.distance - gap
        xy = points @ self.basis.T
        mid = self.basis[1] @ ((self.targets["left"] + self.targets["right"]) / 2)
        keep = (height > 0.015) & (height < 0.30) & ((xy[:, 1] < mid) == (side == "right"))
        if diagnostics is not None:
            diagnostics["body_depth_points"] = int(keep.sum())
        if keep.sum() < 60:
            if diagnostics is not None:
                diagnostics["body_fit_status"] = "insufficient_depth"
            return None
        stride = max(1, int(keep.sum()) // 360)
        xy, height = xy[keep][::stride], height[keep][::stride]
        order = np.argsort(height)
        medians = np.array([np.median(xy[idx], axis=0) for idx in [order, *np.array_split(order, 3)]])
        seeds = medians + radius * medians / np.maximum(1e-6, np.linalg.norm(medians, axis=1, keepdims=True))
        fits = self._fit_body(xy, height, radius, seeds, .42)
        if not fits:
            # Sample known-radius circles from pairs of visible surface points.
            # A separate foreground consensus can survive background depth leakage.
            pairs = np.random.default_rng(0).integers(len(xy), size=(384, 2))
            a, b = xy[pairs].transpose(1, 0, 2)
            chord = b - a
            length = np.linalg.norm(chord, axis=1)
            valid = (length > .5 * radius) & (length < 1.95 * radius)
            a, b, chord, length = a[valid], b[valid], chord[valid], length[valid]
            perp = np.column_stack((-chord[:, 1], chord[:, 0])) / length[:, None]
            offset = np.sqrt(radius**2 - (length / 2)**2)[:, None] * perp
            centers = np.concatenate(((a + b) / 2 + offset, (a + b) / 2 - offset))
            if len(centers):
                diff = centers[:, None, :] - xy
                front = np.einsum("hpi,hi->hp", diff, centers) > 0.
                inliers = front & (abs(np.linalg.norm(diff, axis=2) - radius) < .008)
                ranked = np.argsort(inliers.sum(axis=1))[-16:]
                fits = self._fit_body(xy, height, radius, centers[ranked], .26)
        if not fits:
            if diagnostics is not None:
                diagnostics["body_fit_status"] = "no_arc"
            return None
        support, _, center = max(fits, key=lambda fit: (fit[0], -fit[1]))
        if any(n >= .85 * support and np.linalg.norm(other - center) > .015 for n, _, other in fits):
            if diagnostics is not None:
                diagnostics["body_fit_status"] = "ambiguous"
            return None
        if diagnostics is not None:
            diagnostics.update(body_fit_hits=support, body_fit_status="ok",
                               body_depth_mode="pinn" if pinn_used else "rgbd")
        return self.basis @ self.targets[side] - center

    @staticmethod
    def _fit_body(
        xy: np.ndarray, height: np.ndarray, radius: float, seeds: np.ndarray, min_fraction: float
    ) -> list[tuple[int, float, np.ndarray]]:
        fits = []
        for seed in seeds:
            center = seed.copy()
            for _ in range(5):
                diff = center - xy
                dist = np.linalg.norm(diff, axis=1)
                front = diff @ center > 0.
                good = front & (abs(dist - radius) < .009) & (dist > 1e-5)
                if good.sum() < max(25, min_fraction * len(xy)):
                    break
                jac = diff[good] / dist[good, None]
                step, _, _, singular = np.linalg.lstsq(jac, radius - dist[good], rcond=None)
                if singular[-1] < .18 * singular[0] or np.linalg.norm(step) > .015:
                    break
                center += step
            else:
                residual = abs(np.linalg.norm(center - xy[good], axis=1) - radius)
                if np.median(residual) <= .005 and np.ptp(height[good]) >= .025:
                    fits.append((int(good.sum()), float(np.median(residual)), center))
        return fits


class Contact:
    """Require unloading AND stalled descent near the expected support surface."""

    def __init__(self) -> None:
        """Start with no candidate contact."""
        self.history: deque[tuple[float, float, float]] = deque()
        self.since: float | None = None
        self.drop = 0.0

    def update(self, now: float, z: float, load: float, gap: float, lead: float) -> bool:
        """Require sustained contact evidence from distinct, recent samples."""
        if self.history and not 0 < now - self.history[-1][0] <= 0.12:
            self.history.clear()
            self.since = None
        self.history.append((now, z, load))
        while self.history[0][0] < now - 0.8:
            self.history.popleft()
        before = [(h, f) for t, h, f in self.history if t <= now - 0.25]
        recent = [h for t, h, _ in self.history if t >= now - 0.12]
        if len(before) < 4 or len(recent) < 3:
            self.since = None
            return False
        self.drop = float(np.median([f for _, f in before]) - load)
        candidate = (
            abs(gap) <= 0.012
            and lead >= 0.001
            and self.drop >= 0.8
            and max(recent) - min(recent) <= 0.0007
            and before[0][0] - z > 0.001
        )
        if not candidate:
            self.since = None
        elif self.since is None:
            self.since = now
        return self.since is not None and now - self.since >= 0.15


def motor_load(model: ArmModel, q: np.ndarray, torque: np.ndarray) -> float:
    """Least-squares vertical load in N after removing URDF gravity."""
    rotation, _ = model.fk(q)
    vertical = (rotation @ model.jacobian_local(q)[:3])[2]
    gravity = model.pin.computeGeneralizedGravity(model.model, model.data, model._full_q(q))[model.v_idx]
    if vertical @ vertical < 0.01:
        raise ValueError("vertical load unobservable")
    return float(vertical @ (torque * model.signs - gravity) / (vertical @ vertical))


class GripHold:
    """Use lift motor torque as a proxy for grip pressure, bounded by the IBVS close target."""

    def __init__(self) -> None:
        self.samples: deque[tuple[float, float]] = deque(maxlen=7)
        self.reference_nm: float | None = None
        self.loaded_deg: float | None = None
        self.target_deg = 0.0
        self.trim_deg = 0.0
        self.slipping = False
        self._recent: deque[float] = deque(maxlen=3)

    def sample(self, position: float, torque: float) -> None:
        if np.isfinite(position) and np.isfinite(torque) and -63 < position < -8:
            self.samples.append((position, abs(torque)))
        else:
            self.samples.clear()

    def latch(self, target: float) -> None:
        self.target_deg = target
        if len(self.samples) >= 3:
            position, torque = np.median(self.samples, axis=0)
            self.loaded_deg = float(position)
            if torque > 0:
                self.reference_nm = float(torque)

    def command(self, position: float, torque: float, dt: float) -> float:
        """Legacy lift-only controller for callers without close feedback."""
        self.slipping = self.loaded_deg is not None and position < self.loaded_deg - 8.0
        ref = self.reference_nm
        if (
            ref is None
            or not np.isfinite(torque)
            or not np.isfinite(position)
            or self.slipping
            or position >= self.target_deg - 8.0
        ):
            self._recent.clear()
            self.trim_deg = 0.0
            return self.target_deg
        self._recent.append(abs(torque))
        if abs(torque) < 0.9 * ref or position < self.loaded_deg - 1.0:
            self.trim_deg = 0.0
            self._recent.clear()
        elif len(self._recent) == 3 and min(self._recent) > 0.95 * ref:
            self.trim_deg = min(2.0, self.target_deg - position - 8.0, self.trim_deg + 2.0 * min(dt, 0.1))
        return self.target_deg - self.trim_deg


class ContactGrip(GripHold):
    """Latch the first stable loaded aperture. Never rebase on lift or slip."""

    MAX_COMPRESSION_DEG = 5.0
    SLIP_TOL_DEG = 2.0

    def __init__(self, kp: float) -> None:
        super().__init__()
        if not np.isfinite(kp) or kp <= 0:
            raise ValueError("Invalid gripper kp")
        self.kp = kp
        self.contact_nm: float | None = None
        self.hold_deg: float | None = None
        self.lifting = False
        self.limit_nm: float | None = None
        self.request: float | None = None
        self.ready = False
        self.reason = ""

    def close(self, previous: float, position: float, torque: float, dt: float) -> float:
        if self.reference_nm is not None:
            return self.command(position, torque, dt)
        self.ready = False
        if not np.isfinite([position, torque]).all():
            self.samples.clear()
            self.reason = "GRIP FEEDBACK"
            return previous
        if position >= -8.0 or previous >= -8.0:
            self.reason = "NO CONTACT"
            self.samples.clear()
            return min(previous, -8.0)
        # Slow closure and bound position lead while waiting for the encoder to stall.
        if abs(torque) < 0.5 or previous - position < 0.5:
            self.samples.clear()
            self.reason = "CLOSING"
            return min(-8.0, previous + 12.0 * min(dt, 0.05), position + 3.0)
        # Freeze immediately at first resistance. Do not squeeze further while
        # collecting the four samples that distinguish load from tracking lag.
        self.sample(position, torque)
        self.reason = "CONTACT"
        if len(self.samples) >= 4:
            window = np.asarray(list(self.samples)[-4:])
            if np.ptp(window[:, 0]) <= 0.15:
                if np.ptp(window[:, 1]) > 0.15 * np.median(window[:, 1]):
                    return previous
                self.loaded_deg, self.contact_nm = map(float, np.median(window, axis=0))
                self.reference_nm = 1.5
                self.limit_nm = self.reference_nm * 1.25
                self.target_deg = min(
                    -8.0, self.loaded_deg + self.MAX_COMPRESSION_DEG + np.degrees(self.limit_nm / self.kp)
                )
                self.request = previous
                return self.command(position, torque, dt)
        return previous

    def begin_lift(self, position: float) -> None:
        """Use the loaded holding aperture for slip checks after the torque dwell."""
        self.hold_deg = position
        self.lifting = True

    def command(self, position: float, torque: float, dt: float) -> float:
        """Ramp to 1.5 Nm before lifting. Keep the same 125% ceiling throughout carry."""
        self.ready = False
        if self.request is None:
            raise RuntimeError("Grip contact has not been established")
        if not np.isfinite([position, torque]).all():
            self.reason = "GRIP FEEDBACK"
            return self.request
        self.slipping = (
            position < self.loaded_deg - self.SLIP_TOL_DEG
            if self.hold_deg is None
            else abs(position - self.hold_deg) > self.SLIP_TOL_DEG
        )
        effort = abs(torque)
        self.reason = ""
        # A light first contact can be below half the holding target.
        loss_threshold = 0.5 * (
            self.reference_nm if self.lifting else min(self.contact_nm, self.reference_nm)
        )
        ceiling = min(self.target_deg, position + np.degrees(self.limit_nm / self.kp))
        if self.slipping or effort < loss_threshold:
            self.reason = "GRIP SLIP" if self.slipping else "GRIP TORQUE"
        elif effort > self.limit_nm:
            self.reason = "GRIP HIGH"
            self.request -= min(0.25, np.degrees((effort - self.reference_nm) / self.kp))
        elif not self.lifting and position > self.loaded_deg + self.MAX_COMPRESSION_DEG:
            self.reason = "GRIP TRAVEL"
        else:
            self.ready = self.lifting or effort >= self.reference_nm
            if not self.ready:
                self.reason = "GRIP RAMP"
            if effort < self.reference_nm:
                step = (0.5 if self.lifting else 2.0) * min(dt, 0.1)
                self.request += min(step, max(0.01, np.degrees((self.reference_nm - effort) / self.kp)))
                if not self.ready and self.request >= self.target_deg:
                    self.reason = "GRIP TRAVEL"
        self.request = float(max(-65.0, min(ceiling, self.request)))
        self.trim_deg = self.target_deg - self.request
        return self.request


class Placement:
    """ACT transport followed by tray-relative XY alignment and vertical placement."""

    def __init__(
        self,
        side: str,
        model: ArmModel,
        pickup_z: float,
        radius: float,
        now: float,
        *,
        grip_target: float = 0.0,
        hold: GripHold | None = None,
        pinn: Stable13 | None = None,
        pinn_shadow: bool = True,
    ) -> None:
        """Initialize one transport and placement after pickup."""
        self.side = side
        self.model = model
        self.pickup_z = pickup_z
        self.radius = radius
        self.start = now
        self.phase = "carry"
        self.grip = grip_target
        self.hold = hold
        self.pinn = pinn
        self.pinn_shadow = pinn_shadow
        self.body_depth_mode = "rgbd"
        self.q_cmd: np.ndarray | None = None
        self.xy_anchor: np.ndarray | None = None
        self.tray_seen = -np.inf
        self.body_seen = -np.inf
        self.aligned = 0
        self.contact = Contact()
        self.reason = ""
        self.trace: list[dict] = []
        self.anchor: np.ndarray | None = None
        self.descend_start = 0.0
        self.command_z = 0.0
        self.last_stamp = -np.inf

        self.carry_dt = 0.0
        self.carry_z: float | None = None
        self.carry_rotation: np.ndarray | None = None
        self.carry_blocked = True
        self.above_samples = 0

    def check_transport(self, command: dict[str, float]) -> None:
        """ACT owns horizontal transport until the visual handoff."""
        if self.phase != "carry":
            return
        # Preserve the lift target even on an interpolated or joint-less ACT tick.
        command[f"{self.side}_gripper.pos"] = self.grip
        if self.q_cmd is None:
            return
        keys = [f"{self.side}_{joint}.pos" for joint in ARM_JOINTS]
        if not any(k in command for k in keys):
            return
        if self.carry_blocked:
            command.update(self.command())
            return
        previous = self.model.q_to_deg(self.q_cmd)
        target = self.model.deg_to_q([command.get(k, v) for k, v in zip(keys, previous, strict=True)])
        if not np.isfinite(target).all():
            command.update(self.pause("ACT INVALID"))
            return
        _, point = self.model.fk(target)
        _, current = self.model.fk(self.q_cmd)
        delta = point - current
        self.trace[-1]["act_dz_mm"] = round(1000 * delta[2], 2)
        if self.carry_z is None:
            self.carry_z = float(current[2])
        delta[2] = self.carry_z - current[2]
        delta *= min(1.0, 0.05 * self.carry_dt / max(np.linalg.norm(delta), 1e-9))
        self._move(delta, self.carry_dt)
        command.update(zip(keys, self.model.q_to_deg(self.q_cmd), strict=True))

    def command(self) -> dict[str, float]:
        """Return just the gripper during carry, and all joints during placement."""
        cmd = {f"{self.side}_gripper.pos": self.grip}
        if (self.phase != "carry" or self.carry_blocked) and self.q_cmd is not None:
            for name, value in zip(ARM_JOINTS, self.model.q_to_deg(self.q_cmd), strict=True):
                cmd[f"{self.side}_{name}.pos"] = float(value)
        return cmd

    def pause(self, reason: str) -> dict[str, float]:
        """Stop displacement and discard partial alignment or contact evidence."""
        self.reason = reason
        self.carry_blocked = True
        self.above_samples = 0
        self.aligned = 0
        self.contact = Contact()
        return self.command()

    def status(self) -> str:
        row = self.trace[-1] if self.trace else {}
        details = [self.reason] if self.reason else []
        if "tcp_tilt_deg" in row and self.reason != "MOTOR":
            joints = " ".join(f"J{i}={row[f'joint{i}_lag_deg']:+.2f}°" for i in range(1, len(ARM_JOINTS) + 1))
            details.append(f"TCP 傾角 {row['tcp_tilt_deg']:.2f}° | {joints}")
        if "body_fit_status" in row:
            details.append(f"瓶身定位 {row['body_fit_status']} | 盤上確認 {row.get('above_samples', 0)}")
        return " | ".join(details)

    def _move(self, delta: np.ndarray, dt: float, *, level: bool = True) -> None:
        r, _ = self.model.fk(self.q_cmd)
        if self.carry_rotation is None or not level:
            dq = self.model.tcp_translation_to_dq(self.q_cmd, r.T @ delta)
        else:
            angular = cv2.Rodrigues(r.T @ self.carry_rotation)[0].ravel()
            angular *= min(1., np.deg2rad(8 * dt) / max(np.linalg.norm(angular), 1e-9))
            dq = self.model.tcp_twist_to_dq(self.q_cmd, np.r_[r.T @ delta, angular])
        dq *= min(1.0, np.deg2rad(12 * dt) / max(1e-9, np.max(np.abs(dq))))
        deg = self.model.q_to_deg(self.q_cmd + dq)
        if not np.isfinite(deg).all() or np.any(deg != self.model.clip_deg(deg)):
            self.pause("LIMIT")
            return
        self.q_cmd = self.q_cmd + dq

    def update(
        self,
        now: float,
        dt: float,
        q: np.ndarray,
        grip: float,
        load: float,
        tray: Tray | None,
        rgb: np.ndarray | None,
        depth: np.ndarray | None,
        stamp: float,
        last_q: np.ndarray,
        *,
        grip_torque: float = np.nan,
    ) -> dict[str, float]:
        """Consume one time-stamped camera and motor sample."""
        r, pos = self.model.fk(q)
        if self.phase == "carry":
            self.carry_dt = dt
            if self.q_cmd is None:
                self.q_cmd = last_q.copy() if np.max(abs(last_q - q)) < np.deg2rad(3) else q.copy()
            if self.carry_rotation is None:
                self.carry_rotation, start = self.model.fk(self.q_cmd)
                self.carry_z = float(start[2])
                # Keep the approach heading and level the upright axis.
                up = np.array([0., 0., 1.])
                axis = np.cross(self.carry_rotation[:, 0], up)
                angle = np.arccos(np.clip(self.carry_rotation[2, 0], -1., 1.))
                if np.linalg.norm(axis) > 1e-9:
                    self.carry_rotation = cv2.Rodrigues(axis / np.linalg.norm(axis) * angle)[0] @ self.carry_rotation
        rec = {
            "t": round(now, 3),
            "phase": self.phase,
            "z_mm": round(1000 * pos[2], 2),
            "load_n": round(load, 3),
            "grip_deg": round(grip, 2),
        }
        self.trace.append(rec)
        self.reason = ""
        if self.phase == "placed":
            return self.command()
        if not np.isfinite(np.r_[q, grip, load, stamp, now]).all():
            return self.pause("MOTOR")
        errors = self.model.q_to_deg(last_q) - self.model.q_to_deg(q)
        lag = float(np.max(abs(errors)))
        tilt = float(np.degrees(np.arccos(np.clip(r[2, 0], -1., 1.))))
        rec.update(joint_lag_max_deg=round(lag, 3), tcp_tilt_deg=round(tilt, 3))
        rec.update({f"joint{i}_lag_deg": round(float(error), 3) for i, error in enumerate(errors, 1)})
        if self.phase == "release":
            if lag > 5.:
                return self.pause("POSE FOLLOW")
            self.grip = max(-60.0, self.grip - 40 * dt)
            if self.grip <= -60 and grip < -53:
                self.phase = "placed"
            return self.command()
        if self.hold is not None:
            self.grip = self.hold.command(grip, grip_torque, dt)
            rec.update(
                grip_ref_nm=self.hold.reference_nm,
                grip_limit_nm=getattr(self.hold, "limit_nm", None),
                grip_trim_deg=self.hold.trim_deg,
                grip_loaded_deg=self.hold.loaded_deg,
                grip_slip=int(self.hold.slipping),
            )
            if isinstance(self.hold, ContactGrip) and not self.hold.ready:
                return self.pause(self.hold.reason)
            if self.hold.slipping:
                return self.pause("GRIP SLIP")
            ref = self.hold.reference_nm
            if not np.isfinite(grip_torque) or (ref is not None and abs(grip_torque) < 0.5 * ref):
                return self.pause("GRIP TORQUE")
        if not -63 < grip < -8:
            return self.pause("GRIP")
        # Only fresh body observations may authorize handoff or XY alignment.
        # During lowering the encoders own XY drift and contact is motor-only.
        if tray is None:
            return self.pause("EGO")
        fresh = rgb is not None and depth is not None and 0 <= now - stamp <= 0.12 and stamp > self.last_stamp
        if fresh:
            self.last_stamp = stamp
            if tray.visible(rgb, depth):
                self.tray_seen = stamp
        visible = fresh and self.tray_seen == stamp
        if not visible and (self.phase != "carry" or now - self.tray_seen > 0.25):
            if not fresh and stamp == self.last_stamp and 0 <= now - stamp <= 0.12:
                return self.command()
            return self.pause("TRAY" if fresh else "EGO")
        gap = pos[2] - self.pickup_z - tray.surface_offset
        rec["gap_mm"] = round(1000 * gap, 2)
        if not -0.006 <= gap <= 0.16:
            return self.pause("BOUNDS")
        if lag > 5. or tilt > 10.:
            self.pause("POSE FOLLOW" if lag > 5. else "POSE TILT")
            # Resynchronise a bounded carry mismatch to the encoders, then
            # restore the original height and orientation before resuming ACT.
            if (self.phase == "carry" and visible and lag <= 10. and tilt <= 15.
                    and gap >= .030 and np.all(self.model.q_to_deg(q) == self.model.clip_deg(self.model.q_to_deg(q)))):
                self.q_cmd = q.copy()
                rec["pose_rebased"] = 1
                if tilt > 5.:
                    self._move(np.array([0., 0., np.clip(self.carry_z - pos[2], 0., .010 * dt)]), dt)
            return self.command()
        if self.phase in ("carry", "align") and (tilt > 5. or gap < .035):
            self.pause("POSE LEVEL" if tilt > 5. else "CLEARANCE")
            if visible and self.carry_z is not None:
                _, commanded = self.model.fk(self.q_cmd)
                if gap < .035:
                    safe_z = self.pickup_z + tray.surface_offset + .035
                    raise_by = np.clip(safe_z - commanded[2], 0., .010 * dt)
                    self._move(np.array([0., 0., raise_by]), dt, level=False)
                else:
                    raise_by = np.clip(self.carry_z - commanded[2], 0., .010 * dt)
                    self._move(np.array([0., 0., raise_by]), dt)
            return self.command()
        if not fresh and 0 <= now - stamp <= 0.12 and stamp == self.tray_seen:
            return self.command()
        if self.phase == "lower":
            error = self.anchor[:2] - pos[:2]
            rec["xy_source"] = "encoder"
        else:
            pinn = self.pinn if not self.pinn_shadow else None
            error = tray.body_error(self.side, rgb, depth, self.radius, gap,
                                    pinn=pinn, diagnostics=rec) if visible else None
            if error is not None and self.xy_anchor is not None and now - self.body_seen < 0.5:
                if np.linalg.norm(pos[:2] + error - self.xy_anchor) > 0.025:
                    error = None
                    rec["body_fit_status"] = "target_jump"
            if error is not None:
                self.body_seen = stamp
                self.xy_anchor = pos[:2] + error
                self.body_depth_mode = rec["body_depth_mode"]
                rec["xy_source"] = "body"
            elif self.phase == "carry":
                if self.xy_anchor is not None and np.linalg.norm(pos[:2] - self.xy_anchor) > 0.38:
                    return self.pause("BOUNDS")
                self.carry_blocked = False
                self.above_samples = 0
                self.reason = "BODY XY"
                rec.update(above_tray=0, above_samples=0, xy_source="unavailable")
                return self.command()
            else:
                return self.pause("BODY XY")
        distance = np.linalg.norm(error)
        rec.update(x_mm=round(1000 * error[0], 2), y_mm=round(1000 * error[1], 2))
        if not np.isfinite(distance) or distance > 0.38:
            return self.pause("BOUNDS")
        if self.phase == "carry":
            self.carry_blocked = False
            above = tray.supports_bottle(self.side, error, self.radius) and r[2, 0] >= np.cos(np.deg2rad(5))
            self.above_samples = self.above_samples + 1 if above else 0
            rec.update(above_tray=int(above), above_samples=self.above_samples)
            if self.above_samples >= 3:
                self.phase = "align"
                self.start = now
                rec["handoff"] = "above_tray"
            return self.command()
        if self.phase == "align":
            if r[2, 0] < np.cos(np.deg2rad(5)):
                return self.pause("TILT")
            if gap < 0.035 or now - self.start > 22:
                return self.pause("CLEARANCE")
            if distance > 0.008 or not tray.supports_bottle(self.side, error, self.radius):
                self.aligned = 0
                velocity = error * min(1.6, 0.025 / distance)
                self._move(np.r_[velocity * dt, 0.0], dt)
            else:
                self.aligned += 1
                if self.aligned >= 5:
                    self.phase = "lower"
                    self.anchor = pos.copy()
                    self.command_z = self.model.fk(self.q_cmd)[1][2]
                    self.descend_start = now
            return self.command()

        if (
            r[2, 0] < np.cos(np.deg2rad(5))
            or np.linalg.norm(pos[:2] - self.anchor[:2]) > 0.008
            or now - self.descend_start > 20
        ):
            return self.pause("DRIFT")
        sent = self.command_z - self.model.fk(self.q_cmd)[1][2]
        lead = sent - (self.anchor[2] - pos[2])
        contact = self.contact.update(now, pos[2], load, gap, lead)
        rec.update(lead_mm=round(1000 * lead, 2), unload_n=round(self.contact.drop, 3), contact=int(contact))
        if contact:
            self.phase = "release"
        elif self.contact.since is not None or lead >= 0.003 or gap <= -0.002 or sent >= 0.13:
            self.reason = "CONTACT"
        else:
            speed = 0.008 if gap < 0.025 else 0.015
            self._move(np.array([0.0, 0.0, -min(speed * dt, 0.003 - lead, 0.13 - sent)]), dt)
        return self.command()
