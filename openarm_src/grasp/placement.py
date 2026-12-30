"""Ego RGB-D placement for the forward-facing camera, brown tray and blue bottles."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .detector import Detection
from .ego_bottle import backproject_cap, bottle_masks, cap_point, white_caps
from .ego_calibration import EgoCalibration
from .ego_tip import RightTip
from .fixed_place import DOWN, LEFT, FixedPath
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
    slots: tuple[np.ndarray, ...] = ()

    def plan_slots(self, count: int) -> None:
        """Divide the tray into equal cells, left to right, far row first."""
        if count < 1:
            raise ValueError("Positive bottle count required")
        a, b, c, d = [self.intersect(pixel, 0.) for pixel in self.corners]
        width = np.linalg.norm(b-a)
        cols = min(count, max(1, int(width / .070)))
        rows = (count + cols - 1) // cols
        slots = []
        for row in range(rows):
            n = min(cols, count - row * cols)
            v = (row + .5) / rows
            left, right = a*(1-v) + c*v, b*(1-v) + d*v
            for col in range(n):
                slots.append(left + (right-left) * ((col+.5)/n))
        self.slots = tuple(slots)
        self.targets = {"left": slots[0], "right": slots[cols-1]}

    def slot_fits(self, side: str, radius: float) -> bool:
        target = self.targets[side]
        return self.supports_bottle(side, np.zeros(2), radius) and all(
            np.linalg.norm(other-target) >= 2*radius + .008 for other in self.slots if other is not target
        )

    @classmethod
    def locate(
        cls, rgb: np.ndarray, depth: np.ndarray, intr: Intrinsics, *, diagnostics: dict | None = None
    ) -> Tray | None:
        """Fit the tray plane and the adjacent table height from aligned depth."""
        info = diagnostics if diagnostics is not None else {}
        info["tray_status"] = "no_corners"
        corners = tray_corners(rgb)
        if corners is None:
            return None
        inside = np.zeros(depth.shape, np.uint8)
        cv2.fillConvexPoly(inside, cv2.convexHull(corners), 1)
        inside = cv2.erode(inside, np.ones((29, 29), np.uint8))
        v, u = np.where((inside != 0) & (depth > 0.15) & (depth < 1.5))
        info.update(tray_status="depth_coverage", tray_depth_points=len(u),
                    tray_depth_fraction=round(len(u) / max(1, int(inside.sum())), 3))
        if len(u) < 800 or len(u) < 0.6 * inside.sum():
            return None
        rays = np.stack(((u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, np.ones(len(u))), axis=1)
        points = rays * depth[v, u, None]
        # Seed the plane from a majority of points, excluding foreground gripper
        # and bottle depths that can tilt the initial least-squares plane.
        sample = points[::max(1, len(points) // 512)]
        triples = np.random.default_rng(0).integers(len(sample), size=(48, 3))
        a, b, c = sample[triples].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        lengths = np.linalg.norm(normals, axis=1)
        normals /= np.maximum(lengths[:, None], 1e-12)
        offsets = np.sum(normals * a, axis=1)
        votes = np.sum(abs(sample @ normals.T - offsets) < .006, axis=0)
        votes[lengths < 1e-6] = 0
        best = int(np.argmax(votes))
        info["tray_status"] = "plane_inliers"
        if not votes[best]:
            return None
        candidates = points
        points = candidates[abs(candidates @ normals[best] - offsets[best]) < .009]
        if len(points) < 3:
            return None
        for _ in range(3):
            center = points.mean(axis=0)
            normal = np.linalg.eigh(np.cov(points.T))[1][:, 0]
            points = candidates[np.abs((candidates - center) @ normal) < 0.006]
            info["tray_inlier_fraction"] = round(len(points) / len(u), 3)
            if len(points) < 0.7 * len(u):
                return None
        up = normal if normal[2] < 0 else -normal
        info["tray_status"] = "plane_angle"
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
        info.update(tray_status="table_depth", tray_table_points=len(table))
        if len(table) < 600:
            return None
        spread = np.median(np.abs(table - np.median(table)))
        info.update(tray_status="table_spread", tray_table_mad_mm=round(float(spread * 1000), 2))
        if spread > 0.005:
            return None
        tray.surface_offset = max(0.0, float(np.median(table)))
        a, b, c, d = [tray.intersect(pixel, 0.0) for pixel in corners]
        width, length = np.linalg.norm(a - b), np.linalg.norm(c - a)
        info.update(tray_status="dimensions", tray_width_mm=round(float(width * 1000), 1),
                    tray_length_mm=round(float(length * 1000), 1))
        if not (0.18 < width < 0.65 and 0.13 < length < 0.55 and abs(np.linalg.norm(c - d) - width) < 0.04):
            return None
        for side, fraction in (("left", 0.25), ("right", 0.75)):
            tray.targets[side] = ((a + c) * (1 - fraction) + (b + d) * fraction) / 2
        info["tray_status"] = "candidate"
        return tray

    def intersect(self, pixel: np.ndarray, height: float) -> np.ndarray:
        """Intersect a pixel ray with a plane parallel to the tray."""
        ray = self.intr.backproject(*pixel, 1.0)
        return ray * ((self.distance - height) / max(1e-6, -self.up @ ray))

    def project(self, point: np.ndarray) -> tuple[int, int]:
        """Project a camera-space position onto the color frame."""
        x, y, z = point
        return round(self.intr.fx * x / z + self.intr.cx), round(self.intr.fy * y / z + self.intr.cy)

    def visible(self, rgb: np.ndarray, depth: np.ndarray, diagnostics: dict | None = None) -> bool:
        """Verify distributed support on the original plane even when corners disappear."""
        mask = tray_mask(rgb)
        a, b, c, d = self.corners
        x, y = np.meshgrid(np.linspace(.1, .9, 7), np.linspace(.1, .9, 5))
        x, y = x[..., None], y[..., None]
        pixels = (1-y)*((1-x)*a+x*b) + y*((1-x)*c+x*d)
        u, v = np.rint(pixels).astype(int).transpose(2, 0, 1)
        expected = -self.distance / (self.up[0]*(u-self.intr.cx)/self.intr.fx
                                     + self.up[1]*(v-self.intr.cy)/self.intr.fy + self.up[2])
        z = depth[v, u]
        hits = (mask[v, u] > 0) & (abs(z-expected) < .015)
        foreground = (z > .15) & (z < expected-.015)
        supported = hits.sum() >= 5 and hits.any(0).sum() >= 2 and hits.any(1).sum() >= 2
        status = "partial" if supported else "missing"
        if hits.sum() >= 20:
            status = "visible"
        elif foreground.sum() >= 25 and not supported:
            status = "occluded"
        # A translated, intact outline contradicts the stored reference.
        # An arm covering a corner changes the outline non-rigidly.
        current = tray_corners(rgb)
        if current is not None:
            delta = current - self.corners
            shift = np.median(delta, axis=0)
            if np.linalg.norm(shift) > 8 and np.max(np.linalg.norm(delta-shift, axis=1)) < 6:
                supported, status = False, "moved"
        if diagnostics is not None:
            diagnostics.update(tray_visibility=status, tray_hits_grid=int(hits.sum()))
        return bool(supported)

    def foreground_fraction(
        self, side: str, error: np.ndarray, gap: float, radius: float, depth: np.ndarray
    ) -> float:
        """Count rays obstructed in front of the predicted bottle, including by the arm."""
        base = self.targets[side] - self.basis.T @ error
        lateral = np.cross(self.up, base)
        lateral /= max(np.linalg.norm(lateral), 1e-6)
        axis = base + (gap + np.linspace(.035, .18, 10)[:, None])*self.up
        probes = (axis[:, None, :] + np.array([-.5, 0., .5])[:, None]*radius*lateral).reshape(-1, 3)
        if np.min(probes[:, 2]) <= .15:
            return 0.
        rays = probes / probes[:, 2:]
        u = np.rint(self.intr.fx*rays[:, 0]+self.intr.cx).astype(int)
        v = np.rint(self.intr.fy*rays[:, 1]+self.intr.cy).astype(int)
        inside = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
        z = depth[v[inside], u[inside]]
        horizontal = np.linalg.norm(rays[inside] @ self.basis.T, axis=1)
        ahead = (probes[inside, 2]-z)*horizontal
        return float(np.count_nonzero((z > .15) & (ahead > radius+.025)) / len(probes))

    def mask_error(
        self, side: str, result: Detection, radius: float, gap: float, pinn: Stable13 | None,
        predicted: np.ndarray | None, diagnostics: dict, *, cap_bias: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Fuse independent instances in tray XY, using only matched RGB and depth."""
        if predicted is not None:
            fraction = self.foreground_fraction(side, predicted, gap, radius, result.depth_m)
            diagnostics["foreground_fraction"] = round(fraction, 3)
        masks = bottle_masks(result)
        diagnostics.update(ego_masks=len(masks), body_fit_status="no_mask")
        candidates = []
        for mask in masks:
            info = {"foreground_fraction": diagnostics.get("foreground_fraction", 0.)}
            point = cap_point(result.rgb, mask, result.depth_m, self.intr)
            cap = None
            cap_mode = "rgbd"
            if point is not None:
                if pinn is not None and .07 <= point[2] <= .42:
                    corrected = pinn.compensate(point[2:])[0]
                    if np.isfinite(corrected) and abs(corrected-point[2]) <= .008:
                        point = point * (corrected/point[2])
                        cap_mode = "pinn"
                height = float(point @ self.up + self.distance - gap)
                info["cap_height_mm"] = round(height * 1000, 2)
                if .12 <= height <= .34:
                    cap = self.basis @ (self.targets[side] - point)
                    if cap_bias is not None:
                        cap = cap + cap_bias
            # A TCP-gated cloud cannot measure its own registration error. Fit
            # the isolated instance first, then use priors for a narrow label.
            isolated = len(self.slots) == 1 and len(masks) == 1
            prior = predicted if predicted is not None else cap
            body = self.body_error(side, result.rgb, result.depth_m, radius, gap, pinn=pinn,
                                   predicted_error=None if isolated else prior,
                                   instance_mask=mask, diagnostics=info)
            info["independent_body"] = int(isolated and body is not None)
            if (isolated and body is None and (info["body_fit_status"] == "no_arc"
                    or (info["body_fit_status"] == "insufficient_depth" and info["foreground_fraction"] >= .3))
                    and (cap is not None or prior is not None)):
                body = self.body_error(side, result.rgb, result.depth_m, radius, gap, pinn=pinn,
                                       predicted_error=cap if cap is not None else prior,
                                       instance_mask=mask, diagnostics=info)
            if cap is not None:
                info.update(cap_x_mm=round(1000*cap[0], 2), cap_y_mm=round(1000*cap[1], 2))
            if body is not None:
                info.update(body_x_mm=round(1000*body[0], 2), body_y_mm=round(1000*body[1], 2))
            if cap is not None and body is not None:
                delta = np.linalg.norm(body-cap)
                info["cap_delta_mm"] = round(1000*delta, 2)
                if delta > .015:
                    diagnostics.update(info)
                    diagnostics["body_fit_status"] = "cap_mismatch"
                    continue
                body = .65*body + .35*cap
                info["body_method"] = "mask+cap"
                if cap_mode == "pinn":
                    info["body_depth_mode"] = cap_mode
            elif (cap is not None and len(self.slots) == 1
                  and info["body_fit_status"] in ("insufficient_depth", "no_arc")):
                body = cap
                info.update(body_arc_status=info["body_fit_status"], body_fit_status="ok",
                            body_method="mask_cap", body_depth_mode=cap_mode)
            if body is None:
                diagnostics.update(info)
                continue
            residual = float(np.linalg.norm(body-predicted)) if predicted is not None else 0.
            candidates.append((residual, body, info))
        candidates.sort(key=lambda item: item[0])
        if not candidates:
            return None
        if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < .015:
            diagnostics["body_fit_status"] = "ambiguous_mask"
            return None
        _, error, info = candidates[0]
        diagnostics.update(info)
        return error

    def supports_bottle(self, side: str, error: np.ndarray, radius: float) -> bool:
        """Check that the projected bottle footprint fits inside the tray."""
        polygon = np.array([self.basis @ self.intersect(self.corners[i], 0.)
                            for i in (0, 1, 3, 2)], dtype=np.float32)
        center = self.basis @ self.targets[side] - error
        return cv2.pointPolygonTest(polygon, tuple(center), True) >= radius + .004

    def body_error(
        self, side: str, rgb: np.ndarray, depth: np.ndarray, radius: float, gap: float,
        *, pinn: Stable13 | None = None, diagnostics: dict | None = None,
        predicted_error: np.ndarray | None = None, instance_mask: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Fit a vertical cylinder to the visible blue surface, irrespective of its lower edge."""
        if not 0.015 <= radius <= 0.055:
            if diagnostics is not None:
                diagnostics["body_fit_status"] = "invalid_radius"
            return None
        mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (85, 78, 40), (127, 255, 255))
        if instance_mask is not None:
            mask[~instance_mask] = 0
        v, u = np.where((cv2.erode(mask, np.ones((3, 3), np.uint8)) > 0) & (depth > 0.15) & (depth < 1.5))
        z = depth[v, u]
        compensated = np.zeros(len(z), dtype=bool)
        if pinn is not None:
            valid = z <= .42
            if np.any(valid):
                corrected = pinn.compensate(z[valid])
                if np.all(np.isfinite(corrected)) and np.max(abs(corrected - z[valid])) <= .008:
                    z[valid] = corrected
                    compensated = valid
        points = np.column_stack(
            ((u - self.intr.cx) * z / self.intr.fx, (v - self.intr.cy) * z / self.intr.fy, z)
        )
        height = points @ self.up + self.distance - gap
        xy = points @ self.basis.T
        mid = self.basis[1] @ ((self.targets["left"] + self.targets["right"]) / 2)
        keep = (height > 0.015) & (height < 0.30)
        if len(self.slots) != 1:
            keep &= (xy[:, 1] < mid) == (side == "right")
        if diagnostics is not None:
            diagnostics["body_depth_points"] = int(keep.sum())
        if predicted_error is not None:
            # Reject the blue background before decimation. A prior without
            # current near-surface evidence must never authorize descent.
            expected = self.basis @ self.targets[side] - predicted_error
            diff = expected - xy
            keep &= (abs(np.linalg.norm(diff, axis=1) - radius) <= .015) & (diff @ expected > 0.)
            if diagnostics is not None:
                diagnostics["body_local_points"] = int(keep.sum())
        if keep.sum() < 60:
            # A partial label can verify a known radius but cannot seed a new registration.
            if (predicted_error is not None and diagnostics is not None and instance_mask is not None
                    and diagnostics.get("foreground_fraction", 0.) >= .3 and keep.sum() >= 35):
                label = self._label_center(xy[keep], height[keep], radius, expected)
                if label is not None:
                    center, hits = label
                    diagnostics.update(body_fit_status="ok", body_method="partial_label", sparse_label=1,
                                       body_fit_hits=hits, body_depth_mode="pinn" if compensated[keep].any() else "rgbd")
                    return self.basis @ self.targets[side] - center
            if diagnostics is not None:
                diagnostics["body_fit_status"] = "insufficient_depth"
            return None
        stride = max(1, int(np.ceil(keep.sum() / 360)))
        xy, height = xy[keep][::stride], height[keep][::stride]
        order = np.argsort(height)
        medians = np.array([np.median(xy[idx], axis=0) for idx in [order, *np.array_split(order, 3)]])
        seeds = medians + radius * medians / np.maximum(1e-6, np.linalg.norm(medians, axis=1, keepdims=True))
        fits = self._fit_body(xy, height, radius, seeds, .42)
        if diagnostics is not None:
            diagnostics["body_method"] = "bands" if fits else "circle_pairs"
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
        if fits:
            support, _, center = max(fits, key=lambda fit: (fit[0], -fit[1]))
            if any(n >= .85 * support and np.linalg.norm(other - center) > .015 for n, _, other in fits):
                if diagnostics is not None:
                    diagnostics["body_fit_status"] = "ambiguous"
                return None
        else:
            # A narrow label may not constrain a free circle fit. Confirm the
            # predicted near surface, or bootstrap from the full label width.
            target = self.basis @ self.targets[side]
            prior = target - predicted_error if predicted_error is not None else None
            result = self._label_center(xy, height, radius, prior)
            if result is None:
                if diagnostics is not None:
                    diagnostics["body_fit_status"] = "no_arc"
                return None
            center, support = result
            if diagnostics is not None:
                diagnostics.update(body_method="tcp_label" if prior is not None else "label_width",
                                   body_arc_status="no_arc")
        if diagnostics is not None:
            inliers = abs(np.linalg.norm(xy - center, axis=1) - radius) < .009
            pinn_used = np.any(compensated[keep][::stride] & inliers)
            diagnostics.update(body_fit_hits=support, body_fit_status="ok",
                               body_depth_mode="pinn" if pinn_used else "rgbd")
        return self.basis @ self.targets[side] - center

    @staticmethod
    def _label_center(
        xy: np.ndarray, height: np.ndarray, radius: float, prior: np.ndarray | None
    ) -> tuple[np.ndarray, int] | None:
        """Estimate depth from visible near-surface points at a known radius."""
        seed = np.median(xy, axis=0) if prior is None else prior
        direction = seed / max(np.linalg.norm(seed), 1e-9)
        lateral = np.array([-direction[1], direction[0]])
        across = xy @ lateral
        lo, hi = np.percentile(across, [5, 95])
        if prior is None and not 1.45 * radius <= hi - lo <= 2.1 * radius:
            return None
        side = (hi + lo) / 2 if prior is None else prior @ lateral
        offset = across - side
        depths = xy @ direction + np.sqrt(np.maximum(0., radius**2 - offset**2))
        good = abs(offset) < .92 * radius
        if prior is not None:
            good &= abs(depths - prior @ direction) <= .010
        if good.sum() < 35:
            return None
        front = np.median(depths[good])
        good &= abs(depths - front) <= .006
        if good.sum() < max(35, (.55 if prior is None else .2) * len(xy)):
            return None
        if np.ptp(height[good]) < .030 or np.ptp(across[good]) < (.95 if prior is None else .4) * radius:
            return None
        if prior is None and not (np.any(offset[good] < -.45 * radius) and np.any(offset[good] > .45 * radius)):
            return None
        return side * lateral + np.median(depths[good]) * direction, int(good.sum())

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
    """Identify support from unloaded motors and a stalled downward stroke."""

    def __init__(self) -> None:
        """Start with no candidate contact."""
        self.history: deque[tuple[float, float, float]] = deque()
        self.since: float | None = None
        self.drop = 0.0
        self.descent_start_z: float | None = None
        self.descent_confirmed = False

    def update(self, now: float, z: float, load: float, lead: float, *, tray: bool = False) -> bool:
        """Require sustained contact evidence from distinct, recent samples."""
        if self.history and not 0 < now - self.history[-1][0] <= 0.12:
            self.history.clear()
            self.since = None
            self.descent_start_z = None
            self.descent_confirmed = False
        if tray:
            if self.descent_start_z is None:
                self.descent_start_z = z
            if self.descent_start_z - z > .002 + 1e-12:
                self.descent_confirmed = True
        self.history.append((now, z, load))
        while self.history[0][0] < now - 0.8:
            self.history.popleft()
        before = [(h, f) for t, h, f in self.history if t <= now - 0.25]
        recent = [h for t, h, _ in self.history if t >= now - 0.12]
        if len(before) < 4 or len(recent) < 3:
            self.since = None
            return False
        self.drop = float(np.median([f for _, f in before]) - load)
        travel = before[0][0] - z
        # During tray confirmation allow a 0.03 N fluctuation around the
        # initial 0.8 N unloading threshold while all other cues remain valid.
        unload_threshold = .77 if tray and self.since is not None else .8
        loaded_stall = lead >= .001 and self.drop >= unload_threshold - 1e-12
        if tray:
            # Tray alignment is established by the caller. Use relative encoder
            # travel and unloading, independent of the estimated bottle height.
            loaded_stall |= lead >= .00065 and self.drop >= 1.5
        sufficient_travel = self.descent_confirmed if tray else travel > .001
        candidate = (loaded_stall and sufficient_travel
                     and max(recent) - min(recent) <= (.0002 if tray else .0007))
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
        self.last_loaded: tuple[float, float] | None = None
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
        previous, self.last_loaded = self.last_loaded, None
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
            if self.lifting:
                self.last_loaded = (position, effort)
            self.ready = effort >= self.reference_nm * (0.9 if self.lifting else 1.0)
            if not self.ready:
                self.reason = "GRIP RECOVER" if self.lifting else "GRIP RAMP"
            if effort < self.reference_nm:
                correction = np.degrees((self.reference_nm - effort) / self.kp)
                if self.lifting:
                    # Follow aperture changes without integrating delayed torque samples.
                    lead = position + np.degrees(self.reference_nm / self.kp) - self.request
                    # Keep a slow torque trim for static model error, bounded
                    # by both the instantaneous effort cap and contact travel.
                    tick = min(dt, 0.05)
                    step = 6.0 * tick
                    if previous is not None and effort < previous[1] and position > previous[0]:
                        # Track rapid compression only while both sensors agree.
                        # Never extrapolate beyond the observed aperture change.
                        change = position - previous[0]
                        if change > .35 or (previous[1] - effort >= .05 and effort < 1.4):
                            step = max(step, min(change, 15.0 * tick, .5))
                    self.request += min(step, correction, max(0.5 * tick, lead))
                else:
                    self.request += min(2.0 * min(dt, 0.1), max(0.01, correction))
                if not self.ready and self.request >= self.target_deg:
                    self.reason = "GRIP TRAVEL"
            elif self.lifting and effort > self.reference_nm + .05:
                self.request -= min(2.0 * min(dt, .05), np.degrees((effort - self.reference_nm) / self.kp))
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
        grasp_offset_tcp: np.ndarray | None = None,
        calibration: EgoCalibration | None = None,
        hold: GripHold | None = None,
        pinn: Stable13 | None = None,
        pinn_shadow: bool = True,
        fixed_place: bool = False,
    ) -> None:
        """Initialize one transport and placement after pickup."""
        self.side = side
        self.model = model
        self.pickup_z = pickup_z
        self.radius = radius
        self.start = now
        self.phase = "transfer" if fixed_place else "carry"
        self.fixed_place = fixed_place
        self.path: FixedPath | None = None
        self.path_error = ""
        self.grip = grip_target
        self.hold = hold
        self.pinn = pinn
        self.pinn_shadow = pinn_shadow
        self.body_depth_mode = "rgbd"
        self.q_cmd: np.ndarray | None = None
        self.xy_anchor: np.ndarray | None = None
        self.grasp_offset_tcp = grasp_offset_tcp
        self.calibration = calibration
        self.target_samples: deque[np.ndarray] = deque(maxlen=3)
        self.target_world: np.ndarray | None = None
        self.locked_slot: np.ndarray | None = None
        self.cap_heights: deque[float] = deque(maxlen=7)
        self.tcp_bias = np.zeros(2)
        self.cap_bias = np.zeros(2)
        self.cap_samples: deque[tuple[float, np.ndarray]] = deque(maxlen=5)
        self.bias_samples: deque[tuple[float, np.ndarray]] = deque(maxlen=9)
        self.tip = RightTip() if side == "right" else None
        self.tcp_history: deque[tuple[float, np.ndarray]] = deque(maxlen=16)
        self.raise_origin: float | None = None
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
        self.last_mask_stamp = -np.inf

        self.raising_clearance = False
        self.carry_dt = 0.0
        self.carry_z: float | None = None
        self.measured_q: np.ndarray | None = None
        self.lift_bias = np.zeros(len(ARM_JOINTS))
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
        _, current = self.model.fk(self.q_cmd - self.lift_bias)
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
        self.cap_samples.clear()
        self.bias_samples.clear()
        self.target_samples.clear()
        self.carry_blocked = True
        self.above_samples = 0
        self.aligned = 0
        self.contact = Contact()
        return self.command()

    @staticmethod
    def _stable_offset(
        samples: deque[tuple[float, np.ndarray]], stamp: float, delta: np.ndarray
    ) -> np.ndarray | None:
        """Keep five agreeing samples across brief gaps, excluding stale data and outliers."""
        if samples and stamp <= samples[-1][0]:
            return None
        while samples and stamp-samples[0][0] > .5:
            samples.popleft()
        samples.append((stamp, delta))
        if len(samples) < 5:
            return None
        offsets = np.array([offset for _, offset in samples])
        median = np.median(offsets, axis=0)
        inliers = np.linalg.norm(offsets-median, axis=1) <= .005
        if inliers.sum() < 5 or not inliers[-1]:
            return None
        median = np.median(offsets[inliers], axis=0)
        if np.linalg.norm(median) <= .045 and np.max(np.linalg.norm(offsets[inliers]-median, axis=1)) <= .005:
            return median
        return None

    def _observe_cap(self, stamp: float, rec: dict) -> None:
        """Estimate cap-to-body offset only from simultaneous independent fits."""
        if rec.get("independent_body") and "cap_x_mm" in rec and rec.get("ego_masks") == 1:
            delta = np.array([rec["body_x_mm"]-rec["cap_x_mm"], rec["body_y_mm"]-rec["cap_y_mm"]])
            offset = self._stable_offset(self.cap_samples, stamp, self.cap_bias+delta*.001)
            if offset is not None:
                self.cap_bias = offset
        rec.update(cap_bias_x_mm=round(self.cap_bias[0]*1000, 2),
                   cap_bias_y_mm=round(self.cap_bias[1]*1000, 2))

    def _correct_prediction(
        self, stamp: float, raw: np.ndarray, visual: np.ndarray, rec: dict
    ) -> np.ndarray:
        """Learn a bounded XY translation from independent, consistent bottle observations."""
        delta = visual - raw
        rec.update(tcp_residual_x_mm=round(delta[0]*1000, 2), tcp_residual_y_mm=round(delta[1]*1000, 2))
        # Never let a cap alone or a fit seeded by the prediction move the reference.
        if (rec.get("independent_body") or rec.get("tip_source") == "estimated") and self.phase in ("carry", "align"):
            offset = self._stable_offset(self.bias_samples, stamp, delta)
            if offset is not None:
                if np.linalg.norm(offset-self.tcp_bias) > .005:
                    self.above_samples = self.aligned = 0
                self.tcp_bias = offset
        rec.update(tcp_bias_x_mm=round(self.tcp_bias[0]*1000, 2),
                   tcp_bias_y_mm=round(self.tcp_bias[1]*1000, 2))
        return raw + self.tcp_bias

    def _motion_since(self, stamp: float) -> np.ndarray:
        """Interpolate encoder XY at image acquisition to remove inference latency."""
        times, points = zip(*self.tcp_history, strict=True)
        then = np.array([np.interp(stamp, times, axis) for axis in np.asarray(points).T])
        return points[-1] - then

    def _tip_observation(
        self, tray: Tray, rgb: np.ndarray, depth: np.ndarray, gap: float, stamp: float,
        rotation: np.ndarray, bottle: np.ndarray, rec: dict,
    ) -> np.ndarray | None:
        """Use the image-left finger and encoder pose without a bottle detector."""
        if self.tip is None:
            raise ValueError("Leftmost fingertip tracking requires the right gripper")
        motion = self._motion_since(stamp)
        reference = self.target_world-bottle+motion if self.calibration is not None else None
        error = self.tip.observe(tray, rgb, depth, gap, stamp, rotation, self.radius, reference,
                                 None if self.pinn_shadow else self.pinn, rec)
        return None if error is None else error-motion

    def _slot_observation(
        self, tray: Tray, rgb: np.ndarray, depth: np.ndarray, gap: float, predicted: np.ndarray,
        now: float, stamp: float, detection: Detection | None, rec: dict,
    ) -> np.ndarray | None:
        """Check the locked encoder estimate against a current lid or a fresh bottle mask."""
        pinn = self.pinn if not self.pinn_shadow else None
        motion = self._motion_since(stamp)
        height_ref = np.median(self.cap_heights) if self.cap_heights else None
        candidates = []
        for region in white_caps(rgb):
            point = backproject_cap(region, depth, tray.intr)
            if point is None:
                continue
            mode = "rgbd"
            if pinn is not None and .07 <= point[2] <= .42:
                corrected = pinn.compensate(point[2:])[0]
                if np.isfinite(corrected) and abs(corrected-point[2]) <= .008:
                    point = point * (corrected/point[2])
                    mode = "pinn"
            height = float(point @ tray.up + tray.distance - gap)
            if not .12 <= height <= .34 or (height_ref is not None and abs(height-height_ref) > .025):
                continue
            error = tray.basis @ (tray.targets[self.side]-point) + self.cap_bias - motion
            delta = float(np.linalg.norm(error-predicted))
            if delta <= .045:
                candidates.append((delta, error, height, mode))
        rec["cap_candidates"] = len(candidates)
        if len(candidates) == 1:
            self.last_mask_stamp = max(self.last_mask_stamp, stamp)
            delta, error, height, mode = candidates[0]
            rec.update(cap_height_mm=round(height*1000, 2), body_method="white_cap",
                       cap_x_mm=round(error[0]*1000, 2), cap_y_mm=round(error[1]*1000, 2),
                       body_depth_mode=mode, body_fit_status="ok")
            rec["tcp_visual_delta_mm"] = round(delta*1000, 2)
            return error
        # The asynchronous segmentation is supplementary. Never count a repeated
        # result as new evidence, and never wait on its inference to move in XY.
        if (detection is not None and detection.camera == "ego" and detection.rgb is not None
                and detection.rgb.shape == rgb.shape and detection.depth_m is not None
                and detection.depth_m.shape == depth.shape and 0 <= now-detection.t <= .12
                and detection.t > self.last_mask_stamp):
            self.last_mask_stamp = detection.t
            motion = self._motion_since(detection.t)
            rec.update(mask_frame=detection.frame_id, mask_age_ms=round(1000*(now-detection.t), 1))
            error = tray.mask_error(self.side, detection, self.radius, gap, pinn, predicted+motion, rec,
                                    cap_bias=self.cap_bias)
            if error is not None:
                return error-motion
        else:
            rec["body_fit_status"] = "no_fresh_mask"
        return None

    def status(self) -> str:
        row = self.trace[-1] if self.trace else {}
        details = [self.reason] if self.reason else []
        if "tcp_tilt_deg" in row and self.reason != "MOTOR":
            joints = " ".join(f"J{i}={row[f'joint{i}_lag_deg']:+.2f}°" for i in range(1, len(ARM_JOINTS) + 1))
            details.append(f"TCP 傾角 {row['tcp_tilt_deg']:.2f}° | {joints}")
        if "lower_locked_axes" in row:
            details.append(f"{row['lower_locked_axes']} 固定 | 預估 ΔZ {row['lower_step_z_mm']:+.2f} mm")
            if "predicted_tilt_deg" in row:
                details.append(f"TCP 預測傾角 {row['predicted_tilt_deg']:.3f}°")
        if "limit_axes" in row:
            details.append(f"限位 {row['limit_axes']}")
        if "left_mm" in row:
            details.append(f"向左 {row['left_mm']:.1f}/220 mm | 下降 {row['down_mm']:.1f}/35 mm")
        if "pose_recovery" in row:
            details.append(f"姿態恢復 {row['pose_recovery']} | 淨空 {row['gap_mm']:.1f} mm")
        if "tray_visibility" in row and row["tray_visibility"] != "visible":
            details.append(f"托盤 {row['tray_visibility']} {row['tray_hits_grid']}/35")
        if "slot_distance_mm" in row:
            details.append(f"放置點 {row['slot_distance_mm']:.1f} mm | {row.get('xy_source')} | "
                           f"對準 {row.get('aligned_samples', 0)}/{row['alignment_required']}")
        elif row.get("body_method") == "right_left_tip":
            details.append(f"右爪左尖端 {row['body_fit_status']} | 盤上確認 {row.get('above_samples', 0)}/3")
        elif "body_fit_status" in row:
            details.append(f"瓶身定位 {row['body_fit_status']} | 盤上確認 {row.get('above_samples', 0)}")
        return " | ".join(details)

    def _move(self, delta: np.ndarray, dt: float, *, level: bool = True) -> None:
        # Resolve increments at the loaded pose, then add them to the actual
        # motor target. Applying IK at the unloaded target reverses corrections
        # when wrist sag carries the measured axis across vertical.
        q = self.measured_q
        r, _ = self.model.fk(q)
        angular = np.zeros(3)
        if level and self.phase in ("carry", "align"):
            axis = np.cross(r[:, 0], [0., 0., 1.])
            sine = np.linalg.norm(axis)
            if sine > 1e-9:
                angle = min(np.arctan2(sine, r[2, 0]), np.deg2rad(8 * dt))
                angular = r.T @ (axis * (angle / sine))
        if np.any(angular):
            dq = self.model.tcp_twist_to_dq(q, np.r_[r.T @ delta, angular])
        else:
            dq = self.model.tcp_translation_to_dq(q, r.T @ delta)
        lag7 = self.q_cmd[6] - q[6]
        recovering = bool(np.any(angular) and r[2, 0] < np.cos(np.deg2rad(5.)))
        limit7 = np.deg2rad(4.5 if recovering else 5.)
        lowering = self.phase == "lower" and delta[2] < 0
        horizontal = self.phase in ("carry", "align") and np.linalg.norm(delta[:2]) > 1e-8
        locked = np.zeros(len(ARM_JOINTS), dtype=bool)
        twist = np.r_[r.T @ delta, angular]
        if lowering:
            # IK uses the loaded encoder pose; end stops also apply to the
            # motor command, which may lead those encoders under load.
            while True:
                dq *= min(1., np.deg2rad(12 * dt) / max(1e-9, np.max(np.abs(dq))))
                target = self.model.q_to_deg(self.q_cmd + dq)
                lock2 = (self.side == "right" and not locked[1]
                         and target[1] < self.model.clip_deg(target)[1])
                lock7 = not locked[6] and max(abs(lag7), abs(lag7 + dq[6])) >= np.deg2rad(4.8)
                if not (lock2 or lock7):
                    break
                locked[1] |= lock2
                locked[6] |= lock7
                dq = self.model.tcp_twist_to_dq(q, twist, locked_joints=locked,
                                                rotation_weight=.05 if locked[6] else 1.)
            if locked[6]:
                self.trace[-1].update(j7_limited=1, j7_redistributed=1)
        else:
            if abs(lag7 + dq[6]) > limit7 and lag7 * dq[6] > 0:
                if recovering or horizontal:
                    locked[6] = True
                    dq = self.model.tcp_twist_to_dq(q, twist, locked_joints=locked,
                                                    rotation_weight=.05 if horizontal else 1.)
                    self.trace[-1]["j7_redistributed"] = 1
                else:
                    dq *= max(0., limit7 - abs(lag7)) / abs(dq[6])
                self.trace[-1]["j7_limited"] = 1
            dq *= min(1., np.deg2rad(12 * dt) / max(1e-9, np.max(np.abs(dq))))
        if np.any(angular):
            predicted = self.model.fk(q + dq)[0][2, 0]
            self.trace[-1]["predicted_tilt_deg"] = round(float(np.degrees(np.arccos(np.clip(predicted, -1., 1.)))), 3)
            if recovering and predicted <= r[2, 0]:
                self.pause("LEVEL DIRECTION")
                return
        if np.any(locked):
            candidate_r, candidate_p = self.model.fk(q + dq)
            step = candidate_p - self.model.fk(q)[1]
            if locked.sum() == 1:
                self.trace[-1].update(six_axis_xy_mm=round(float(np.linalg.norm(step[:2])) * 1000, 3),
                                  six_axis_dz_mm=round(float(step[2]) * 1000, 3))
            if lowering:
                axes = ",".join(f"J{i+1}" for i in np.flatnonzero(locked))
                self.trace[-1].update(lower_locked_axes=axes, lower_step_z_mm=round(1000 * float(step[2]), 3))
                axis_z = candidate_r[2, 0]
                predicted_tilt = np.degrees(np.arccos(np.clip(axis_z, -1., 1.)))
                self.trace[-1]["predicted_tilt_deg"] = round(float(predicted_tilt), 3)
                tilt_ok = axis_z >= np.cos(np.deg2rad(10.))
                if step[2] >= 0 or np.linalg.norm(step[:2]) > -step[2] * .15 or not tilt_ok:
                    self.reason = f"{axes} PATH"  # Keep sampling motor contact during a path hold.
                    return
            if horizontal and (step[:2] @ delta[:2] <= 0 or abs(step[2] - delta[2]) > .0005
                               or candidate_r[2, 0] < np.cos(np.deg2rad(5.))):
                self.pause("J7 PATH")
                return
        deg = self.model.q_to_deg(self.q_cmd + dq)
        if not np.isfinite(deg).all():
            self.pause("LIMIT")
            return
        if np.any(deg != self.model.clip_deg(deg)):
            rec = self.trace[-1]
            rec.update({f"j{i}_requested_deg": round(float(v), 4) for i, v in enumerate(deg, 1)})
            blocked = deg != self.model.clip_deg(deg)
            rec["limit_axes"] = ",".join(f"J{i+1}" for i in np.flatnonzero(blocked))
            self.pause("LIMIT")
            return
        self.q_cmd = self.q_cmd + dq

    def _fixed_step(
        self, now: float, dt: float, q: np.ndarray, pos: np.ndarray, load: float, tilt: float, lag: float,
    ) -> dict[str, float]:
        rec = self.trace[-1]
        if self.path_error:
            return self.pause(self.path_error)
        if lag > 5. or tilt > 5.:
            return self.pause("POSE FOLLOW" if lag > 5. else "POSE TILT")
        if self.path is None:
            try:
                self.path = FixedPath(self.model, q, self.q_cmd)
            except ValueError as exc:
                self.path_error = str(exc)
                return self.pause(self.path_error)
            self.start = now
        path = self.path
        x, left, z = pos-path.origin
        down = -z
        lowering = self.phase == "lower"
        rec.update(left_mm=round(left*1000, 3), down_mm=round(down*1000, 3),
                   x_drift_mm=round(x*1000, 3), path_mm=round(path.progress*1000, 3))
        if now-self.start > 30:
            return self.pause("PATH TIMEOUT")
        if abs(x) > .005 or (abs(left-LEFT) if lowering else abs(z)) > .005:
            return self.pause("PATH DRIFT")
        if not lowering:
            if left > LEFT+.0025:
                return self.pause("PATH OVERSHOOT")
            arrived = path.progress >= LEFT-1e-8 and np.linalg.norm([x, left-LEFT, z]) <= .0025
            self.aligned = self.aligned+1 if arrived else 0
            if self.aligned >= 3:
                self.phase = "lower"
                self.anchor = pos.copy()
                self.aligned = 0
                self.start = now
                self.contact = Contact()
            else:
                self.q_cmd = path.advance(self.q_cmd, left, False, dt)
            return self.command()

        travel = float(self.anchor[2]-pos[2])
        lead = path.progress-LEFT-travel
        contact = self.contact.update(now, pos[2], load, lead)
        rec.update(down_mm=round(travel*1000, 3), lead_mm=round(lead*1000, 3),
                   unload_n=round(self.contact.drop, 3), contact=int(contact))
        if travel > DOWN+.0025:
            return self.pause("PATH OVERSHOOT")
        at_end = path.progress >= LEFT+DOWN-1e-8 and travel >= DOWN-.0005
        self.aligned = self.aligned+1 if at_end else 0
        if contact or self.aligned >= 3:
            self.phase = "release"
            rec["release_trigger"] = "motor_contact" if contact else "encoder_35mm"
        elif self.contact.since is not None:
            self.reason = "CONTACT"
        else:
            self.q_cmd = path.advance(self.q_cmd, LEFT+travel, True, dt)
        return self.command()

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
        use_masks: bool = False,
        use_tip: bool = False,
        detection: Detection | None = None,
    ) -> dict[str, float]:
        """Consume one time-stamped camera and motor sample."""
        r, pos = self.model.fk(q)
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
        if not np.isfinite(np.r_[q, last_q, grip, load, stamp, now]).all():
            return self.pause("MOTOR")
        self.measured_q = q.copy()
        if self.fixed_place:
            self.q_cmd = last_q.copy()
        if self.phase in ("carry", "align"):
            self.q_cmd = last_q.copy()
            self.carry_dt = dt
            if self.carry_z is None:
                self.carry_z = float(pos[2])
                # Loaded actuator lead belongs to the motor, not the TCP pose.
                self.lift_bias = np.where(abs(last_q - q) <= np.deg2rad(5.), last_q - q, 0.)
                rec["handoff_j7_bias_deg"] = round(float(self.model.q_to_deg(self.lift_bias)[6]), 3)
        commanded_z = self.model.fk(last_q - self.lift_bias)[1][2]
        rec.update(measured_z_mm=rec["z_mm"], command_z_mm=round(1000 * commanded_z, 3),
                   motor_target_z_mm=round(1000 * self.model.fk(last_q)[1][2], 3),
                   z_lead_mm=round(1000 * (commanded_z - pos[2]), 3), raise_mm=0.)
        bottle = None
        if use_tip or use_masks or self.grasp_offset_tcp is not None:
            offset = (r @ self.grasp_offset_tcp)[:2] if self.grasp_offset_tcp is not None else np.zeros(2)
            rec["offset_source"] = "grasp" if self.grasp_offset_tcp is not None else "tcp_center"
            bottle = pos[:2] + offset
            self.tcp_history.append((now, bottle))
            rec.update(bottle_world_x_mm=round(bottle[0]*1000, 2), bottle_world_y_mm=round(bottle[1]*1000, 2),
                       grasp_dx_mm=round(offset[0]*1000, 2), grasp_dy_mm=round(offset[1]*1000, 2))
        errors = self.model.q_to_deg(last_q) - self.model.q_to_deg(q)
        lag = round(float(np.max(abs(errors))), 9)
        tilt = float(np.degrees(np.arccos(np.clip(r[2, 0], -1., 1.))))
        rec.update(joint_lag_max_deg=round(lag, 3), tcp_tilt_deg=round(tilt, 3))
        rec.update({f"joint{i}_lag_deg": round(float(error), 3) for i, error in enumerate(errors, 1)})
        rec.update(j7_obs_deg=round(float(self.model.q_to_deg(q)[6]), 3),
                   j7_sent_deg=round(float(self.model.q_to_deg(last_q)[6]), 3))
        # Allow encoder jitter around the held J7 target during tray descent/release.
        follow_blocked = lag > 5.
        if not self.fixed_place and self.phase in ("lower", "release"):
            follow_blocked = np.max(abs(errors[:6])) > 5. + 1e-9 or abs(errors[6]) > 5.1 + 1e-9
        if self.phase == "release":
            if follow_blocked:
                return self.pause("POSE FOLLOW")
            self.grip = max(-60.0, self.grip - 40 * dt)
            if self.grip <= -60 and grip < -53:
                self.phase = "placed"
            return self.command()
        if self.hold is not None:
            previous_grip = self.grip
            self.grip = self.hold.command(grip, grip_torque, dt)
            rec["grip_step_deg"] = round(self.grip - previous_grip, 3)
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
        if self.fixed_place:
            return self._fixed_step(now, dt, q, pos, load, tilt, lag)
        # Only fresh body observations may authorize handoff or XY alignment.
        # During lowering the encoders own XY drift and contact is motor-only.
        if tray is None:
            if self.phase != "carry":
                return self.pause("TRAY UNLOCKED")
            # The tray height is still unknown. Keep the lifted TCP height,
            # using the pickup plane only to check transport clearance.
            self.above_samples = 0
            self.xy_anchor = None
            rec.update(above_tray=0, above_samples=0, xy_source="tray_search")
            lift = float(pos[2] - self.pickup_z)
            rec["pickup_clearance_mm"] = round(1000 * lift, 2)
            if not .035 <= lift <= .16:
                return self.pause("CLEARANCE")
            if lag > 5. or tilt > 10.:
                return self.pause("POSE FOLLOW" if lag > 5. else "POSE TILT")
            self.carry_blocked = False
            self.reason = "TRAY SEARCH"
            return self.command()
        if getattr(tray, "slots", ()) and not tray.slot_fits(self.side, self.radius):
            return self.pause("TRAY CAPACITY")
        if self.calibration is not None and bottle is not None:
            # The registered camera origin and orientation are independent of
            # bottle detection. Use the same basis for all tray footprint checks.
            tray = replace(tray, basis=self.calibration.rotation[:2])
            if self.locked_slot is None:
                self.target_world = self.calibration.world(tray.targets[self.side])[:2]
            rec.update(world_source="tray_calibration", target_world_x_mm=round(1000*self.target_world[0], 2),
                       target_world_y_mm=round(1000*self.target_world[1], 2))
        fresh = rgb is not None and depth is not None and 0 <= now - stamp <= 0.12 and stamp > self.last_stamp
        if fresh:
            self.last_stamp = stamp
            if tray.visible(rgb, depth, rec):
                self.tray_seen = stamp
        visible = fresh and self.tray_seen == stamp
        cached = (self.phase in ("carry", "align") and rec.get("tray_visibility") == "occluded"
                  and 0 <= now - self.tray_seen <= .25)
        if not visible and not cached:
            if not fresh and stamp == self.last_stamp and 0 <= now - stamp <= 0.12:
                return self.command()
            return self.pause("TRAY" if fresh else "EGO")
        gap = pos[2] - self.pickup_z - tray.surface_offset
        rec["gap_mm"] = round(1000 * gap, 2)
        if not -0.006 <= gap <= 0.16:
            return self.pause("BOUNDS")
        transporting = self.phase in ("carry", "align")
        if transporting:
            # Finish the vertical retreat before rotating, with 2 mm hysteresis.
            self.raising_clearance = gap < (.037 if self.raising_clearance else .035)
            if not self.raising_clearance:
                self.raise_origin = None
        if follow_blocked or tilt > 10. + 1e-9:
            self.pause("POSE FOLLOW" if follow_blocked else "POSE TILT")
            degrees = self.model.q_to_deg(q)
            if (not transporting or not visible or lag > 10. or tilt > 15.
                    or gap < 0. or np.any(degrees != self.model.clip_deg(degrees))):
                return self.command()
            if lag > 5.:
                # Back off only excess lead, without dropping all load support.
                excess = last_q - q - np.clip(last_q - q, -np.deg2rad(4.8), np.deg2rad(4.8))
                step = np.deg2rad(6. * dt)
                self.q_cmd -= np.where(abs(errors) > 5., np.clip(excess, -step, step), 0.)
                rec["pose_follow_trim"] = 1
                return self.command()
        if transporting and (tilt > 5. or self.raising_clearance):
            self.pause("POSE LEVEL" if tilt > 5. else "CLEARANCE")
            if visible and self.carry_z is not None:
                _, commanded = self.model.fk(self.q_cmd - self.lift_bias)
                if self.raising_clearance:
                    # Re-estimate static sag once per retreat, never on every
                    # stalled tick. Keep the actual motor commands continuous.
                    if self.raise_origin is None:
                        self.raise_origin = float(pos[2])
                        self.lift_bias = last_q - q
                        commanded = pos
                        rec["raise_referenced"] = 1
                    self.carry_z = max(self.carry_z, self.pickup_z + tray.surface_offset + .038)
                    raise_by = np.clip(min(.038 - gap, pos[2] + .005 - commanded[2],
                                           self.carry_z + .005 - commanded[2]), 0., .010 * dt)
                    rec.update(pose_recovery="raise", raise_requested_mm=round(1000 * raise_by, 3),
                               raise_progress_mm=round(1000 * (pos[2] - self.raise_origin), 3))
                    if raise_by <= 1e-8:
                        self.reason = "CLEARANCE LEAD"
                    self._move(np.array([0., 0., raise_by]), dt, level=False)
                else:
                    rec["pose_recovery"] = "level"
                    raise_by = np.clip(self.carry_z - commanded[2], 0., .010 * dt)
                    self._move(np.array([0., 0., raise_by]), dt)
                next_z = self.model.fk(self.q_cmd - self.lift_bias)[1][2]
                rec.update(next_z_mm=round(next_z * 1000, 3), raise_mm=round((next_z - commanded[2]) * 1000, 3))
            return self.command()
        if not fresh and 0 <= now - stamp <= 0.12 and stamp == self.tray_seen:
            return self.command()
        if self.phase == "lower":
            error = self.anchor[:2] - pos[:2]
            rec["xy_source"] = "encoder"
        elif self.phase == "align" and self.locked_slot is not None:
            if bottle is None or not visible:
                return self.pause("TRAY VERIFY")
            predicted = self.locked_slot - bottle
            rec.update(slot_world_x_mm=round(self.locked_slot[0]*1000, 2),
                       slot_world_y_mm=round(self.locked_slot[1]*1000, 2),
                       tcp_error_x_mm=round(predicted[0]*1000, 2), tcp_error_y_mm=round(predicted[1]*1000, 2),
                       tcp_bias_x_mm=round(self.tcp_bias[0]*1000, 2), tcp_bias_y_mm=round(self.tcp_bias[1]*1000, 2))
            if use_tip:
                visual = self._tip_observation(tray, rgb, depth, gap, stamp, r, bottle, rec)
            else:
                visual = self._slot_observation(tray, rgb, depth, gap, predicted, now, stamp, detection, rec)
            if visual is None:
                if rec.get("body_fit_status") == "cap_mismatch" or rec.get("cap_candidates", 0) > 1:
                    return self.pause("VISION CONFLICT")
                rec.update(xy_source="locked_tcp", encoder_only=1)
                error = predicted
            else:
                residual = float(np.linalg.norm(visual-predicted))
                rec["tcp_visual_delta_mm"] = round(1000*residual, 2)
                if not np.isfinite(residual) or residual > .015:
                    rec["body_fit_status"] = "tcp_mismatch"
                    return self.pause("VISION CONFLICT")
                error = (predicted+visual)/2
                self.body_depth_mode = rec["body_depth_mode"]
                source = "white_cap+tcp" if rec["body_method"] == "white_cap" else "ego_mask+tcp"
                rec.update(xy_source="tip+tcp" if use_tip else source, encoder_only=0)
        else:
            pinn = self.pinn if not self.pinn_shadow else None
            predicted = None
            if bottle is not None and self.target_world is not None:
                predicted = self.target_world - bottle + self.tcp_bias
                rec.update(tcp_error_x_mm=round(predicted[0]*1000, 2), tcp_error_y_mm=round(predicted[1]*1000, 2))
            body_stamp = stamp
            if use_tip:
                error = self._tip_observation(tray, rgb, depth, gap, stamp, r, bottle, rec)
                if error is not None and predicted is not None and visible:
                    predicted = self._correct_prediction(stamp, self.target_world-bottle, error, rec)
                elif (error is None and visible and predicted is not None and 0 <= now-self.body_seen <= .15
                      and tray.supports_bottle(self.side, predicted, 0.) and self.above_samples):
                    rec.update(xy_source="recent_tip", above_samples=self.above_samples)
                    self.reason = "TIP GAP"
                    return self.command()
            elif use_masks:
                error = None
                if (detection is None or detection.camera != "ego" or detection.rgb is None
                        or detection.depth_m is None or detection.rgb.shape != rgb.shape
                        or detection.depth_m.shape != depth.shape or not 0 <= now-detection.t <= .12):
                    rec["body_fit_status"] = "mask_stale_or_missing"
                elif detection.t <= self.last_mask_stamp:
                    rec.update(body_fit_status="mask_repeat", above_samples=self.above_samples,
                               aligned_samples=self.aligned)
                    return self.command()
                else:
                    body_stamp = self.last_mask_stamp = detection.t
                    rec.update(mask_frame=detection.frame_id, mask_age_ms=round(1000*(now-body_stamp), 1))
                    motion = self._motion_since(body_stamp)
                    prior = None if predicted is None else predicted + motion
                    error = tray.mask_error(self.side, detection, self.radius, gap, pinn, prior, rec,
                                            cap_bias=self.cap_bias)
                    if visible:
                        self._observe_cap(body_stamp, rec)
                    occluded = rec.get("foreground_fraction", 0.) >= .3
                    if rec.get("sparse_label") and (predicted is None or now-self.body_seen > .5):
                        error = None
                        rec["body_fit_status"] = "insufficient_depth"
                    if error is not None:
                        error = error - motion
                        if predicted is not None and visible:
                            predicted = self._correct_prediction(body_stamp, self.target_world-bottle, error, rec)
                    elif (visible and (rec.get("body_fit_status") == "insufficient_depth"
                                       or (occluded and rec.get("body_fit_status") in ("no_mask", "no_arc")))
                          and 0 <= now-self.body_seen <= (.5 if occluded else .15) and self.xy_anchor is not None
                          and predicted is not None
                          and np.linalg.norm(self.xy_anchor-pos[:2]-predicted) <= .015):
                        # Keep the handoff votes only. No new vote, XY step or
                        # descent from extrapolation. Alignment needs fresh frames.
                        self.aligned = 0
                        self.reason = "FOREGROUND" if occluded else "DEPTH GAP"
                        if not tray.supports_bottle(self.side, predicted, 0.):
                            self.above_samples = 0
                        rec.update(xy_source="recent_body", above_samples=self.above_samples,
                                   aligned_samples=0, body_age_ms=round(1000*(now-self.body_seen), 1))
                        return self.command()
                    elif rec.get("body_fit_status") in ("ambiguous_mask", "cap_mismatch"):
                        self.bias_samples.clear()
            else:
                error = tray.body_error(self.side, rgb, depth, self.radius, gap, pinn=pinn,
                                        predicted_error=predicted, diagnostics=rec)
            visual = error
            if error is not None and predicted is not None:
                residual = float(np.linalg.norm(error - predicted))
                rec["tcp_visual_delta_mm"] = round(1000 * residual, 2)
                if residual > .015:
                    error = None
                    rec["body_fit_status"] = "tcp_mismatch"
                elif use_tip or use_masks or rec.get("body_method") == "tcp_label":
                    error = (predicted + error) / 2
            if error is not None and self.xy_anchor is not None and now - self.body_seen < 0.5:
                if np.linalg.norm(pos[:2] + error - self.xy_anchor) > 0.025:
                    error = None
                    rec["body_fit_status"] = "target_jump"
            if error is not None:
                if self.phase == "carry" and "cap_x_mm" in rec:
                    self.cap_heights.append(rec["cap_height_mm"]*.001)
                self.body_seen = body_stamp
                self.xy_anchor = pos[:2] + error
                self.body_depth_mode = rec["body_depth_mode"]
                rec["xy_source"] = "tcp+label" if rec.get("body_method") == "tcp_label" else "body"
                if use_tip:
                    rec["xy_source"] = "tip+tcp" if predicted is not None else "tip"
                elif use_masks:
                    rec["xy_source"] = "ego_mask+tcp" if predicted is not None else "ego_mask"
                if bottle is not None and self.target_world is None:
                    # Tray.basis already projects onto the robot XY axes, but
                    # the camera origin differs. Learn translation from paired samples.
                    self.target_samples.append(bottle + error)
                    if len(self.target_samples) == 3:
                        target = np.median(self.target_samples, axis=0)
                        if max(np.linalg.norm(v - target) for v in self.target_samples) <= .008:
                            self.target_world = target
                            rec["world_registered"] = 1
            elif self.phase == "carry":
                self.target_samples.clear()
                if self.xy_anchor is not None and np.linalg.norm(pos[:2] - self.xy_anchor) > 0.38:
                    return self.pause("BOUNDS")
                self.carry_blocked = False
                self.above_samples = 0
                self.reason = "TIP XY" if use_tip else "BODY XY"
                rec.update(above_tray=0, above_samples=0, xy_source="unavailable")
                return self.command()
            else:
                return self.pause("BODY XY")
        distance = np.linalg.norm(error)
        rec.update(x_mm=round(1000 * error[0], 2), y_mm=round(1000 * error[1], 2))
        if not np.isfinite(distance) or distance > 0.38:
            return self.pause("BOUNDS")
        if self.phase in ("carry", "align"):
            checks = [visual] if visual is not None else []
            if self.locked_slot is not None:
                checks.append(predicted)
            elif bottle is not None and self.target_world is not None:
                checks.append(self.target_world - bottle + self.tcp_bias)
            full = all(tray.supports_bottle(self.side, e, self.radius) for e in checks)
            center_inside = len(tray.slots) == 1 and all(
                tray.supports_bottle(self.side, e, 0.) for e in checks
            )
            near = center_inside and all(np.linalg.norm(e) <= .060 for e in checks)
            rec.update(near_slot_one=int(near), center_inside=int(center_inside), footprint_inside=int(full))
        if self.phase == "carry":
            self.carry_blocked = False
            above = ((center_inside or full) and tilt <= 5. and (bottle is None or self.target_world is not None)
                     and (not (use_masks or use_tip) or visible))
            self.above_samples = self.above_samples + 1 if above else 0
            rec.update(above_tray=int(above), above_samples=self.above_samples)
            if self.above_samples >= 3:
                if (use_tip or (use_masks and len(tray.slots) == 1)) and self.target_world is not None:
                    self.locked_slot = self.target_world + self.tcp_bias
                    rec.update(slot_world_x_mm=round(self.locked_slot[0]*1000, 2),
                               slot_world_y_mm=round(self.locked_slot[1]*1000, 2))
                self.phase = "align"
                self.start = now
                rec["handoff"] = "center_inside" if center_inside else "above_tray"
                rec["handoff_depth_mode"] = self.body_depth_mode
            return self.command()
        if self.phase == "align":
            required = 3 if len(tray.slots) == 1 else 5
            rec.update(slot_distance_mm=round(float(distance)*1000, 2), alignment_required=required)
            if now - self.start > 22:
                return self.pause("ALIGN TIMEOUT")
            if not (center_inside or full):
                return self.pause("TRAY EDGE")
            # A single bottle may land anywhere in the 5 cm circle around +1.
            # Keep centering near a tray edge until the footprint fits.
            tolerance = .050 if len(tray.slots) == 1 and full else .008
            if distance > tolerance:
                self.aligned = 0
                velocity = error * min(1.6, 0.025 / distance)
                self._move(np.r_[velocity * dt, 0.0], dt)
            elif visual is None:
                self.aligned = 0
                self.reason = "VERIFY SLOT"
            elif not full or not visible or tilt > 5. or rec.get("sparse_label"):
                self.aligned = 0
                self.reason = "TRAY VERIFY"
            else:
                self.aligned += 1
                if self.aligned >= required:
                    self.phase = "lower"
                    self.anchor = pos.copy()
                    self.lift_bias = self.q_cmd - q
                    self.command_z = float(pos[2])
                    self.descend_start = now
            rec["aligned_samples"] = self.aligned
            return self.command()

        # Right LOWER uses the 10-degree measured pose check above. Temporary
        # holds resume from fresh feedback, regardless of elapsed phase time.
        if np.linalg.norm(pos[:2] - self.anchor[:2]) > 0.008:
            return self.pause("DRIFT")
        if self.side != "right" and (tilt > 5.5 or now - self.descend_start > 20):
            return self.pause("DRIFT")
        sent = self.command_z - self.model.fk(self.q_cmd - self.lift_bias)[1][2]
        lead = sent - (self.anchor[2] - pos[2])
        contact = self.contact.update(now, pos[2], load, lead, tray=True)
        rec.update(descent_confirmed=int(self.contact.descent_confirmed),
                   support_stable_ms=round((now - self.contact.since) * 1000, 1) if self.contact.since is not None else 0.)
        rec.update(lead_mm=round(1000 * lead, 2), unload_n=round(self.contact.drop, 3), contact=int(contact))
        if contact:
            self.phase = "release"
        elif self.side != "right" and tilt > 5.:
            self.reason = "DRIFT"  # Hold all motion but continue sampling contact.
        elif self.contact.since is not None or lead >= 0.003 or gap <= -0.002 or sent >= 0.13:
            self.reason = "CONTACT"
        else:
            speed = 0.008 if gap < 0.025 else 0.015
            self._move(np.array([0.0, 0.0, -min(speed * dt, 0.003 - lead, 0.13 - sent)]), dt)
        return self.command()
