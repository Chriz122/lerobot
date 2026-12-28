"""Register the fixed EGO camera to the base using the empty tray, before grasp."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .servo import Intrinsics


@dataclass(frozen=True)
class EgoCalibration:
    rotation: np.ndarray
    translation: np.ndarray
    spread_m: float

    def world(self, point: np.ndarray) -> np.ndarray:
        return self.rotation @ point + self.translation


def _rectangle(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center, long axis toward base +Y and edge lengths, in metres."""
    box = cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32))).astype(float)
    edges = np.diff(box[:3], axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    axis = edges[np.argmax(lengths)] / max(lengths.max(), 1e-9)
    return box.mean(axis=0), axis if axis[1] > 0 else -axis, np.sort(lengths)


class TrayRegistration:
    """Use independent wrist RGB-D, FK and EGO observations of a common plane."""

    def __init__(self) -> None:
        self.samples: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=5)
        self.result: EgoCalibration | None = None
        self.status = "waiting"
        self.stamp = -np.inf
        self.detail = ""
        self.reported: dict[str, float] = {}

    def observe(
        self, stamp: float, mask: np.ndarray, depth: np.ndarray, intr: Intrinsics,
        camera_r: np.ndarray, camera_p: np.ndarray, ego_corners: np.ndarray,
        ego_basis: np.ndarray, ego_up: np.ndarray,
    ) -> None:
        if self.result is not None or stamp <= self.stamp:
            return
        self.stamp = stamp
        self.status = "wrist_contour"
        self.detail = "無托盤輪廓"
        h, w = mask.shape
        for c in sorted(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                        key=cv2.contourArea, reverse=True):
            x, y, dx, dy = cv2.boundingRect(c)
            area = cv2.contourArea(c) / (w * h)
            edge_distance = min(x, y, w-x-dx, h-y-dy)
            if self.detail == "無托盤輪廓":
                self.detail = f"最大輪廓佔比 {area:.1%} (需 ≥3.5%)，邊距 {edge_distance}px (需 ≥2px)"
            if area < .035:
                break
            if edge_distance < 2:
                continue
            region = cv2.drawContours(np.zeros_like(mask), [c], -1, 255, -1)
            inside = cv2.erode(region & mask, np.ones((9, 9), np.uint8))
            v, u = np.where((inside != 0) & (depth > .10) & (depth < .65))
            self.status = "wrist_depth"
            required = max(450, .50 * np.count_nonzero(inside))
            self.detail = f"腕部有效深度 {len(u)} 點，需 ≥{required:.0f} 點 (100–650 mm)"
            if len(u) < required:
                continue
            z = depth[v, u]
            points = np.column_stack(((u-intr.cx)*z/intr.fx, (v-intr.cy)*z/intr.fy, z))
            world = points @ camera_r.T + camera_p
            floor = np.median(world[:, 2])
            flat = abs(world[:, 2] - floor) < .008
            self.status = "wrist_plane"
            self.detail = f"盤面 ±8 mm 內佔比 {flat.mean():.1%}，需 ≥72%"
            if flat.mean() < .72:
                continue
            normal = np.linalg.eigh(np.cov(world[flat].T))[1][:, 0]
            if abs(normal[2]) < np.cos(np.deg2rad(6.)):
                self.detail = f"盤面傾角 {np.degrees(np.arccos(abs(normal[2]))):.2f}°，需 ≤6°"
                continue
            # Intersect silhouette rays with the measured floor, ignoring rim depth.
            u, v = c[:, 0].T
            rays = np.column_stack(((u-intr.cx)/intr.fx, (v-intr.cy)/intr.fy, np.ones(len(u)))) @ camera_r.T
            if np.max(rays[:, 2]) >= -.10 or camera_p[2] <= floor:
                self.detail = f"射線 Z 最大值 {rays[:, 2].max():.3f}，相機離盤 {(camera_p[2]-floor)*1000:.1f} mm"
                continue
            edge = camera_p + rays * ((floor-camera_p[2])/rays[:, 2:3])
            center, axis, size = _rectangle(edge[:, :2])
            ref, ref_axis, ref_size = _rectangle(ego_corners @ ego_basis.T)
            self.status = "wrist_dimensions"
            coverage = cv2.contourArea(cv2.convexHull(edge[:, :2].astype(np.float32))) / max(size.prod(), 1e-9)
            angle = np.degrees(np.arccos(np.clip(axis @ ref_axis, -1., 1.)))
            self.detail = (f"腕部 {size[1]*1000:.1f}×{size[0]*1000:.1f} mm，"
                           f"EGO {ref_size[1]*1000:.1f}×{ref_size[0]*1000:.1f} mm (容差 15%)，"
                           f"軸差 {angle:.1f}° (≤15°)，覆蓋 {coverage:.1%} (≥74%)，長寬比需 ≥1.15")
            if (np.any(abs(size - ref_size) > .15 * ref_size) or size[1] < 1.15 * size[0]
                    or angle > 15. or coverage < .74):
                continue
            yaw = np.arctan2(ref_axis[0]*axis[1] - ref_axis[1]*axis[0], ref_axis @ axis)
            co, si = np.cos(yaw), np.sin(yaw)
            rotation = np.vstack((np.array([[co, -si], [si, co]]) @ ego_basis, ego_up))
            origin = ego_basis.T @ ref + ego_up * (ego_corners[0] @ ego_up)
            translation = np.r_[center, floor] - rotation @ origin
            if self.samples and stamp - self.samples[-1][0] > .35:
                self.samples.clear()
            self.samples.append((stamp, rotation, translation))
            self.status = "collecting"
            self.detail = f"有效樣本 {len(self.samples)}/5"
            if len(self.samples) == self.samples.maxlen:
                mapped = np.stack([ego_corners @ r.T + t for _, r, t in self.samples])
                deviation = np.linalg.norm(mapped - np.median(mapped, axis=0), axis=2)
                self.status = "unstable"
                self.detail = f"五幀最大偏差 {deviation.max()*1000:.2f} mm，需 ≤8 mm"
                if deviation.max() <= .008:
                    _, r, t = self.samples[int(np.argmin(deviation.max(axis=1)))]
                    self.result = EgoCalibration(r, t, float(deviation.max()))
                    self.status = "locked"
            return
