"""Right gripper's image-left silver bend in the fixed 640x480 EGO view."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .pinn import Stable13
    from .placement import Tray


@lru_cache(maxsize=1)
def _templates() -> np.ndarray:
    # Bandpass responses from 015549 at 27, 30, 36 and 60 s. The bend is
    # (10, 13) inside each 42x22 patch, irrespective of the background.
    with np.load(Path(__file__).with_name("ego_tip_templates.npz")) as data:
        return data["edges"].astype(np.float32) / 2


def left_tip(rgb: np.ndarray, previous: np.ndarray | None, rec: dict) -> np.ndarray | None:
    """Match the upturned metal lip, rejecting near-ties and weak edges."""
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if (w, h) != (640, 480):
        gray = cv2.resize(gray, (640, 480), interpolation=cv2.INTER_AREA)
    scale = np.array([w/640, h/480])
    x, y, right, bottom = 90, 120, 625, 430
    if previous is not None:
        u, v = np.rint(previous/scale).astype(int)
        x, y = max(0, u-55), max(0, v-58)
        right, bottom = min(640, u+77), min(480, v+54)
    view = gray[y:bottom, x:right].astype(np.float32)
    edges = cv2.GaussianBlur(view, (3, 3), 0) - cv2.GaussianBlur(view, (11, 11), 3)
    scores = np.maximum.reduce([cv2.matchTemplate(edges, t, cv2.TM_CCOEFF_NORMED) for t in _templates()])
    _, score, _, (i, j) = cv2.minMaxLoc(scores)
    scores[max(0, j-9):j+10, max(0, i-12):i+13] = -1
    margin = score - float(scores.max())
    rec.update(tip_score=round(score, 3), tip_margin=round(margin, 3))
    if score < .70 or margin < .055:
        return None
    return np.array([x+i+10, y+j+13])*scale


class RightTip:
    """Estimate the pinch center using a rigid offset from the observed gripper."""

    def __init__(self) -> None:
        self.pixel: np.ndarray | None = None
        self.seen = -np.inf
        self.offset: np.ndarray | None = None
        self.samples: deque[np.ndarray] = deque(maxlen=5)

    def observe(
        self, tray: Tray, rgb: np.ndarray, depth: np.ndarray, gap: float, stamp: float,
        rotation: np.ndarray, radius: float, reference: np.ndarray | None,
        pinn: Stable13 | None, rec: dict,
    ) -> np.ndarray | None:
        rec.update(body_method="right_left_tip", body_fit_status="tip_not_found")
        pixel = left_tip(rgb, self.pixel if stamp-self.seen <= .2 else None, rec)
        if pixel is None:
            return None
        if stamp-self.seen > .2:
            self.samples.clear()
        self.pixel, self.seen = pixel, stamp
        u, v = np.rint(pixel).astype(int)
        rec.update(tip_u=u, tip_v=v, body_fit_status="tip_depth")
        # Sample just inside the silver bend. Do not use the tray seen through the hook.
        z = depth[v-2:v+6, u-2:u+8].ravel()
        z = z[np.isfinite(z) & (z > .15) & (z < 1.5)]
        if len(z) < 12:
            return None
        ray = tray.intr.backproject(*pixel, 1.)
        heights = z*(ray @ tray.up) + tray.distance - gap
        z = z[(heights > .045) & (heights < .19)]
        if len(z) < 12:
            return None
        near = z[abs(z-np.median(z)) < .008]
        if len(near) < max(12, .65*len(z)):
            return None
        raw = float(np.median(near))
        corrected = raw
        mode = "rgbd"
        if pinn is not None and raw <= .42:
            value = float(pinn.compensate(np.array([raw]))[0])
            if np.isfinite(value) and abs(value-raw) <= .008:
                corrected, mode = value, "pinn"
        point = ray*corrected
        rec.update(tip_raw_mm=round(raw*1000, 2), tip_corrected_mm=round(corrected*1000, 2),
                   body_depth_mode=mode, tip_height_mm=round((point@tray.up+tray.distance-gap)*1000, 2))
        tip_error = tray.basis @ (tray.targets["right"]-point)
        if self.offset is None:
            if reference is not None:
                # An independently registered camera measures the tool offset directly.
                delta = tip_error-reference
                if not .02 <= np.linalg.norm(delta) <= .135 or delta[1] >= 0:
                    rec["body_fit_status"] = "tip_geometry"
                    return None
            else:
                # Nominal 63 mm grasp, fixed front camera. From paired 014947/015549
                # frames at a virtual plane 120 mm above pickup. Lift the measured
                # ray to that plane only while estimating the rigid tool offset.
                virtual = tray.intersect(pixel, gap+.120)
                delta = np.array([.058, -.060]) + tray.basis @ (virtual-point)
                delta += rotation[:2, 1]*(radius-.0315)
            self.samples.append(rotation.T @ np.r_[delta, 0.])
            rec["body_fit_status"] = "tip_calibrating"
            if len(self.samples) < 5:
                return None
            offset = np.median(self.samples, axis=0)
            if max(np.linalg.norm(s-offset) for s in self.samples) > .006:
                return None
            self.offset = offset
        correction = (rotation @ self.offset)[:2]
        rec.update(tip_source="registered" if reference is not None else "estimated",
                   tip_dx_mm=round(correction[0]*1000, 2), tip_dy_mm=round(correction[1]*1000, 2),
                   body_fit_status="ok")
        return tip_error-correction
