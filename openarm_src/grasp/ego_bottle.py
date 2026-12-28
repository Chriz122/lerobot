"""EGO observations for the upright blue bottle with a white cap."""
from __future__ import annotations

import cv2
import numpy as np

from .detector import Detection
from .servo import Intrinsics


def bottle_masks(result: Detection) -> list[np.ndarray]:
    """Keep separate instances; never join two bottles into one cloud."""
    return [
        box.mask.astype(bool, copy=False) for box in result.boxes
        if box.label == 0 and box.score >= .20 and box.mask is not None
        and box.mask.shape == result.rgb.shape[:2] and np.count_nonzero(box.mask) >= 100
    ]


def cap_region(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Locate the white cap above the blue shoulder within one YOLOE mask."""
    y, x = np.where(mask)
    if len(y) < 100:
        return None
    h, w = rgb.shape[:2]
    top, bottom = int(y.min()), int(y.max())
    width = int(np.ptp(x)) + 1
    if bottom - top < 40 or width < 12:
        return None
    x0, x1 = max(0, int(x.min())-5), min(w, int(x.max())+6)
    y0, y1 = max(0, top-8), min(h, top + min(65, (bottom-top)//2))
    hsv = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
    white = cv2.inRange(hsv, (0, 0, 140), (179, 75, 255))
    support = cv2.dilate(mask[y0:y1, x0:x1].astype(np.uint8), np.ones((9, 9), np.uint8))
    white = cv2.morphologyEx(white & support, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        a, b, dx, dy = cv2.boundingRect(contour)
        if (not max(8, .19*width) <= dx <= .9*width or not .7 <= dx/dy <= 2.6
                or b+y0 > top+max(10, .18*(bottom-top)) or cv2.contourArea(contour) < .42*dx*dy):
            continue
        cx = a + x0 + dx//2
        row = b + y0 + dy
        roi = np.s_[row:min(row+2*dy, h), max(0, cx-dx):min(w, cx+dx)]
        if row >= h:
            continue
        blue = cv2.inRange(cv2.cvtColor(rgb[roi], cv2.COLOR_RGB2HSV), (85, 65, 35), (127, 255, 255))
        if np.count_nonzero((blue > 0) & mask[roi]) < max(25, dx*dy*.08):
            continue
        # Sample the top face rather than the cap's near vertical wall.
        v, u = np.where(white[b:b+max(3, dy//2), a+dx//4:a+dx-dx//4])
        if len(u) >= 15:
            return v+b+y0, u+a+dx//4+x0
    return None


def cap_point(rgb: np.ndarray, mask: np.ndarray, depth: np.ndarray, intr: Intrinsics) -> np.ndarray | None:
    region = cap_region(rgb, mask)
    if region is None:
        return None
    return backproject_cap(region, depth, intr)


def white_caps(rgb: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Find compact white lids above a blue shoulder without a detector mask."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = cv2.inRange(hsv, (0, 0, 140), (179, 75, 255))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    blue = cv2.inRange(hsv, (85, 65, 35), (127, 255, 255))
    regions = []
    for contour in cv2.findContours(white, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (10 <= w <= 85 and 8 <= h <= 70 and .7 <= w/h <= 2.6):
            continue
        if cv2.contourArea(contour) < .42*w*h:
            continue
        shoulder = blue[y+h:y+3*h, max(0, x-w//2):x+w+w//2]
        if np.count_nonzero(shoulder) < max(25, .12*w*h):
            continue
        v, u = np.where(white[y:y+h//2, x+w//4:x+w-w//4])
        if len(u) >= max(40, .78*(h//2)*(w-2*(w//4))):
            regions.append((v+y, u+x+w//4))
    return regions


def backproject_cap(
    region: tuple[np.ndarray, np.ndarray], depth: np.ndarray, intr: Intrinsics
) -> np.ndarray | None:
    """Reject depth holes and mixed foreground/background samples on a lid."""
    v, u = region
    z = depth[v, u]
    valid = np.isfinite(z) & (z > .15) & (z < 1.5)
    if valid.sum() < max(12, .4*len(z)):
        return None
    median = np.median(z[valid])
    good = valid & (abs(z-median) <= .009)
    if good.sum() < max(12, .65*valid.sum()):
        return None
    return intr.backproject(float(np.median(u[good])), float(np.median(v[good])), float(np.median(z[good])))
