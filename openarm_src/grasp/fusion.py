"""Near-field bottle geometry for a wrist camera with two dark finger pads."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

LOCK_GAP_M = 0.092
INNOVATION_M = 0.008
MIN_SAMPLES = 12


@dataclass(frozen=True)
class FingerView:
    """Pad and bottle boundaries on the same scanline, in image pixels."""

    row: int
    left: float
    right: float
    bottle_left: float
    bottle_right: float
    sine: float  # sine of half the horizontal angle subtended by the bottle

    @property
    def margins(self) -> tuple[float, float]:
        """Positive values indicate space on either side of the mask."""
        return self.bottle_left - self.left, self.right - self.bottle_right


def pad_midpoint(rgb: np.ndarray) -> tuple[float, float] | None:
    """Match mirrored dark fingertip silhouettes in normalized wrist coordinates."""
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (424, 240), interpolation=cv2.INTER_AREA)
    dark = cv2.inRange(small, (0, 0, 0), (70, 70, 70))
    template = np.zeros((92, 46), np.uint8)
    cv2.fillPoly(template, [np.array([(0, 34), (17, 9), (23, 9), (30, 46),
                                      (17, 83), (0, 83)])], 255)
    tips = []
    for view in (dark, dark[:, ::-1]):
        scores = cv2.matchTemplate(view[33:217, 65:209], template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        # The tip is 30 pixels from the template's left and halfway down.
        tips.append((x + 65 + 30, y + 33 + 46, score))
    (left, ly, ls), (mirrored, ry, rs) = tips
    right = 423 - mirrored
    # Ignore closed fingers, mismatched heights and ambiguous background matches.
    if min(ls, rs) < 0.42 or max(ls, rs) < 0.60 or abs(ly - ry) > 8 or right - left < 125:
        return None
    return (left + right) * w / (2 * 424), (ly + ry) * h / (2 * 240)


def finger_edges(rgb: np.ndarray) -> tuple[float, float, int] | None:
    """Locate both inner pad edges independently of the bottle and controller."""
    h, w = rgb.shape[:2]
    top, bottom = round(0.55 * h), round(0.67 * h)
    if bottom - top < 5:
        return None
    # Do not cut out the mask before finding the pads. A mask boundary must not
    # create a spurious finger edge, especially when one pad occludes the bottle.
    dark = cv2.inRange(rgb[top:], (0, 0, 0), (55, 55, 55))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    n = bottom - top
    pads = []
    for right in (False, True):
        # Work from each outer side toward the center.
        regions = labels[:, ::-1] if right else labels
        ids, counts = np.unique(regions[:, : w // 8], return_counts=True)
        keep = (ids != 0) & (counts >= 0.01 * h * w) & (stats[ids, cv2.CC_STAT_HEIGHT] >= h * 0.20)
        if not keep.any():
            return None
        label = ids[keep][counts[keep].argmax()]
        band = regions[:n] == label
        inner = w - 1 - band[:, ::-1].argmax(axis=1)
        valid = (band.sum(axis=1) > w * 0.04) & (inner > w * 0.17) & (inner < w * 0.49)
        if valid.sum() < 0.7 * n:
            return None
        edge = float(np.median(inner[valid]))
        if np.median(abs(inner[valid] - edge)) > 0.015 * w:
            return None
        pads.append(w - 1 - edge if right else edge)
    return pads[0], pads[1], (top + bottom) // 2


def finger_view(
    rgb: np.ndarray | None,
    mask: np.ndarray | None,
    camera_rotation: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> FingerView | None:
    """Require two distinct dark components extending from the outer wrist image into the pad band."""
    if rgb is None or mask is None or rgb.shape != (*mask.shape, 3):
        return None
    edges = finger_edges(rgb)
    if edges is None:
        return None
    pads = edges[:2]
    h, w = mask.shape
    top, bottom = round(0.55 * h), round(0.67 * h)
    n = bottom - top
    band = mask[top:bottom]
    lo = band.argmax(axis=1)
    hi = w - 1 - band[:, ::-1].argmax(axis=1)
    width = hi - lo + 1
    valid = (lo > 1) & (hi < w - 2) & (width > w * 0.08) & (band.sum(axis=1) >= 0.85 * width)
    if valid.sum() < 0.7 * n or np.std(width[valid]) > 0.025 * w:
        return None
    left, right = float(np.median(lo[valid])), float(np.median(hi[valid]))
    row = (top + bottom) // 2
    # Project into the horizontal plane before measuring the angle (tilted D405).
    rays = camera_rotation[:2] @ np.array(
        [[(left - cx) / fx, (right - cx) / fx], [(row - cy) / fy] * 2, [1.0, 1.0]]
    )
    angles = np.arctan2(rays[1], rays[0])
    sine = float(abs(np.sin((angles[1] - angles[0]) / 2)))
    if not 0.02 < sine < 0.8 or not pads[0] < (left + right) / 2 < pads[1]:
        return None
    return FingerView(row, *pads, left, right, sine)


@dataclass(frozen=True)
class Estimate:
    """Near-field geometry in metres and the evidence used to obtain it."""

    gap: float
    radius: float
    rejected: bool
    visual: bool
    blocked: bool
    lateral_m: float | None
    world_gap: float
    range_limited: bool


class BottleFusion:
    """Per-grasp history in base XY. Only commit samples accepted by the servo."""

    def __init__(self) -> None:
        """Start a fresh estimate per arm and grasp."""
        self.history: deque[np.ndarray] = deque(maxlen=25)
        self.surfaces: deque[np.ndarray] = deque(maxlen=7)
        self.center: np.ndarray | None = None
        self.radius = 0.0
        self.visual_radius: float | None = None

    def observe(
        self,
        camera: np.ndarray,
        direction: np.ndarray,
        gap: float,
        radius: float,
        view: FingerView | None,
        estimate: Estimate | None,
    ) -> None:
        """Retain only trusted surfaces and pre-approach dimensions."""
        if estimate is not None:
            if not estimate.rejected:
                self.surfaces.append(camera + direction * gap)
            return
        if self.center is not None or gap <= LOCK_GAP_M or not 0 < radius < gap:
            return
        visual_radius = gap * view.sine / (1 - view.sine) if view else np.nan
        surface = camera + direction * gap
        self.history.append(np.r_[surface + direction * radius, radius, visual_radius, surface])

    def estimate(
        self,
        camera: np.ndarray,
        direction: np.ndarray,
        gap: float,
        view: FingerView | None,
        *,
        align_early: bool = False,
    ) -> Estimate | None:
        """Lock a stable reference, then blend motion-compensated range and apparent size."""
        if self.center is None:
            if len(self.history) < MIN_SAMPLES or gap > LOCK_GAP_M:
                return None
            samples = np.asarray(self.history)
            center = np.median(samples[:, :2], axis=0)
            radius = float(np.median(samples[:, 2]))
            stable = (np.linalg.norm(samples[:, :2] - center, axis=1) < INNOVATION_M) & (
                abs(samples[:, 2] - radius) < 0.0025
            )
            if stable.sum() < MIN_SAMPLES:
                return None
            # Exclude spikes at the end of the acquisition window from the
            # initial range predictor, even if the full-window median is stable.
            self.surfaces.extend(samples[stable, 4:6])
            self.center = np.median(samples[stable, :2], axis=0)
            self.radius = float(np.median(samples[stable, 2]))
            visual = samples[stable & np.isfinite(samples[:, 3]), 3]
            if len(visual) >= 6:
                median = float(np.median(visual))
                if 0.65 * radius < median < 1.35 * radius and np.median(abs(visual - median)) < 0.003:
                    self.visual_radius = median

        world = float((self.center - camera) @ direction)
        prediction = float((np.median(self.surfaces, axis=0) - camera) @ direction)
        rejected = abs(gap - prediction) > INNOVATION_M
        surface = prediction if rejected else gap
        distance = 0.5 * (world + surface + self.radius)
        visual = blocked = False
        lateral = None
        if view is not None:
            left, right = view.margins
            if align_early or distance < 0.095:
                blocked = min(left, right) < 2
                # The pad midpoint is a lateral cue only. The projected margin
                # difference cannot measure depth or replace the range checks.
                half_width = (view.bottle_right - view.bottle_left) / 2
                lateral = float(np.clip((left - right) * self.radius / (2 * half_width), -0.008, 0.008))
            if self.visual_radius is not None:
                observed = self.visual_radius / view.sine
                if abs(observed - distance) <= INNOVATION_M:
                    distance = 0.5 * (distance + observed)
                    visual = True
        # A slow positive range drift can follow the rolling surface median
        # (205756). Do not let it extend a one-shot stroke beyond the independent
        # pre-approach reference. Keep the live rejection and obstacle gates.
        world_gap = world - self.radius
        limited = align_early and surface - world_gap > INNOVATION_M and distance > world
        if limited:
            distance = world
            visual = False
        return Estimate(distance - self.radius, self.radius, rejected, visual, blocked, lateral,
                        world_gap, limited)
