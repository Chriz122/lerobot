"""SAM 3.1 mask validation and rigid planar bottle-label features."""

from base64 import b64decode, b64encode
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from openarm_src.grasp.detector import Box, Sam31Detector, mask_centroid

from .geometry import PointTracker, View
from .records import write_json

MIN_MATCHES = 8
MASK_MAX_AGE_S = 0.8
MASK_PERIOD_S = 0.25


def project(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a homography to two-dimensional points."""
    return cv2.perspectiveTransform(points.astype(np.float64)[None], matrix)[0]


def label_quad(corners: np.ndarray, width: int, height: int) -> bool:
    """Check that four points form an ordered, visible quadrilateral."""
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        return False
    contour = corners.astype(np.float32)
    return bool(
        cv2.isContourConvex(contour)
        and cv2.contourArea(contour, oriented=True) >= 16
        and np.all(corners >= 4)
        and np.all(corners <= np.array([width, height]) - 5)
    )


def mask_for_label(boxes: list[Box], corners: np.ndarray) -> np.ndarray | None:
    """Select the unique bottle mask that contains all four label corners."""
    x, y = corners.round().astype(int).T
    masks = [
        box.mask
        for box in boxes
        if box.mask is not None
        and (x >= 0).all()
        and (y >= 0).all()
        and (x < box.mask.shape[1]).all()
        and (y < box.mask.shape[0]).all()
        and box.mask[y, x].all()
    ]
    return masks[0] if len(masks) == 1 else None


class BottleTracker(PointTracker):
    """Track a textured planar bottle label behind a SAM 3.1 instance gate."""

    target_name = "Bottle"
    target_count = 1
    servo_ids = (0,)

    def __init__(
        self,
        reference: dict[str, Any],
        image: np.ndarray,
        detector: Sam31Detector,
        k: np.ndarray,
        distortion: np.ndarray,
        width: int,
        height: int,
        *,
        inverse_deproject: Callable[[np.ndarray], Sequence[float]] | None = None,
    ) -> None:
        """Prepare the four rigid label points, centered goal and texture descriptors."""
        super().__init__(k, distortion, width, height, inverse_deproject=inverse_deproject)
        self.detector = detector
        self.width, self.height = width, height
        if image.shape != (height, width, 3):
            raise ValueError("Bottle reference image must use the current wrist camera resolution.")
        corners = np.asarray(reference["corners_px"], dtype=float)
        centroid = np.asarray(reference["mask_centroid_px"], dtype=float)
        dims = np.asarray(reference["label_size_mm"], dtype=float) / 1000
        if (
            not label_quad(corners, width, height)
            or centroid.shape != (2,)
            or not np.isfinite(centroid).all()
            or (centroid < 0).any()
            or (centroid >= [width, height]).any()
            or dims.shape != (2,)
            or not np.isfinite(dims).all()
            or (dims <= 0).any()
        ):
            raise ValueError("Invalid bottle reference corners, mask centroid or label dimensions.")

        # Rectify before estimating a homography, so lens distortion is not treated as planar motion.
        self.reference_corners = self.rectified(corners)
        metric = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float) * dims
        image_to_label = cv2.getPerspectiveTransform(
            self.reference_corners.astype(np.float32), metric.astype(np.float32)
        )
        origin = project(self.rectified(centroid[None]), image_to_label)[0]
        self.object_points = np.column_stack((metric - origin, np.zeros(4)))
        if not np.isfinite(self.object_points).all():
            raise ValueError("The bottle mask centroid cannot define a finite origin on the label plane.")
        self.goal = self.fixed_orientation_goal(np.eye(3))

        label_mask = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(label_mask, corners.round().astype(np.int32), 255)
        self.sift = cv2.SIFT_create(nfeatures=600, contrastThreshold=0.02)
        keypoints, self.descriptors = self.sift.detectAndCompute(
            cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), label_mask
        )
        if len(keypoints) < MIN_MATCHES or self.descriptors is None:
            raise ValueError("Bottle label needs more visible texture inside the marked rectangle.")
        self.reference_keypoints = self.rectified(np.array([point.pt for point in keypoints]))
        self.matcher = cv2.BFMatcher()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.pending: tuple[Future[dict[str, list[Box]]], np.ndarray, np.ndarray, float] | None = None
        self.confirmed: tuple[np.ndarray, float] | None = None
        self.last_mask_request = -float("inf")

    def close(self) -> None:
        """Stop the segmentation worker when the experiment exits."""
        self.worker.shutdown(cancel_futures=True)

    def rectified(self, pixels: np.ndarray) -> np.ndarray:
        """Express undistorted observations in pixel units for matching."""
        return self.normalized(pixels) * self.focal + self.principal

    def label_homography(self, rgb: np.ndarray) -> np.ndarray | None:
        """Fit a robust homography from distinct label texture correspondences."""
        keypoints, descriptors = self.sift.detectAndCompute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None)
        if descriptors is None or len(descriptors) < MIN_MATCHES:
            return None
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        best = {}
        for match, second in pairs:
            if match.distance < 0.75 * second.distance and (
                match.trainIdx not in best or match.distance < best[match.trainIdx].distance
            ):
                best[match.trainIdx] = match
        if len(best) < MIN_MATCHES:
            return None
        first = self.reference_keypoints[[m.queryIdx for m in best.values()]]
        second = self.rectified(np.array([keypoints[k].pt for k in best]))
        h, inliers = cv2.findHomography(first, second, cv2.RANSAC, 2.0)
        if h is None or inliers.sum() < max(MIN_MATCHES, len(best) * 0.5) or not np.isfinite(h).all():
            return None
        support = cv2.convexHull(first[inliers.ravel() == 1].astype(np.float32))
        if cv2.contourArea(support) < 0.15 * cv2.contourArea(self.reference_corners.astype(np.float32)):
            return None
        return h

    def detect(self, rgb: np.ndarray) -> tuple[list[np.ndarray], list[int], View | None]:
        """Gate fast label pose estimates using matched, time-limited SAM masks."""
        now = perf_counter()
        if self.pending is not None and self.pending[0].done():
            future, corners, inverse, captured_at = self.pending
            self.pending = None
            mask = mask_for_label(future.result()["wrist"], corners)
            self.confirmed = (
                (project(self.rectified(mask_centroid(mask)[None]), inverse), captured_at)
                if mask is not None
                else None
            )
        h = self.label_homography(rgb)
        if h is None:
            self.confirmed = None
            return [], [], None
        corners = self.raw_pixels((project(self.reference_corners, h) - self.principal) / self.focal)
        if not label_quad(corners, self.width, self.height):
            return [], [], None
        if self.pending is None and now - self.last_mask_request >= MASK_PERIOD_S:
            inverse = cv2.invert(h)[1]
            self.pending = (self.worker.submit(self.detector.detect, {"wrist": rgb}), corners, inverse, now)
            self.last_mask_request = now
        if self.confirmed is None or now - self.confirmed[1] > MASK_MAX_AGE_S:
            return [], [], None
        view = self.pose(self.normalized(corners))
        if view is not None:
            centroid = project(self.confirmed[0], h)
            if np.isfinite(centroid).all():
                centroid_px = self.raw_pixels((centroid - self.principal) / self.focal)[0]
                if np.isfinite(centroid_px).all():
                    view = replace(view, centroid_px=centroid_px)
        return [corners], [0], view


def choose_corners(image: np.ndarray) -> np.ndarray:
    """Let the operator mark a measured rectangle in image-clockwise order."""
    title = "Bottle label: top-left, top-right, bottom-right, bottom-left"
    clicks = []

    def mouse(event: int, x: int, y: int, flags: int, data: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))

    cv2.namedWindow(title)
    try:
        cv2.setMouseCallback(title, mouse)
        while True:
            canvas = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            for i, point in enumerate(clicks, 1):
                cv2.circle(canvas, point, 4, (0, 255, 0), -1)
                cv2.putText(canvas, str(i), point, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0))
            cv2.imshow(title, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Bottle reference selection cancelled.")
            if key == ord("r"):
                clicks.clear()
            if key in (10, 13) and len(clicks) == 4:
                return np.array(clicks, dtype=float)
    finally:
        cv2.destroyWindow(title)


def reference_image(reference: dict[str, Any]) -> np.ndarray:
    """Decode the embedded reference without a second filesystem dependency."""
    image = cv2.imdecode(np.frombuffer(b64decode(reference["image_png"]), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid bottle reference PNG.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_reference(
    path: Path,
    rgb: np.ndarray,
    corners: np.ndarray,
    label_size_mm: tuple[float, float],
    detector: Sam31Detector,
    query: str,
    camera_info: dict[str, Any],
    k: np.ndarray,
    distortion: np.ndarray,
    inverse_deproject: Callable[[np.ndarray], Sequence[float]] | None,
) -> np.ndarray:
    """Save the marked frame after verifying its SAM mask and matching geometry."""
    height, width = rgb.shape[:2]
    if not label_quad(corners, width, height):
        raise ValueError("Mark four label corners in order: top-left, top-right, bottom-right, bottom-left.")
    mask = mask_for_label(detector.detect({"wrist": rgb})["wrist"], corners)
    if mask is None:
        raise ValueError("The four label corners must lie inside exactly one SAM 3.1 bottle mask.")
    centroid = mask_centroid(mask)
    ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Could not encode the bottle reference frame.")
    data = {
        "version": 1,
        "query": query,
        "camera": camera_info,
        "corners_px": corners.tolist(),
        "label_size_mm": label_size_mm,
        "mask_centroid_px": centroid.tolist(),
        "image_png": b64encode(png.tobytes()).decode("ascii"),
    }
    tracker = BottleTracker(
        data, rgb, detector, k, distortion, width, height, inverse_deproject=inverse_deproject
    )
    tracker.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, data)
    return centroid
