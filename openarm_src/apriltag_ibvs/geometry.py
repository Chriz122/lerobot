"""AprilTag geometry and the common six-axis image-based controller."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from types import ModuleType

import cv2
import numpy as np

from openarm_src.grasp.kinematics import dls_solve, matrix_to_rpy, skew

GOAL_Z = 0.120
PIXEL_TOL = 2.0
POSITION_TOL = np.array([0.001, 0.001, 0.002])
ANGLE_TOL = 2.0
FRAME_MARGIN = 4
MIN_PLANE_DISTANCE = 0.055
MAX_REPROJECTION_PX = 2.0


@dataclass(frozen=True)
class Board:
    """Measured planar arrangement of canonical tag IDs and corners."""

    rows: int
    cols: int
    ids: tuple[int, ...]
    size_m: float
    gap_m: float

    def __post_init__(self) -> None:
        """Validate the physical board and its dictionary IDs."""
        if (
            min(self.rows, self.cols) < 1
            or len(self.ids) != self.rows * self.cols
            or len(set(self.ids)) != len(self.ids)
            or any(not 0 <= tag < 587 for tag in self.ids)
            or not np.isfinite([self.size_m, self.gap_m]).all()
            or self.size_m <= 0
            or self.gap_m < 0
        ):
            raise ValueError("Invalid tag36h11 board dimensions, IDs, size or gap.")

    def points(self) -> np.ndarray:
        # Canonical OpenCV corner order, with the board X right, Y down and origin at its center.
        """Return corner XYZ in board coordinates, in row-major tag order."""
        square = self.size_m / 2 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        row, col = np.indices((self.rows, self.cols)).reshape(2, -1)
        centers = np.stack((col - (self.cols - 1) / 2, row - (self.rows - 1) / 2), axis=-1)
        points = centers[:, None, :] * (self.size_m + self.gap_m) + square
        return np.pad(points.reshape(-1, 2), ((0, 0), (0, 1)))


@dataclass(frozen=True)
class View:
    """Observed normalized corners and the board pose in the camera frame."""

    points: np.ndarray
    depth: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    reprojection_px: float
    centroid_px: np.ndarray | None = None

    @property
    def plane_distance(self) -> float:
        """Return the perpendicular distance from the camera origin to the board."""
        return float(self.rotation[:, 2] @ self.translation)


def interaction(points: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """L(s, Z) for normalized image points and camera body twist [m/s, rad/s]."""
    x, y = np.moveaxis(points, -1, 0)
    inv_z = 1 / depth
    zero = np.zeros_like(x)
    return np.stack(
        (
            np.stack((-inv_z, zero, x * inv_z, x * y, -(1 + x * x), y), axis=-1),
            np.stack((zero, -inv_z, y * inv_z, 1 + y * y, -x * y, -x), axis=-1),
        ),
        axis=-2,
    ).reshape(-1, 6)


def camera_to_tcp(rotation: np.ndarray, position: np.ndarray, twist: np.ndarray) -> np.ndarray:
    """Transform camera-origin twist to TCP-origin twist in TCP coordinates."""
    angular = rotation @ twist[3:]
    return np.r_[rotation @ twist[:3] + skew(position) @ angular, angular]


def camera_velocity(
    pin: ModuleType, first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray], dt: float
) -> np.ndarray:
    """Estimate average camera-body velocity from two measured camera poses."""
    r0, p0 = first
    r1, p1 = second
    return np.array(pin.log6(pin.SE3(r0.T @ r1, r0.T @ (p1 - p0))).vector) / dt


def control_twist(jacobian: np.ndarray, error: np.ndarray, gain: float) -> np.ndarray:
    """Solve damped feature feedback and cap speeds with one scale for all six axes."""
    count_scale = np.sqrt(len(error))
    twist = -gain * dls_solve(jacobian / count_scale, error.ravel() / count_scale, damping=0.01)
    scale = max(1.0, float(np.linalg.norm(twist[:3])) / 0.02, float(np.linalg.norm(twist[3:])) / 0.20)
    return twist / scale


def control_translation(
    jacobian: np.ndarray, error: np.ndarray, gain: float, limit_m_s: float | None
) -> np.ndarray:
    """Solve image feedback using the translation columns and optionally cap speed."""
    count_scale = np.sqrt(len(error))
    velocity = -gain * dls_solve(jacobian[:, :3] / count_scale, error.ravel() / count_scale, damping=0.01)
    if limit_m_s is None:
        return velocity
    return velocity * (limit_m_s / max(limit_m_s, float(np.linalg.norm(velocity))))


class PointTracker:
    """Camera and pose geometry shared by rigid feature sources."""

    target_name = "AprilTag"
    target_count: int
    servo_ids: tuple[int, ...]
    object_points: np.ndarray
    goal: np.ndarray

    def __init__(
        self,
        k: np.ndarray,
        distortion: np.ndarray,
        width: int,
        height: int,
        *,
        inverse_deproject: Callable[[np.ndarray], Sequence[float]] | None = None,
    ) -> None:
        """Set up normalized camera coordinates and the centered goal."""
        self.k = k
        self.focal = k.diagonal()[:2]
        self.principal = k[:2, 2]
        self.distortion = distortion
        self.inverse_deproject = inverse_deproject
        self.center = (np.array([width, height]) - 1) / 2
        self.goal_translation = np.r_[self.normalized(self.center[None])[0] * GOAL_Z, GOAL_Z]

    def detect(self, image: np.ndarray) -> tuple[list[np.ndarray], list[int], View | None]:
        """Return the visible targets and pose for the appropriate image format."""
        raise NotImplementedError

    def normalized(self, pixels: np.ndarray) -> np.ndarray:
        """Map distorted camera pixels to undistorted normalized rays."""
        if self.inverse_deproject is not None:
            return np.array([self.inverse_deproject(point)[:2] for point in pixels])
        return cv2.undistortPoints(
            np.ascontiguousarray(pixels).reshape(-1, 1, 2), self.k, self.distortion
        ).reshape(-1, 2)

    def raw_pixels(self, points: np.ndarray) -> np.ndarray:
        """Project normalized rays into the camera image."""
        if self.inverse_deproject is not None:
            # Invert SDK deprojection by iterating in pixel coordinates.
            pixels = points * self.focal + self.principal
            for _ in range(10):
                pixels += (points - self.normalized(pixels)) * self.focal
            return pixels
        xyz = np.column_stack((points, np.ones(len(points))))
        pixels, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), self.k, self.distortion)
        return pixels.reshape(-1, 2)

    def pose(self, points: np.ndarray) -> View | None:
        """Recover camera-frame pose and per-point depth from the rigid geometry."""
        ok, rvec, tvec = cv2.solvePnP(
            self.object_points, np.ascontiguousarray(points), np.eye(3), None, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return None
        rotation = cv2.Rodrigues(rvec)[0]
        translation = tvec.ravel()
        xyz = self.object_points @ rotation.T + translation
        if rotation[2, 2] <= 0 or (xyz[:, 2] <= 0).any() or not np.isfinite(xyz).all():
            return None
        reproj = self.pixel_rmse(points, xyz[:, :2] / xyz[:, 2, None])
        if reproj > MAX_REPROJECTION_PX:
            return None
        return View(points, xyz[:, 2], rotation, translation, reproj)

    def pixel_rmse(self, points: np.ndarray, target: np.ndarray) -> float:
        """Compute Euclidean corner RMSE in rectified pixels."""
        return float(np.sqrt(np.mean(np.sum(((points - target) * self.focal) ** 2, axis=-1))))

    def fixed_orientation_goal(self, rotation: np.ndarray) -> np.ndarray:
        """Project the centered metric goal at the retained board orientation."""
        xyz = self.object_points @ rotation.T + self.goal_translation
        if np.any(xyz[:, 2] <= 0):
            raise ValueError("The fixed-orientation goal is behind the camera.")
        goal = xyz[:, :2] / xyz[:, 2, None]
        pixels = self.raw_pixels(goal)
        if np.any(pixels < FRAME_MARGIN) or np.any(pixels > 2 * self.center - FRAME_MARGIN):
            raise ValueError("The goal corners do not fit the image at the starting orientation.")
        return goal

    def errors(self, view: View) -> tuple[float, np.ndarray, np.ndarray]:
        """Return pixel RMSE, camera-frame translation error and board RPY."""
        return (
            self.pixel_rmse(view.points, self.goal),
            view.translation - self.goal_translation,
            matrix_to_rpy(view.rotation),
        )

    def converged(self, view: View) -> bool:
        """Check pixel and all six pose tolerances for one frame."""
        px, xyz, angles = self.errors(view)
        return px <= PIXEL_TOL and np.all(np.abs(xyz) <= POSITION_TOL) and np.all(np.abs(angles) <= ANGLE_TOL)


class TagTracker(PointTracker):
    """Track a fixed AprilTag board and evaluate the common target pose."""

    def __init__(
        self,
        board: Board,
        k: np.ndarray,
        distortion: np.ndarray,
        width: int,
        height: int,
        *,
        servo_ids: Sequence[int] | None = None,
        inverse_deproject: Callable[[np.ndarray], Sequence[float]] | None = None,
    ):
        """Select a fixed set of servo tags that fits the calibrated goal image."""
        super().__init__(k, distortion, width, height, inverse_deproject=inverse_deproject)
        self.board = board
        self.target_count = len(board.ids)
        object_points = board.points().reshape(-1, 4, 3)
        goal = (object_points + self.goal_translation)[..., :2] / GOAL_Z
        raw_goal = self.raw_pixels(goal.reshape(-1, 2)).reshape(-1, 4, 2)
        in_frame = (raw_goal >= FRAME_MARGIN) & (raw_goal <= np.array([width, height]) - 1 - FRAME_MARGIN)
        fitting_ids = tuple(
            tag for tag, fits in zip(board.ids, in_frame.all(axis=(1, 2)), strict=True) if fits
        )
        if servo_ids is None:
            if not fitting_ids:
                raise ValueError(
                    f"No board tag fits the goal image at {GOAL_Z * 100:g} cm. "
                    "Use smaller tags or a wider field of view."
                )
            if fitting_ids == board.ids:
                servo_ids = fitting_ids
            else:
                centers = object_points.mean(axis=1)
                nearest = min(
                    fitting_ids, key=lambda tag: float(np.linalg.norm(centers[board.ids.index(tag)]))
                )
                servo_ids = (nearest,)
        elif not servo_ids or len(set(servo_ids)) != len(servo_ids) or not set(servo_ids).issubset(board.ids):
            raise ValueError("Servo IDs must be unique AprilTags from the specified board.")
        elif not set(servo_ids).issubset(fitting_ids):
            raise ValueError(
                f"Requested servo tags do not fit at {GOAL_Z * 100:g} cm. Tags that fit: {list(fitting_ids)}."
            )
        indices = [idx for idx, tag in enumerate(board.ids) if tag in servo_ids]
        self.servo_ids = tuple(board.ids[idx] for idx in indices)
        self.object_points = object_points[indices].reshape(-1, 3)
        self.goal = goal[indices].reshape(-1, 2)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)

    def detect(self, gray: np.ndarray) -> tuple[list[np.ndarray], list[int], View | None]:
        """Return visible board tags and solve the pose when all servo tags are usable."""
        corners, ids, _ = self.detector.detectMarkers(gray)
        relevant = [
            (int(i), corner.reshape(4, 2))
            for i, corner in zip(ids.ravel() if ids is not None else [], corners, strict=True)
            if i in self.board.ids
        ]
        visible = dict(relevant)
        selected = [tag for tag, _ in relevant if tag in self.servo_ids]
        if len(selected) != len(self.servo_ids) or len(set(selected)) != len(self.servo_ids):
            return list(visible.values()), list(visible), None
        ordered = np.concatenate([visible[i] for i in self.servo_ids]).astype(float)
        height, width = gray.shape
        if (ordered < FRAME_MARGIN).any() or (ordered > np.array([width, height]) - 1 - FRAME_MARGIN).any():
            return list(visible.values()), list(visible), None
        return list(visible.values()), list(visible), self.pose(self.normalized(ordered))
