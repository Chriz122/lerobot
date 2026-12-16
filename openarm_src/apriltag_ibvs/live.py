"""OpenArm/D405 experiment GUI and hardware loop."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import time
import tkinter as tk
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import cv2
import numpy as np
from PIL import Image, ImageTk

from lerobot.cameras.realsense.camera_realsense import RealSenseCamera
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.motors.damiao.damiao import DamiaoMotorsBus
from lerobot.robots.openarm_follower import OpenArmFollower, OpenArmFollowerConfig
from lerobot.teleoperators.openarm_leader import OpenArmLeader, OpenArmLeaderConfig
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.import_utils import _pyrealsense2_available
from openarm_src.grasp.detector import DEFAULT_SAM31_MODEL, Sam31Detector
from openarm_src.grasp.kinematics import ARM_JOINTS, ArmModel, rotation_angle_deg
from openarm_src.grasp.servo import ServoConfig
from openarm_src.utils.config import TAU_LIMIT
from openarm_src.utils.gravity_model import GravityModel
from openarm_src.utils.homing import min_jerk
from openarm_src.utils.leader_controller import LeaderGC

from .bottle import BottleTracker, choose_corners, reference_image, save_reference
from .geometry import (
    MIN_PLANE_DISTANCE,
    PIXEL_TOL,
    POSITION_TOL,
    Board,
    PointTracker,
    TagTracker,
    View,
    camera_to_tcp,
    camera_velocity,
    control_translation,
    control_twist,
    interaction,
)
from .records import (
    RECORDING_VERSION,
    SETTLE_FRAMES,
    START_JOINT_TOL,
    STATIONARY_DEG,
    Settling,
    Trial,
    read_json,
    servo_point_count,
    servo_tag_ids,
    start_errors,
    validate_setup,
    write_json,
)

if TYPE_CHECKING or _pyrealsense2_available:
    import pyrealsense2 as rs

if TYPE_CHECKING:
    from .pinn import ImagePINN

MOTORS = [*ARM_JOINTS, "gripper"]
MAX_FRAME_AGE = 0.15
TARGET_LOSS_TIMEOUT_S = 1.0
TARGET_REACQUIRE_FRAMES = 3
MAX_LEADER_AGE = 0.15
MAX_TRAVEL_M = 0.15
AUTO_STEP_LIMIT_DEG = 0.05
AUTO_SPEED_SCALE = 0.2
SERVO_TRACKING_LIMIT_DEG = 1.0
JOINT_TARGET_EPS_DEG = 1e-7
COMMAND_LAG_LIMIT_DEG = 0.9
TRACKING_WAIT_S = 2.0
XYZ_WRIST_TRIM_RATE_NM_PER_DEG_S = 0.6
XYZ_WRIST_TRIM_LIMIT_NM = 0.4
WRIST_TRIM_JOINTS = slice(5, 7)
XYZ_ORIENTATION_LIMIT_DEG = 2.0
XYZ_START_STABLE_FRAMES = 3
MAX_SPEED_M_S = 0.010
MANUAL_FPS = DatasetRecordConfig.fps
RETURN_SPEED_DEG_S = 12.0
RETURN_MAX_TRACKING_ERROR_DEG = 5.0
RETURN_SETTLE_TIMEOUT_S = 2.0
TagDetection = tuple[list[np.ndarray], list[int], View | None]


@dataclass
class StartReturn:
    """Track an interruptible joint move before the timed trial."""

    origin: np.ndarray
    target: np.ndarray
    steps: int
    opening_only: bool = False
    step: int = 0
    final_command_at: float | None = None
    settling: Settling = field(default_factory=Settling)


def motor_positions(bus: DamiaoMotorsBus) -> np.ndarray:
    """Read finite and fresh follower or leader angles in degrees."""
    states = bus.sync_read_all_states(MOTORS, require_fresh=True)
    values = np.array([states[name]["position"] for name in MOTORS], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Invalid arm feedback.")
    return values


def handeye(path: Path, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Read and validate the camera-to-TCP rigid transform."""
    data = read_json(path)
    rotation = np.asarray(data["r_tcp_cam"], dtype=float)
    position = np.asarray(data["cam_p_tcp"], dtype=float)
    if (
        data.get("side", side) != side
        or rotation.shape != (3, 3)
        or position.shape != (3,)
        or not np.isfinite(rotation).all()
        or not np.isfinite(position).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(rotation), 1)
    ):
        raise ValueError(
            "Hand-eye requires a valid camera-to-TCP rotation, translation in metres and matching side."
        )
    return rotation, position


def camera_calibration(
    camera: RealSenseCamera,
) -> tuple[dict[str, Any], Callable[[np.ndarray], list[float]] | None]:
    """Read the active D405 color intrinsics and optional SDK deprojection."""
    intr = camera.rs_profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]])
    distortion = np.asarray(intr.coeffs, dtype=float)
    deproject = None
    if intr.model == rs.distortion.none:
        distortion = np.zeros(5)
    elif intr.model == rs.distortion.inverse_brown_conrady and distortion.any():

        def deproject(point: np.ndarray) -> list[float]:
            return rs.rs2_deproject_pixel_to_point(intr, point.tolist(), 1.0)
    elif intr.model != rs.distortion.brown_conrady and distortion.any():
        raise ValueError(f"Unsupported D405 color distortion model: {intr.model}")
    return {
        "serial": camera.serial_number,
        "width": intr.width,
        "height": intr.height,
        "fps": camera.fps,
        "k": k.tolist(),
        "distortion": distortion.tolist(),
        "distortion_model": str(intr.model),
    }, deproject


def camera_tracker(
    camera: RealSenseCamera, board: Board, servo_ids: tuple[int, ...] | None = None
) -> tuple[TagTracker, dict[str, Any]]:
    """Build the AprilTag tracker from the active D405 color profile."""
    info, deproject = camera_calibration(camera)
    tracker = TagTracker(
        board, np.array(info["k"]), np.array(info["distortion"]), info["width"], info["height"],
        servo_ids=servo_ids, inverse_deproject=deproject,
    )
    return tracker, info


def sam31_detector(query: str, model: str | None) -> Sam31Detector:
    """Check the inference device before the bottle experiment opens a motor bus."""
    import torch

    if not torch.cuda.is_available():
        raise ValueError("SAM 3.1 bottle tracking needs CUDA in the active Python environment.")
    return Sam31Detector({"wrist": query}, model_name=model or DEFAULT_SAM31_MODEL)


class Experiment:
    """Run a single-arm teaching and evaluation session."""

    gravity: GravityModel | None = None
    joint_step_limit_deg: float | None = AUTO_STEP_LIMIT_DEG
    servo_speed_scale: float = AUTO_SPEED_SCALE
    xyz_command_lag_limit_deg: float | None = COMMAND_LAG_LIMIT_DEG
    calibrated_xyz: bool = False
    pixel_convergence: bool = False
    calibrated_xyz_speed_limit_m_s: float | None = MAX_SPEED_M_S
    xyz_goal_points: np.ndarray | None = None
    xyz_orientation: np.ndarray | None = None
    xyz_wrist_trim_nm: np.ndarray | None = None

    def __init__(
        self,
        args: argparse.Namespace,
        root: tk.Tk,
        follower: OpenArmFollower,
        leader_gc: LeaderGC | None,
        model: ArmModel,
        tracker: PointTracker,
        setup: dict[str, Any],
        rotation: np.ndarray,
        position: np.ndarray,
        start: dict[str, Any] | None,
        controllers: dict[str, tuple[ImagePINN | None, str | None]],
        record: TextIO | None = None,
        *,
        gravity: GravityModel | None = None,
        calibrated_xyz: bool = False,
    ):
        """Initialize experiment state and build the operator controls."""
        self.args = args
        self.servo_speed_scale = getattr(args, "servo_speed_scale", None) or AUTO_SPEED_SCALE
        self.joint_step_limit_deg = (
            None if getattr(args, "no_joint_step_limit", False) else AUTO_STEP_LIMIT_DEG
        )
        self.xyz_command_lag_limit_deg = (
            None if getattr(args, "no_joint_lag_wait", False) else COMMAND_LAG_LIMIT_DEG
        )
        self.root = root
        self.follower = follower
        self.leader_gc = leader_gc
        self.model = model
        self.gravity = gravity
        self.calibrated_xyz = calibrated_xyz
        self.pixel_convergence = getattr(args, "pixel_convergence", False)
        self.calibrated_xyz_speed_limit_m_s = (
            None if calibrated_xyz and getattr(args, "no_xyz_speed_limit", False) else MAX_SPEED_M_S
        )
        self.tracker = tracker
        self.setup = setup
        self.rotation = rotation
        self.position = position
        if start is not None:
            open_deg = float(np.clip(ServoConfig.gripper_open_deg, *follower.config.joint_limits["gripper"]))
            self.start = {**start, "joints_deg": [*start["joints_deg"][:7], open_deg]}
        else:
            self.start = None
        self.controllers = controllers
        self.period = 1 / args.hz
        self.record = record
        self.record_count = 0
        self.record_status = "Press C to engage the leader."
        self.previous_sample: tuple[float, View, np.ndarray, tuple[np.ndarray, np.ndarray]] | None = None
        self.manual_following = False
        self.manual_status = ""
        self.return_motion: StartReturn | None = None
        self.pending = ""
        self.result = (
            "Press Space to start or R to return to the saved pose."
            if start is not None
            else "Press C to engage the leader."
        )
        self.quit = False
        self.saved = False
        self.reference: np.ndarray | None = None
        self.last_joints: np.ndarray | None = None
        self.stationary = Settling()
        self.trial: Trial | None = None
        self.last_command: np.ndarray | None = None

        root.title(f"OpenArm · {tracker.target_name} IBVS")
        root.protocol("WM_DELETE_WINDOW", lambda: self._request("quit"))
        self.video = tk.Label(root)
        self.video.pack(padx=6, pady=6)
        self.detection = tk.Label(root, width=64, fg="white", bg="#a02121")
        self.detection.pack(fill="x")
        self.details = tk.StringVar(value="Waiting for D405")
        tk.Label(root, textvariable=self.details, justify="left").pack(padx=6, pady=6)
        buttons = tk.Frame(root)
        buttons.pack(pady=(0, 6))
        self.method = tk.StringVar(root, next(iter(controllers)))
        if start is not None:
            tk.OptionMenu(buttons, self.method, *controllers).pack(side="left")
        if start is None:
            self.motion_button = tk.Button(
                buttons, text="C  Follow leader", command=lambda: self._request("clutch")
            )
            for key in ("<c>", "<C>"):
                root.bind(key, lambda _: self._request("clutch"))
        else:
            self.motion_button = tk.Button(
                buttons, text="R  Return to start", command=lambda: self._request("return")
            )
            for key in ("<r>", "<R>"):
                root.bind(key, lambda _: self._request("return"))
        self.motion_button.pack(side="left")
        action = "Run trial" if start is not None else "Save start"
        if args.start is not None:
            self.start_button = tk.Button(
                buttons, text=f"Space  {action}", command=lambda: self._request("start")
            )
            self.start_button.pack(side="left")
        tk.Button(buttons, text="Esc  Hold", command=lambda: self._request("stop")).pack(side="left")
        root.bind("<space>", lambda _: self._request("start"))
        root.bind("<Escape>", lambda _: self._request("stop"))
        root.bind("<q>", lambda _: self._request("quit"))

    def _request(self, action: str) -> None:
        self.pending = action

    def _send(self, target: np.ndarray, measured: np.ndarray) -> np.ndarray:
        action = {f"{name}.pos": float(value) for name, value in zip(MOTORS, target, strict=True)}
        if self.gravity is None:
            sent = self.follower.send_action(action)
        else:
            limits = np.asarray(TAU_LIMIT[: len(ARM_JOINTS)])
            torque = self.gravity.torque(measured[:7])
            if not np.isfinite(torque).all():
                raise ValueError("The follower gravity model returned non-finite torque.")
            if self.trial is not None and self.trial.xyz_only:
                error = target[WRIST_TRIM_JOINTS] - measured[WRIST_TRIM_JOINTS]
                increment = np.where(np.abs(error) < SERVO_TRACKING_LIMIT_DEG, error, 0.0)
                increment *= XYZ_WRIST_TRIM_RATE_NM_PER_DEG_S / MANUAL_FPS
                if self.xyz_wrist_trim_nm is not None:
                    increment += self.xyz_wrist_trim_nm
                self.xyz_wrist_trim_nm = np.clip(increment, -XYZ_WRIST_TRIM_LIMIT_NM, XYZ_WRIST_TRIM_LIMIT_NM)
                self.trial.wrist_trim_nm = self.xyz_wrist_trim_nm.tolist()
            if self.xyz_wrist_trim_nm is not None:
                torque = torque.copy()
                torque[WRIST_TRIM_JOINTS] += self.xyz_wrist_trim_nm
            bounded = np.clip(torque, -limits, limits)
            feedforward = dict(zip(ARM_JOINTS, bounded.tolist(), strict=True))
            sent = self.follower.send_action(action, feedforward_nm=feedforward)
        self.last_command = np.array([sent[f"{name}.pos"] for name in MOTORS])
        return self.last_command

    def _hold(self, joints: np.ndarray) -> None:
        self.manual_following = False
        self.manual_status = ""
        self.return_motion = None
        self.previous_sample = None
        self._send(joints, joints)

    def _leader_positions(self) -> np.ndarray:
        if self.leader_gc is None:
            raise ConnectionError("Leader control is available in teach mode.")
        positions = self.leader_gc.fresh_positions(MAX_LEADER_AGE)
        values = np.array([positions[name] for name in MOTORS], dtype=float)
        if not np.isfinite(values).all():
            raise ConnectionError("Invalid leader encoder feedback.")
        return values

    def _toggle_leader(self, joints: np.ndarray) -> None:
        if self.manual_following:
            self._hold(joints)
            self.result = "Leader disengaged. Follower holding position."
            return
        try:
            leader = self._leader_positions()
        except ConnectionError as exc:
            self.result = str(exc)
            return
        self._send(leader, joints)
        self.manual_following = True
        self.result = f"Following leader joint angles at {MANUAL_FPS} Hz."

    def _follow_leader(self, joints: np.ndarray) -> None:
        try:
            leader = self._leader_positions()
        except ConnectionError as exc:
            self._hold(joints)
            self.result = str(exc)
            return
        sent = self._send(leader, joints)
        self.manual_status = f"Max follower tracking error: {np.max(np.abs(sent - joints)):.1f} deg"

    def _begin_return(self, joints: np.ndarray) -> None:
        if (
            self.start is None
            or self.trial is not None
            or (self.return_motion is not None and not self.return_motion.opening_only)
        ):
            return
        saved = np.asarray(self.start["joints_deg"], dtype=float)
        limits = np.array([self.follower.config.joint_limits[name] for name in MOTORS])
        target = np.clip(saved, limits[:, 0], limits[:, 1])
        target[:7] = self.model.clip_deg(target[:7])
        if np.max(np.abs(saved - target)) > START_JOINT_TOL:
            self.result = "Saved start is outside the follower limits. Teach a new start."
            return
        self._begin_joint_move(joints, target)
        self.result = "Returning follower to the saved start."

    def _begin_opening(self, joints: np.ndarray) -> None:
        self._begin_joint_move(joints, np.r_[joints[:7], self.start["joints_deg"][-1]], opening_only=True)
        self.result = "Opening gripper."

    def _begin_joint_move(
        self, joints: np.ndarray, target: np.ndarray, *, opening_only: bool = False
    ) -> None:
        # The minimum-jerk ramp has a peak slope of 1.875 in normalized time.
        speed = ServoConfig.gripper_speed_deg_s if opening_only else RETURN_SPEED_DEG_S
        span = float(np.max(np.abs(target - joints)))
        duration = max(1.5, 1.875 * span / speed)
        self.return_motion = StartReturn(
            joints.copy(), target, math.ceil(duration * MANUAL_FPS), opening_only=opening_only
        )
        self.stationary = Settling()

    def _return_step(self, joints: np.ndarray, now: float) -> None:
        motion = self.return_motion
        if motion is None:
            return
        operation = "Opening" if motion.opening_only else "Return"
        if motion.step and np.max(np.abs(joints - self.last_command)) > RETURN_MAX_TRACKING_ERROR_DEG:
            self._hold(joints)
            self.pending = ""
            self.result = f"{operation} stopped: follower did not track the joint command."
            return
        if motion.final_command_at is None:
            motion.step += 1
            blend = min_jerk(motion.step / motion.steps)
            self._send(motion.origin + blend * (motion.target - motion.origin), joints)
            if motion.step == motion.steps:
                motion.final_command_at = now
            return
        close = np.max(np.abs(joints - motion.target)) <= START_JOINT_TOL
        if motion.settling.update(close, now):
            self.return_motion = None
            self.stationary = Settling()
            self.result = (
                "Gripper open. Press Space to start or R to return."
                if motion.opening_only
                else "Returned to saved joints. Press Space to start."
            )
        elif now - motion.final_command_at >= RETURN_SETTLE_TIMEOUT_S:
            self._hold(joints)
            self.pending = ""
            self.result = f"{operation} stopped: joint motion did not settle in time."

    def _finish(self, status: str, now: float) -> None:
        if self.trial is not None:
            trial, self.trial = self.trial, None
            if status in (
                "tracking_error",
                "tracking_stalled",
                "orientation_drift",
                "hardware_or_runtime_error",
            ):
                self.xyz_wrist_trim_nm = None
            self.result = trial.finish(status, now)
            if status == "goal_plane_limit":
                self.result += " | Start with the camera closer to perpendicular to the tag."
            print(f"{self.result} | {trial.path}", flush=True)

    def _tracking_exceeded(self, joints: np.ndarray, now: float) -> bool:
        measured = joints[:7]
        commanded = self.last_command[:7]
        errors = commanded - measured
        worst_axis = int(np.argmax(np.abs(errors)))
        error = float(abs(errors[worst_axis]))
        self.trial.max_joint_tracking_error_deg = max(self.trial.max_joint_tracking_error_deg, error)
        if error <= SERVO_TRACKING_LIMIT_DEG:
            return False
        self.trial.tracking_failure = {
            "elapsed_s": max(0.0, now - self.trial.started_at),
            "joint": ARM_JOINTS[worst_axis],
            "measured_deg": measured.tolist(),
            "commanded_deg": commanded.tolist(),
            "command_minus_measured_deg": errors.tolist(),
        }
        return True

    def _record_transition(
        self, stamp: float, view: View | None, image_joints: np.ndarray, following_at_capture: bool
    ) -> None:
        before = self.previous_sample
        if not following_at_capture or not self.manual_following:
            self.previous_sample = None
            self.record_status = "Waiting for leader follow."
            return
        if view is None:
            self.previous_sample = None
            self.record_status = "Keep all servo tags in view."
            return
        r, p = self.model.fk(self.model.deg_to_q(image_joints[:7]))
        pose = (r @ self.rotation, p + r @ self.position)
        self.previous_sample = (stamp, view, p, pose)
        if before is None:
            self.record_status = "Waiting for the next usable frame."
            return
        prev_stamp, prev_view, prev_xyz, prev_pose = before
        dt = stamp - prev_stamp
        if not 0 < dt <= MAX_FRAME_AGE:
            self.record_status = "Waiting for two consecutive usable frames."
            return
        v = camera_velocity(self.model.pin, prev_pose, pose, dt)
        if np.linalg.norm(v[:3]) < 0.001 and np.linalg.norm(v[3:]) < 0.01:
            self.record_status = "Move the leader with the tag in view."
            return
        row = {
            "s0": prev_view.points.tolist(),
            "z0": prev_view.depth.tolist(),
            "tcp_xyz_m": prev_xyz.tolist(),
            "v_cam": v.tolist(),
            "dt_s": dt,
            "s1": view.points.tolist(),
            "z1": view.depth.tolist(),
        }
        self.record.write(json.dumps(row, allow_nan=False) + "\n")
        self.record_count += 1
        self.record_status = "Recording motion."

    def _save_start(self, view: View, joints: np.ndarray, color: np.ndarray) -> None:
        path = self.args.start
        payload = {
            "id": uuid.uuid4().hex,
            "saved_at": datetime.now().astimezone().isoformat(),
            "setup": self.setup,
            "joints_deg": joints.tolist(),
            "points": view.points.tolist(),
            "translation_m": view.translation.tolist(),
            "rotation_board_in_camera": view.rotation.tolist(),
            "initial_px": self.tracker.pixel_rmse(view.points, self.tracker.goal),
            "image": path.with_suffix(".png").name,
        }
        if view.centroid_px is not None:
            payload["mask_centroid_px"] = view.centroid_px.tolist()
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Could not encode the start image.")
        image_path = path.with_suffix(".png")
        with image_path.open("xb") as file:
            try:
                file.write(encoded.tobytes())
                write_json(path, payload)
            except OSError:
                image_path.unlink()
                raise
        self.saved = True
        self.result = f"Saved {path}"
        print(self.result, flush=True)

    def _start_trial(self, joints: np.ndarray, now: float) -> None:
        if not np.array_equal(joints[:7], self.model.clip_deg(joints[:7])):
            self.result = "Start outside the visual servo joint limits."
            return
        gripper_deg = self.start["joints_deg"][-1]
        self._hold(np.r_[joints[:7], gripper_deg])
        method = self.method.get()
        xyz_only = self.calibrated_xyz
        r, p = self.model.fk(self.model.deg_to_q(joints[:7]))
        self.xyz_goal_points = None
        self.xyz_orientation = None
        self.reference = p + r @ self.position
        settings = {
            "shared": {
                "hz": self.args.hz,
                "goal_z_mm": float(self.tracker.goal_translation[2] * 1000),
                "gain": self.args.gain,
                "timeout_s": self.args.timeout,
                "step_deg": self.joint_step_limit_deg,
                "speed_scale": self.servo_speed_scale,
                "joint_tracking_limit_deg": SERVO_TRACKING_LIMIT_DEG,
                "joint_target": "previous_command",
                "gravity_compensation": self.gravity is not None,
                "servo_axes": "xyz" if xyz_only else "xyz_rpy",
                "camera_speed_scaling": "xyz" if xyz_only else "common_twist",
                "target_loss_timeout_s": TARGET_LOSS_TIMEOUT_S,
                "target_reacquire_frames": TARGET_REACQUIRE_FRAMES,
                "max_travel_m": MAX_TRAVEL_M,
                "timer_starts_at": "space_after_gripper_open",
                "gripper_target_deg": gripper_deg,
            },
            "checkpoint": self.controllers[method][1],
        }
        if self.pixel_convergence:
            settings["shared"].update(
                convergence_criterion="pixel_rmse", convergence_pixel_tol=PIXEL_TOL,
                convergence_frames=SETTLE_FRAMES,
            )
        if xyz_only:
            settings["shared"].update(
                xyz_max_speed_m_s=self.calibrated_xyz_speed_limit_m_s,
                orientation_limit_deg=XYZ_ORIENTATION_LIMIT_DEG,
                xyz_command_lag_limit_deg=self.xyz_command_lag_limit_deg,
                xyz_tracking_wait_s=TRACKING_WAIT_S
                if self.xyz_command_lag_limit_deg is not None
                else None,
                xyz_hard_limit_wait_s=TRACKING_WAIT_S if self.xyz_command_lag_limit_deg is None else None,
                xyz_j6_trim_limit_nm=XYZ_WRIST_TRIM_LIMIT_NM,
                xyz_j7_trim_limit_nm=XYZ_WRIST_TRIM_LIMIT_NM,
            )
            if self.xyz_command_lag_limit_deg is None:
                settings["shared"].update(
                    xyz_tracking_policy="replan_with_headroom",
                    xyz_replan_lag_limit_deg=COMMAND_LAG_LIMIT_DEG,
                )
        else:
            settings["shared"].update(
                tracking_policy="replan_with_headroom",
                replan_lag_limit_deg=COMMAND_LAG_LIMIT_DEG,
                tracking_wait_s=TRACKING_WAIT_S,
            )
        output = self.args.output
        output.mkdir(parents=True, exist_ok=True)
        path = Path(tempfile.mkdtemp(prefix=f"{method}_", dir=output))
        self.trial = Trial(path, method, self.start, settings, now, joints)
        if self.xyz_wrist_trim_nm is not None:
            self.trial.wrist_trim_nm = self.xyz_wrist_trim_nm.tolist()
        self.result = f"Active | {method} | Waiting for {self.tracker.target_name}"

    def _trial_step(
        self,
        stamp: float,
        view: View | None,
        tags: int,
        joints: np.ndarray,
        q: np.ndarray,
        tcp_xyz: np.ndarray,
        pose: tuple[np.ndarray, np.ndarray],
        stable: bool,
    ) -> None:
        trial = self.trial
        gripper_deg = self.start["joints_deg"][-1]
        now = time.perf_counter()
        status = ""
        command = None
        displacement = None
        xyz_only = trial.xyz_only
        wrist_rotation = pose[0] @ self.rotation.T if xyz_only else None
        phase = "holding"
        if self._tracking_exceeded(joints, now):
            status = "tracking_error"
        elif now - trial.started_at >= self.args.timeout:
            status = "timeout_waiting_for_tag" if trial.first_view_s is None else "timeout"
        elif trial.target_lost_at is not None and now - trial.target_lost_at >= TARGET_LOSS_TIMEOUT_S:
            status = "lost_target"
        elif view is None:
            trial.xyz_start.update(False, stamp, XYZ_START_STABLE_FRAMES)
            trial.tracking_wait_since = None
            if trial.first_view_s is not None:
                if trial.target_lost_at is None:
                    trial.target_lost_at = now
                    trial.settling = Settling()
                trial.reacquire.update(False, stamp, TARGET_REACQUIRE_FRAMES)
                self.result = f"Paused | {trial.method} | Waiting for {self.tracker.target_name}"
        elif (
            view.plane_distance < MIN_PLANE_DISTANCE
            or np.linalg.norm(pose[1] - self.reference) > MAX_TRAVEL_M
        ):
            status = "workspace_limit"
        elif (
            xyz_only
            and self.xyz_orientation is not None
            and rotation_angle_deg(self.xyz_orientation.T @ wrist_rotation) > XYZ_ORIENTATION_LIMIT_DEG
        ):
            status = "orientation_drift"
        elif trial.target_lost_at is not None and not trial.reacquire.update(
            True, stamp, TARGET_REACQUIRE_FRAMES
        ):
            self.result = (
                f"Paused | {trial.method} | {self.tracker.target_name} "
                f"{trial.reacquire.consecutive}/{TARGET_REACQUIRE_FRAMES}"
            )
        else:
            if trial.target_lost_at is not None:
                trial.target_lost_at = None
                trial.reacquire = Settling()
                trial.reacquisitions += 1
                self.result = f"Active | {trial.method}"
            elif trial.first_view_s is None:
                self.result = f"Active | {trial.method}"
            if xyz_only:
                aligned = bool(np.all(np.abs(view.translation - self.tracker.goal_translation) <= POSITION_TOL))
            elif self.pixel_convergence:
                aligned = self.tracker.pixel_rmse(view.points, self.tracker.goal) < PIXEL_TOL
            else:
                aligned = self.tracker.converged(view)
            if aligned:
                trial.tracking_wait_since = None
            if trial.settling.update(aligned and (self.pixel_convergence or stable), stamp):
                status = "converged"
            elif xyz_only and not aligned and trial.goal_points is None:
                phase = "waiting_for_still_pose"
                if view.rotation[:, 2] @ self.tracker.goal_translation < MIN_PLANE_DISTANCE:
                    status = "goal_plane_limit"
                elif trial.xyz_start.update(stable, stamp, XYZ_START_STABLE_FRAMES):
                    try:
                        trial.goal_points = self.tracker.fixed_orientation_goal(view.rotation)
                        self.xyz_goal_points = trial.goal_points
                        self.xyz_orientation = wrist_rotation.copy()
                        self._hold(np.r_[joints[:7], gripper_deg])
                        command = self.last_command
                    except ValueError as exc:
                        print(f"{trial.method} XYZ | {exc}", flush=True)
                        status = "invalid_xyz_goal"
                else:
                    self.result = f"{trial.method} XYZ | Waiting for a stable image and wrist"
            elif not aligned:
                phase = "visual_feedback"
                model = self.controllers[trial.method][0]
                jacobian = (
                    interaction(view.points, view.depth)
                    if model is None
                    else model.camera_jacobian(
                        view.points, view.depth, q if model.state_input == "q_rad" else tcp_xyz, self.period
                    )
                )
                if not np.isfinite(jacobian).all():
                    status = "invalid_controller"
                elif xyz_only:
                    velocity = control_translation(
                        jacobian,
                        view.points - trial.goal_points,
                        self.args.gain,
                        self.calibrated_xyz_speed_limit_m_s,
                    )
                    displacement = self._hold_xyz_rotation(
                        self.rotation @ velocity * self.period, wrist_rotation
                    )
                    self.result = f"Active | {trial.method} XYZ"
                else:
                    twist = control_twist(jacobian, view.points - self.tracker.goal, self.args.gain)
                    displacement = camera_to_tcp(self.rotation, self.position, twist) * self.period
        if displacement is not None:
            status, command = self._send_servo_step(stamp, view, joints, q, pose, displacement)
            if command is not None:
                trial.steps += 1
        if status:
            self._hold(np.r_[joints[:7], gripper_deg])
            command = self.last_command
        trial.log(stamp, tags, view, self.tracker, joints, command, phase=phase)
        if status:
            self._finish(status, stamp if status == "converged" else time.perf_counter())

    def _hold_xyz_rotation(self, step: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        # Keep the starting wrist orientation while the image controller requests only translation.
        hold_rotation = self.model.pin.log3(rotation.T @ self.xyz_orientation) * (3 * self.period)
        return np.r_[step, hold_rotation]

    def _servo_joint_target(self, previous_target: np.ndarray, dq: np.ndarray) -> np.ndarray | None:
        """Apply the normal servo speed and joint limits to an IK increment."""
        if not np.isfinite(dq).all():
            return None
        delta = self.model.q_to_deg(dq) * self.servo_speed_scale
        if self.joint_step_limit_deg is not None:
            peak = float(np.max(np.abs(delta)))
            delta *= self.joint_step_limit_deg / max(self.joint_step_limit_deg, peak)
        return self.model.clip_deg(previous_target + delta)

    def _fit_tracking_target(
        self,
        q: np.ndarray,
        displacement: np.ndarray,
        measured: np.ndarray,
        previous_target: np.ndarray,
        target: np.ndarray,
    ) -> np.ndarray | None:
        """Reserve feedback headroom and replan around saturated joints."""
        lag_budget = COMMAND_LAG_LIMIT_DEG
        budget_with_tolerance = lag_budget + JOINT_TARGET_EPS_DEG
        previous_error = previous_target - measured
        locked = np.abs(previous_error) > budget_with_tolerance
        anchor = previous_target
        if locked.any():
            # Retract a stale setpoint toward feedback before solving motion for the other joints.
            retreat = np.where(locked, np.clip(previous_error, -lag_budget, lag_budget) - previous_error, 0.0)
            if self.joint_step_limit_deg is not None:
                retreat = np.clip(retreat, -self.joint_step_limit_deg, self.joint_step_limit_deg)
            anchor = self.model.clip_deg(previous_target + retreat)
            dq = self.model.tcp_twist_to_dq(q, displacement, locked_joints=locked)
            target = self._servo_joint_target(anchor, dq)
            if target is None:
                return None

        anchor_error = anchor - measured
        for _ in range(locked.size):
            outside = np.flatnonzero(~locked & (np.abs(target - measured) > budget_with_tolerance))
            if outside.size == 0:
                return target
            step = target - anchor
            headroom = lag_budget - np.sign(step[outside]) * anchor_error[outside]
            fractions = headroom / np.abs(step[outside])
            limiting = int(np.argmin(fractions))
            scaled = step * np.clip(fractions[limiting], 0.0, 1.0)
            if np.max(np.abs(scaled)) > JOINT_TARGET_EPS_DEG:
                return anchor + scaled

            # Hold the saturated joint at the anchor and resolve the same TCP displacement.
            locked[outside[limiting]] = True
            dq = self.model.tcp_twist_to_dq(q, displacement, locked_joints=locked)
            target = self._servo_joint_target(anchor, dq)
            if target is None:
                return None
        return anchor

    def _send_servo_step(
        self,
        stamp: float,
        view: View,
        joints: np.ndarray,
        q: np.ndarray,
        pose: tuple[np.ndarray, np.ndarray],
        displacement: np.ndarray,
    ) -> tuple[str, np.ndarray | None]:
        if not np.isfinite(displacement).all():
            return "invalid_controller", None
        previous_target = self.last_command[:7]
        target = self._servo_joint_target(previous_target, self.model.tcp_twist_to_dq(q, displacement))
        if target is None:
            return "invalid_controller", None
        lag_wait_limit = self.xyz_command_lag_limit_deg if self.trial.xyz_only else None
        limited_by_tracking = False
        if lag_wait_limit is None:
            previous_lag = float(np.max(np.abs(previous_target - joints[:7])))
            if previous_lag > SERVO_TRACKING_LIMIT_DEG:
                self._tracking_exceeded(joints, time.perf_counter())
                return "tracking_error", None
            requested_lag = float(np.max(np.abs(target - joints[:7])))
            if max(previous_lag, requested_lag) > COMMAND_LAG_LIMIT_DEG + JOINT_TARGET_EPS_DEG:
                target = self._fit_tracking_target(q, displacement, joints[:7], previous_target, target)
                if target is None:
                    return "invalid_controller", None
                limited_by_tracking = True
        next_r, next_p = self.model.fk(self.model.deg_to_q(target))
        if self.trial.xyz_only:
            next_tilt = rotation_angle_deg(self.xyz_orientation.T @ next_r)
            if next_tilt > XYZ_ORIENTATION_LIMIT_DEG:
                return "orientation_drift", None
        next_camera = next_p + next_r @ self.position
        plane_step = view.rotation[:, 2] @ pose[0].T @ (next_camera - pose[1])
        travel = np.linalg.norm(next_camera - self.reference)
        if travel > MAX_TRAVEL_M or view.plane_distance - plane_step < MIN_PLANE_DISTANCE:
            return "workspace_limit", None
        if time.perf_counter() - stamp > MAX_FRAME_AGE:
            return "stale_frame", None
        if time.perf_counter() - self.trial.started_at >= self.args.timeout:
            return "timeout", None
        lag = float(np.max(np.abs(target - joints[:7])))
        unchanged = np.max(np.abs(target - previous_target)) <= JOINT_TARGET_EPS_DEG
        if (lag_wait_limit is not None and lag > lag_wait_limit) or (
            limited_by_tracking and unchanged
        ):
            now = time.perf_counter()
            if self.trial.tracking_wait_since is None:
                self.trial.tracking_wait_since = now
            if now - self.trial.tracking_wait_since >= TRACKING_WAIT_S:
                return "tracking_stalled", None
            self.result += " | Waiting for joint feedback"
            return "", None
        self.trial.tracking_wait_since = None
        if lag > SERVO_TRACKING_LIMIT_DEG:
            return "tracking_error", None
        if unchanged:
            return "", None
        return "", self._send(np.r_[target, self.start["joints_deg"][-1]], joints)

    def _show(
        self,
        color: np.ndarray,
        corners: list[np.ndarray],
        tags: list[int],
        view: View | None,
        joints: np.ndarray,
    ) -> None:
        canvas = color.copy()
        cv2.drawMarker(
            canvas, tuple(self.tracker.center.round().astype(int)), (0, 220, 255), cv2.MARKER_CROSS, 16, 1
        )
        for corner, tag in zip(corners, tags, strict=True):
            contour = corner.round().astype(np.int32)
            overlay = (0, 255, 70) if tag in self.tracker.servo_ids else (255, 200, 0)
            cv2.polylines(canvas, [contour], True, overlay, 1, cv2.LINE_AA)
            cv2.putText(canvas, str(tag), tuple(contour[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.4, overlay, 1)
        if view is not None and view.centroid_px is not None:
            cv2.drawMarker(
                canvas, tuple(view.centroid_px.round().astype(int)), (240, 70, 170), cv2.MARKER_TILTED_CROSS, 16, 2
            )
        target = "Detected" if tags else "No target"
        servo_seen = sum(tag in self.tracker.servo_ids for tag in tags)
        pose = "Pose ready" if view is not None else "Waiting for servo pose"
        self.detection.configure(
            bg="#127443" if tags else "#a02121",
            text=f"{target} {len(tags)}/{self.tracker.target_count}   "
            f"Servo {servo_seen}/{len(self.tracker.servo_ids)}   {pose}",
        )
        self.photo = ImageTk.PhotoImage(Image.fromarray(canvas))
        self.video.configure(image=self.photo)
        if self.return_motion is not None:
            mode = "Opening gripper" if self.return_motion.opening_only else "Returning"
        else:
            mode = (
                "Servo" if self.trial is not None else "Leader following" if self.manual_following else "Hold"
            )
        details = [f"{mode}  |  {self.result}"]
        if self.manual_status:
            details.append(self.manual_status)
        if self.record is not None:
            details.append(f"Recorded transitions: {self.record_count}  |  {self.record_status}")
        if view is not None:
            px, xyz, rpy = self.tracker.errors(view)
            xyz_only = self.calibrated_xyz
            if xyz_only and self.xyz_goal_points is not None:
                px = self.tracker.pixel_rmse(view.points, self.xyz_goal_points)
            distance = f"Z {view.translation[2] * 100:.2f} cm  |  Target Z {self.tracker.goal_translation[2] * 100:g} cm"
            details.append(
                f"Error {px:.2f} px  |  {distance}"
                if not xyz_only or self.xyz_goal_points is not None
                else distance
            )
            details.append(
                f"XYZ error (mm)  {xyz[0] * 1000:+.1f}  {xyz[1] * 1000:+.1f}  {xyz[2] * 1000:+.1f}"
            )
            if not xyz_only:
                details.append(f"Roll / pitch / yaw (deg)  {rpy[0]:+.2f}  {rpy[1]:+.2f}  {rpy[2]:+.2f}")
            if self.start is not None and self.trial is None:
                joint_error, image_error = start_errors(self.start, self.tracker, view, joints)
                details.append(f"Start mismatch  {joint_error:.2f} deg max  /  {image_error:.2f} px")
        if self.trial is not None:
            details.append(
                f"Visual steps {self.trial.steps}"
                f"  |  Settled {self.trial.settling.consecutive}/{SETTLE_FRAMES}"
            )
        self.details.set("\n".join(details))
        if self.start is None:
            self.motion_button.configure(text="C  Hold" if self.manual_following else "C  Follow leader")
        else:
            busy = self.return_motion is not None or self.trial is not None
            self.motion_button.configure(state=tk.DISABLED if busy else tk.NORMAL)

    def _detect(self, color: np.ndarray) -> TagDetection:
        if isinstance(self.tracker, BottleTracker):
            return self.tracker.detect(color)
        return self.tracker.detect(cv2.cvtColor(color, cv2.COLOR_RGB2GRAY))

    def _tick(
        self,
        color: np.ndarray,
        stamp: float,
        joints: np.ndarray,
        image_joints: np.ndarray,
        following_at_capture: bool,
        detection: TagDetection,
    ) -> None:
        corners, tags, view = detection
        stable = (
            self.return_motion is None
            and self.last_joints is not None
            and np.max(np.abs(image_joints - self.last_joints)) <= STATIONARY_DEG
            and np.max(np.abs(joints - image_joints)) <= STATIONARY_DEG
        )
        still = self.stationary.update(stable, stamp)
        self.last_joints = image_joints
        q = self.model.deg_to_q(joints[:7])
        r, p = self.model.fk(q)
        pose = (r @ self.rotation, p + r @ self.position)
        if self.record is not None:
            self._record_transition(stamp, view, image_joints, following_at_capture)

        action = self.pending
        if self.start is None:
            self.pending = ""
        if self.trial is not None:
            if stamp >= self.trial.started_at:
                self._trial_step(
                    stamp,
                    view,
                    len(tags),
                    joints,
                    q,
                    p,
                    pose,
                    stable,
                )
        elif action == "start" and self.start is None and self.args.start is not None:
            if self.saved:
                self.result = "Start already saved."
            elif (
                view is None
                or view.plane_distance < MIN_PLANE_DISTANCE
                or not still
                or time.perf_counter() - stamp > MAX_FRAME_AGE
            ):
                self.result = "Keep all servo tags visible within range and hold still for 5 frames."
            else:
                self._hold(joints)
                self._save_start(view, joints, color)
        self._show(color, corners, tags, view, joints)

    def loop(self, camera: RealSenseCamera) -> None:
        """Pace follower commands separately from the vision worker."""
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="apriltag") as vision:
            self._control_loop(camera, vision)

    def _control_loop(self, camera: RealSenseCamera, vision: ThreadPoolExecutor) -> None:
        latest_valid = time.perf_counter()
        last_submitted = None
        last_processed = latest_valid
        next_frame = latest_valid
        camera_halted = False
        job: tuple[Future[TagDetection], np.ndarray, float, np.ndarray, bool] | None = None
        timer = CycleTimer(MANUAL_FPS, records_data=False)
        joints = motor_positions(self.follower.bus)
        self._hold(joints)
        if self.start is not None and abs(joints[-1] - self.start["joints_deg"][-1]) > START_JOINT_TOL:
            self._begin_opening(joints)
        try:
            while not self.quit:
                timer.tick()
                self.root.update()
                if self.pending in ("stop", "quit"):
                    self._hold(motor_positions(self.follower.bus))
                    if self.trial is not None:
                        self._finish("operator_stop", time.perf_counter())
                    else:
                        self.result = "Follower holding position."
                    self.quit = self.pending == "quit"
                    self.pending = ""
                    timer.wait()
                    continue

                now = time.perf_counter()
                # Read the existing RealSense RGB buffer and its timestamp together.
                with camera.frame_lock:
                    color, stamp = camera.latest_color_frame, camera.latest_timestamp
                ready = None
                if job is not None and job[0].done():
                    ready, job = job, None
                    if now - ready[2] > MAX_FRAME_AGE:
                        ready = None
                previous_command = self.last_command
                feedback = motor_positions(self.follower.bus) if self.gravity is not None else None
                if (
                    feedback is not None
                    and self.trial is not None
                    and ready is None
                    and self._tracking_exceeded(feedback, now)
                ):
                    self.pending = ""
                    self._hold(feedback)
                    self._finish("tracking_error", now)
                if color is not None and stamp is not None and now - stamp <= MAX_FRAME_AGE:
                    latest_valid = stamp
                    camera_halted = False
                    submit_frame = job is None and stamp != last_submitted and now >= next_frame
                    start_requested = self.pending == "start" and self.start is not None
                    stale_trial = (
                        self.trial is not None
                        and ready is None
                        and now - max(last_processed, self.trial.started_at) > MAX_FRAME_AGE
                    )
                    if (
                        submit_frame
                        or ready is not None
                        or stale_trial
                        or start_requested
                        or self.pending in ("clutch", "return")
                        or self.manual_following
                        or self.return_motion is not None
                    ):
                        joints = feedback if feedback is not None else motor_positions(self.follower.bus)
                        if start_requested:
                            opening = self.return_motion is not None and self.return_motion.opening_only
                            if self.trial is not None:
                                self.pending = ""
                            elif (
                                not opening
                                and abs(joints[-1] - self.start["joints_deg"][-1]) > START_JOINT_TOL
                            ):
                                self._begin_opening(joints)
                            elif not opening:
                                self.pending = ""
                                self._start_trial(joints, now)
                        elif self.pending == "clutch":
                            self.pending = ""
                            if self.trial is None:
                                self._toggle_leader(joints)
                        elif self.pending == "return":
                            self.pending = ""
                            self._begin_return(joints)
                        elif self.manual_following and self.pending != "start":
                            self._follow_leader(joints)
                        if self.return_motion is not None:
                            if not self.return_motion.opening_only:
                                self.pending = ""
                            self._return_step(joints, now)
                        if stale_trial:
                            self._hold(joints)
                            self._finish("stale_frame", now)
                        if ready is not None:
                            detected, image, captured_at, image_joints, following_at_capture = ready
                            self._tick(
                                image,
                                captured_at,
                                joints,
                                image_joints,
                                following_at_capture,
                                detected.result(),
                            )
                            last_processed = captured_at
                        if submit_frame:
                            job = (
                                vision.submit(self._detect, color),
                                color,
                                stamp,
                                joints,
                                self.manual_following,
                            )
                            last_submitted = stamp
                            next_frame = max(next_frame + self.period, now)
                elif now - latest_valid > MAX_FRAME_AGE:
                    self.pending = ""
                    if not camera_halted:
                        self._hold(feedback if feedback is not None else motor_positions(self.follower.bus))
                        self._finish("stale_camera", now)
                        self.stationary = Settling()
                        camera_halted = True
                        retry = (
                            "Press R to return" if self.start is not None else "Press C to re-engage leader"
                        )
                        self.result = f"Camera timeout. {retry} after the image returns."
                        self.detection.configure(bg="#a02121", text="Camera timeout")
                        self.details.set(self.result)
                        self.motion_button.configure(state=tk.NORMAL)
                        if self.start is None:
                            self.motion_button.configure(text="C  Follow leader")
                # Refresh the fixed target and gravity torque on cycles without a new command.
                if feedback is not None and self.last_command is previous_command:
                    self._send(previous_command, feedback)
                timer.wait()
        except KeyboardInterrupt:
            self._hold(motor_positions(self.follower.bus))
            self._finish("operator_stop", time.perf_counter())
        except Exception:
            self._finish("hardware_or_runtime_error", time.perf_counter())
            raise


def capture_bottle_reference(args: argparse.Namespace) -> None:
    """Capture a SAM 3.1 mask and label template with the camera only."""
    if args.output.exists():
        raise FileExistsError(args.output)
    detector = sam31_detector(args.query, args.sam31_model)
    camera = RealSenseCamera(
        RealSenseCameraConfig(
            serial_number_or_name=args.serial, fps=args.camera_fps, width=args.width, height=args.height
        )
    )
    if args.image is None:
        input("Show the complete bottle and its flat textured label to the wrist camera, then press Enter: ")
    with ExitStack() as stack:
        camera.connect()
        stack.callback(camera.disconnect)
        info, deproject = camera_calibration(camera)
        if args.image is None:
            rgb = camera.read_latest().copy()
        else:
            image = cv2.imread(str(args.image))
            if image is None:
                raise ValueError(f"Cannot read wrist image {args.image}.")
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (info["height"], info["width"]):
        raise ValueError("Bottle reference image must match the active camera resolution.")
    corners = choose_corners(rgb) if args.corners is None else np.array(args.corners).reshape(4, 2)
    center = save_reference(
        args.output, rgb, corners, (args.label_width_mm, args.label_height_mm), detector, args.query,
        info, np.array(info["k"]), np.array(info["distortion"]), deproject,
    )
    print(f"Bottle mask centroid ({center[0]:.2f}, {center[1]:.2f}) px | Saved {args.output}")


def run_live(args: argparse.Namespace) -> None:
    """Prepare devices and run the GUI for teaching or evaluation."""
    rotation, position = handeye(args.handeye, args.side)
    if args.urdf is None:
        raise ValueError("Set OPENARM_URDF or pass --urdf.")
    urdf = args.urdf.expanduser()
    model = ArmModel(args.side, str(urdf))
    if model.fid >= model.model.nframes or len(set(model.jids)) != 7 or min(model.jids) == 0:
        raise ValueError("URDF lacks the selected OpenArm joints or hand TCP.")
    gravity = GravityModel(str(urdf), args.side) if args.mode == "run" else None
    reference_path = getattr(args, "bottle_reference", None)
    reference_bytes = reference_path.read_bytes() if reference_path is not None else None
    reference = json.loads(reference_bytes) if reference_bytes is not None else None
    board = None
    bottle_setup = {}
    if reference is None:
        board = Board(
            args.rows, args.cols, tuple(args.ids or range(args.rows * args.cols)),
            args.tag_size_mm / 1000, args.gap_mm / 1000,
        )
    else:
        if reference.get("version") != 1:
            raise ValueError("Use a version 1 bottle reference and calibrated bottle control.")
        bottle_setup = {
            "bottle": {
                "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
                "sam31_model": Path(args.sam31_model or DEFAULT_SAM31_MODEL).name,
            }
        }
    start = read_json(args.start) if args.mode == "run" else None
    servo_ids = tuple(args.servo_ids) if args.servo_ids is not None else None
    if start is not None:
        if reference is None and start["setup"].get("bottle") is None and servo_ids is None:
            servo_ids = servo_tag_ids(start["setup"])
        q_start = np.asarray(start["joints_deg"])
        s_start = np.asarray(start["points"])
        if (
            q_start.shape != (8,)
            or s_start.shape != (servo_point_count(start["setup"]), 2)
            or not np.isfinite(q_start).all()
            or not np.isfinite(s_start).all()
        ):
            raise ValueError("Malformed start joints or image features.")
    if (
        args.mode == "teach"
        and args.start is not None
        and (args.start.exists() or args.start.with_suffix(".png").exists())
    ):
        raise FileExistsError(args.start)

    controllers: dict[str, tuple[ImagePINN | None, str | None]] = {
        "ibvs": (None, None)
    }
    trained_setups = {}
    if args.mode == "run" and args.checkpoint:
        import torch

        from .train import load_checkpoint

        torch.set_num_threads(1)
        for path in args.checkpoint:
            network, trained_setup = load_checkpoint(path)
            if network.kind in controllers:
                raise ValueError(f"Provide one checkpoint per backbone, duplicate {network.kind}.")
            controllers[network.kind] = (network, hashlib.sha256(path.read_bytes()).hexdigest())
            trained_setups[network.kind] = trained_setup

    with ExitStack() as stack:
        try:
            root = tk.Tk()
        except tk.TclError as exc:
            raise ValueError(f"The experiment needs an accessible desktop display: {exc}") from exc
        stack.callback(root.destroy)
        root.withdraw()
        camera = RealSenseCamera(
            RealSenseCameraConfig(
                serial_number_or_name=args.serial, fps=args.camera_fps, width=args.width, height=args.height
            )
        )
        camera.connect()
        stack.callback(camera.disconnect)
        if board is not None:
            tracker, camera_info = camera_tracker(camera, board, servo_ids)
            target_setup = {
                "board": {**asdict(board), "ids": list(board.ids)}, "servo_ids": list(tracker.servo_ids)
            }
        else:
            camera_info, deproject = camera_calibration(camera)
            if camera_info != reference["camera"]:
                raise ValueError("Bottle reference camera or calibration differs from the current D405.")
            detector = sam31_detector(reference["query"], args.sam31_model)
            tracker = BottleTracker(
                reference, reference_image(reference), detector, np.array(camera_info["k"]),
                np.array(camera_info["distortion"]), camera_info["width"], camera_info["height"],
                inverse_deproject=deproject,
            )
            stack.callback(tracker.close)
            target_setup = bottle_setup
        setup = {
            **target_setup,
            "camera": camera_info,
            "side": args.side,
            "urdf_sha256": hashlib.sha256(urdf.read_bytes()).hexdigest(),
        }
        setup["handeye"] = {"r_tcp_cam": rotation.tolist(), "cam_p_tcp": position.tolist()}
        if start is not None:
            validate_setup(start["setup"], setup)
        for kind, trained_setup in trained_setups.items():
            validate_setup(trained_setup, setup)
            if controllers[kind][0].corners != len(tracker.goal):
                raise ValueError(f"Checkpoint {kind} has the wrong number of corners.")
        depth_cm = tracker.goal_translation[2] * 100
        print(f"{tracker.target_name} | {len(tracker.goal)} points | Target Z {depth_cm:g} cm", flush=True)

        record = None
        if args.mode == "teach" and args.record is not None:
            args.record.parent.mkdir(parents=True, exist_ok=True)
            record = stack.enter_context(args.record.open("x", encoding="utf-8", buffering=1))
            record.write(json.dumps({"version": RECORDING_VERSION, "setup": setup}) + "\n")

        leader_gc = None
        if args.mode == "teach":
            leader = OpenArmLeader(OpenArmLeaderConfig(port=args.leader_port, id=args.leader_id))
            # Use the existing motor bus/configuration without OpenArmLeader.connect resetting encoder zeros.
            stack.callback(lambda: leader.disconnect() if leader.is_connected else None)
            leader.bus.connect()
            leader.configure()
            leader_gc = LeaderGC(leader, args.side, urdf_path=str(urdf))
            stack.callback(leader_gc.stop)
            leader_gc.start()
            print(
                f"Leader gravity compensation active on {args.leader_port}. Click Follow leader or press C.",
                flush=True,
            )
        follower = OpenArmFollower(
            OpenArmFollowerConfig(port=args.follower_port, side=args.side, id=args.follower_id)
        )
        stack.callback(lambda: follower.disconnect() if follower.is_connected else None)
        follower.connect(calibrate=False)
        root.deiconify()
        experiment = Experiment(
            args,
            root,
            follower,
            leader_gc,
            model,
            tracker,
            setup,
            rotation,
            position,
            start,
            controllers,
            record,
            gravity=gravity,
            calibrated_xyz=args.mode == "run" and args.xyz_only,
        )
        experiment.loop(camera)
        if record is not None:
            print(f"Recorded {experiment.record_count} transitions in {args.record}", flush=True)
