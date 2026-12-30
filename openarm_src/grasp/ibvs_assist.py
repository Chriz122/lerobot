"""
ibvs_assist：腕部 IBVS 夾取並交回 ACT 搬運與放置。

以 lerobot-rollout 的第三方策略註冊（--strategy.type=ibvs_assist）。
import 本模組即完成註冊；rollout_home.py 會自動 import。

ACT 只控制手臂關節，夾爪沿用初始開度或最後一筆 IBVS 命令。
每支手臂各自判斷接手條件：
- 另一支手臂照常吃 ACT 的命令；接手的手臂命令被 IBVS 覆寫。
- 每臂夾取一次，ACT 搬運後可再次由 IBVS 接手放置。
- 交回時重置 ACT 的動作佇列，讓它從目前姿態重新規劃。

以夾爪幾何和腕部 RGB-D 做免示教 XYZ 伺服。
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from lerobot.rollout.configs import RolloutStrategyConfig
from lerobot.rollout.context import HardwareContext, RolloutContext
from lerobot.rollout.strategies.base import BaseStrategy
from lerobot.rollout.strategies.core import send_next_action
from lerobot.utils.cycle_timer import CycleTimer

from .detector import DEFAULT_MODEL, DEFAULT_SAM31_MODEL, DEFAULT_YOLOE_MODEL, AsyncDetector, Detection
from .ego_calibration import TrayRegistration
from .fusion import pad_midpoint
from .kinematics import ARM_JOINTS
from .placement import ContactGrip, GripHold, Placement, Tray, motor_load, tray_mask
from .servo import candidate_log
from .video_recording import RolloutVideoRecorder, draw_ego_modes

logger = logging.getLogger(__name__)

GRASP_DIR = os.path.dirname(os.path.abspath(__file__))
TRACK_TRAIL_POINTS = 30


@RolloutStrategyConfig.register_subclass("ibvs_assist")
@dataclass
class IbvsAssistStrategyConfig(RolloutStrategyConfig):
    """--strategy.type=ibvs_assist 的參數（皆為 --strategy.<name>）。"""

    arms: str = "left,right"
    lock_left: bool = False
    auto_dual_arm: bool = False
    pregrasp_m: float = 0.10           # 接手用的瓶軸參考距離
    handeye_left: str = ""
    handeye_right: str = ""
    pinn_seed: int = 0
    pinn_shadow: bool = True
    contact_grip: bool = False
    fusion_right: bool = True
    fusion_left: bool = True
    tcp_finish: bool = True
    tcp_precompute: bool = True
    preopen: bool = False
    observe_only: bool = False          # 只偵測、印出何時會接手，不覆寫任何命令（第一次上機先用這個）
    detector: str = "yoloe"             # OWLv2、YOLOE-26-seg 或 SAM 3.1
    detector_model: str = DEFAULT_MODEL
    yoloe_model: str = DEFAULT_YOLOE_MODEL
    sam31_model: str = DEFAULT_SAM31_MODEL
    detector_threshold: float = 0.10
    detector_hz: float = 30.0           # 偵測頻率上限；實際受推論時間限制（1 台相機約 28 Hz、2 台約 19 Hz）
    idle_detect_every: int = 3          # 有手臂在接手時，其他閒置手臂的相機每幾拍才送一次偵測（讓接手的手臂偵測更快）
    trigger_score: float = 0.25
    trigger_frames: int = 3
    trigger_max_depth_m: float = 0.35
    min_policy_time_s: float = 1.0      # rollout 開始後至少這麼久才允許接手
    gain: float = 1.5
    max_speed_m_s: float = 0.04
    ibvs_speed_scale: float = 1.0       # 夾取的移動與夾爪速度倍率
    tray_place: bool = False
    home_after_place: bool = False
    place_once: bool = False
    lift_m: float = 0.05                # 夾取後交回 ACT 前的抬升距離
    trigger_max_px: float = 120.0       # 觸發時瓶子框中心離 s* 最多幾 px（畫面裡有別支手臂的瓶子時很重要）
    track_gate_m: float = 0.04          # 接手後只追鎖定的那支瓶子：框的瓶子點離鎖定位置（水平）最多幾 m
    query_left: str = ""                # 左臂要找的瓶子（預設 bottle），例如 "coca cola bottle"
    query_right: str = ""               # 右臂要找的瓶子，例如 "blue bottle"
    # 交回 ACT 時 ACT 第一拍常和目前姿態差 10° 以上：該手臂的 step_guard 每拍上限從 handback_start_step_deg
    # 漸增回原本的上限（OPENARM_MAX_STEP_DEG，預設 4°），歷時 handback_ramp_s 秒。0 = 不額外限速
    handback_ramp_s: float = 2.0
    handback_start_step_deg: float = 0.3
    # 一支手臂 IBVS 夾取時，另一支手臂停住（保持最後一次命令的姿態與夾爪），IBVS 結束後兩支一起交回 ACT。
    # false = 另一支照常跟 ACT 動
    freeze_other_arm: bool = False


class IbvsAssistStrategy(BaseStrategy):
    def setup(self, ctx: RolloutContext) -> None:
        from .kinematics import ArmModel
        from .servo import ArmGraspServo, GeometricTarget, ServoConfig

        cfg: IbvsAssistStrategyConfig = self.config
        if cfg.place_once and (not cfg.tray_place or cfg.arms.strip() != "right" or not cfg.contact_grip):
            raise ValueError("place_once requires right arm, tray_place and contact_grip")
        if not 0 < cfg.ibvs_speed_scale <= 1:
            raise ValueError("ibvs_speed_scale must be in (0, 1].")
        super().setup(ctx)
        self._attach_log_file()
        robot = ctx.hardware.robot_wrapper.inner
        self._robot = robot
        self._servos: dict[str, ArmGraspServo] = {}
        self._cams = {}
        self._depth_scale = {}
        self._last_capture: dict[str, float] = {}
        self._logged_frame: dict[str, int] = {}
        self._idle_report: dict[str, float] = {}
        self._preview: dict[str, tuple[float, np.ndarray]] = {}
        queries = {}
        self._held_poses: dict[str, dict[str, float]] = {}
        self._side_history: deque[frozenset[str]] = deque(maxlen=7)
        for side in [s.strip() for s in cfg.arms.split(",") if s.strip()]:
            if cfg.lock_left and side == "left":
                continue
            cam_name = f"wrist_{side}"
            if cam_name not in robot.cameras:
                logger.warning("[IBVS] 沒有相機 %s，%s 手臂只用 ACT", cam_name, side)
                continue
            cam = robot.cameras[cam_name]
            self._enable_depth(cam)
            intr, scale = self._intrinsics(cam)
            override = getattr(cfg, f"query_{side}", "").strip()
            calibration = os.path.expanduser(getattr(cfg, f"handeye_{side}"))
            target = GeometricTarget.from_camera(
                intr, (cam.width, cam.height), override or "bottle", cfg.pregrasp_m,
                cfg.detector != "owlv2", calibration,
            )
            logger.info("[IBVS] %s 連續 IBVS，接手參考距離 %.0f mm，手眼外參 %s",
                        side, cfg.pregrasp_m * 1000, calibration or "名義安裝值")
            fusion = getattr(cfg, f"fusion_{side}")
            servo_cfg = ServoConfig(trigger_score=cfg.trigger_score, trigger_frames=cfg.trigger_frames,
                                    pinn_seed=cfg.pinn_seed, pinn_shadow=cfg.pinn_shadow,
                                    bottle_fusion=fusion, tol_m=0.002 if fusion else 0.003,
                                    tcp_finish=cfg.tcp_finish, tcp_precompute=cfg.tcp_precompute,
                                    trigger_max_depth_m=cfg.trigger_max_depth_m, gain=cfg.gain,
                                    max_speed_m_s=cfg.max_speed_m_s, lift_m=cfg.lift_m,
                                    speed_scale=cfg.ibvs_speed_scale,
                                    trigger_max_px_from_target=cfg.trigger_max_px,
                                    track_gate_m=cfg.track_gate_m)
            logger.info("[IBVS] %s 四法融合 %s，追蹤容差 %.1f mm", side, "啟用" if fusion else "關閉",
                        servo_cfg.tol_m * 1000)
            if servo_cfg.tcp_finish:
                logger.info("[IBVS] %s TCP 對準容差 %.1f mm，連續三幀鎖定行程",
                            side, servo_cfg.tcp_align_tol_m * 1000)
            self._servos[side] = ArmGraspServo(side, ArmModel(side), target, intr, (cam.width, cam.height),
                                               servo_cfg, observe_only=cfg.observe_only)
            self._cams[side] = (cam_name, cam)
            self._depth_scale[side] = scale
            # 觸發用指定的瓶子；追蹤時也接受一般的 bottle（近距離看不到標籤時，指定查詢常常認不出來）
            queries[cam_name] = [target.query] if target.query.strip() == "bottle" else [target.query, "bottle"]
            logger.info("[IBVS] %s 手臂啟用：查詢「%s」，s*=(%.0f, %.0f) px、%.1f cm", side, target.query,
                        target.u, target.v, target.depth_m * 100)
        self._grip_holds = {side: GripHold() for side in self._servos}
        auto_select = cfg.auto_dual_arm and not cfg.lock_left and cfg.tray_place and not cfg.observe_only and not cfg.place_once
        self._selected_sides: set[str] | None = set() if auto_select else None
        if cfg.contact_grip:
            for side, servo in self._servos.items():
                kp = getattr(robot, f"{side}_arm").config.position_kp
                hold = ContactGrip(float(kp[7] if isinstance(kp, (list, tuple)) else kp))
                servo.contact_grip = hold
                self._grip_holds[side] = hold
        self._placements: dict[str, Placement] = {}
        self._tray: Tray | None = None
        self._registrations: dict[str, TrayRegistration] = {}
        if cfg.tray_place and not cfg.observe_only and not cfg.place_once:
            self._ego = robot.cameras["ego"]
            self._enable_depth(self._ego)
            self._ego_intr, self._ego_scale = self._intrinsics(self._ego)
            self._start_tray_search()
            self._registrations = {side: TrayRegistration() for side in self._servos}
            queries["ego"] = ["bottle"]
            self._bottle_count = 0
            self._count_history: deque[int] = deque(maxlen=7)
            self._count_frame = -1
            self._count_stamp = -1.
        self._start_detectors(queries)
        self._overrides: dict[str, float] = {}
        self._grip_targets: dict[str, float] = {}
        self._preopening: set[str] = set()
        self._last_sent: dict[str, float] = {}       # 最後一次送出的命令（停住的手臂保持這個姿態）
        self._frozen: dict[str, dict[str, float]] = {}   # freeze_other_arm：停住的手臂 -> 保持的命令

        # 攔截送往機器人的命令：接手中的手臂改用 IBVS 命令
        wrapper = ctx.hardware.robot_wrapper
        self._orig_send = wrapper.send_action
        wrapper.send_action = self._send_controlled_action

    def _hold_side_once(self, side: str, obs: dict[str, float]) -> None:
        """Capture all eight axes once, before ACT can issue its first command."""
        if side in self._held_poses:
            return
        keys = [f"{side}_{name}.pos" for name in (*ARM_JOINTS, "gripper")]
        pose = {key: float(obs[key]) for key in keys}
        if not np.isfinite(list(pose.values())).all():
            raise ValueError(f"Invalid initial {side} arm pose")
        self._held_poses[side] = pose
        logger.info("[IBVS] 固定 %s 七軸與夾爪", side)

    def _send_controlled_action(self, action: dict[str, float]) -> dict[str, float]:
        """Discard policy finger targets even during interpolation and handback."""
        command = {key: value for key, value in action.items() if not key.endswith("_gripper.pos")}
        command.update(self._overrides)
        for place in getattr(self, "_placements", {}).values():
            place.check_transport(command)
            # Final authority through carry, alignment, lowering and controlled release.
            command[f"{place.side}_gripper.pos"] = place.grip
        for pose in self._held_poses.values():
            command.update(pose)
        sent = self._orig_send(command)
        # Joint tracking uses the actuator-side target after the step guard.
        # Keep the controller's finger target independent of driver clipping.
        self._last_sent.update({
            k: float(v if k.endswith("_gripper.pos") else sent.get(k, v))
            for k, v in command.items() if k.endswith(".pos")
        })
        for side, place in getattr(self, "_placements", {}).items():
            key = f"{side}_gripper.pos"
            if place.trace and key in sent:
                place.trace[-1]["grip_sent_deg"] = float(sent[key])
        return sent

    def _read_grip(self, side: str) -> tuple[float, float]:
        arm = getattr(self._robot, f"{side}_arm")
        try:
            state = arm.bus.sync_read_all_states("gripper", require_fresh=True)["gripper"]
            return float(state["position"]), float(state["torque"])
        except (OSError, KeyError, ValueError, RuntimeError):
            return np.nan, np.nan

    def _retain_gripper_targets(self, obs: dict, overrides: dict[str, float], dt: float) -> None:
        """Latch each gripper independently, never using policy or loaded encoder drift."""
        for side in ("left", "right"):
            key = f"{side}_gripper.pos"
            if side in self._held_poses:
                continue
            servo = self._servos.get(side)
            hold = getattr(self, "_grip_holds", {}).get(side)
            if hold is not None and side not in self._placements and servo.phase.value == "done":
                overrides[key] = hold.command(*self._read_grip(side), dt)
            if key in overrides:
                self._preopening.discard(side)
                self._grip_targets[key] = float(overrides[key])
                continue
            if key not in self._grip_targets and key in obs:
                initial = float(obs[key])
                self._grip_targets[key] = initial
                # Only the near-closed reset pose is eligible. A loaded hand
                # must never be opened on restart or after handback.
                if (self.config.preopen and not self.config.observe_only and servo is not None
                        and servo.phase.value == "idle" and initial >= -8.):
                    self._preopening.add(side)
            if side in self._preopening:
                target = servo.cfg.gripper_open_deg
                step = servo.cfg.gripper_speed_deg_s * dt * servo.cfg.speed_scale
                self._grip_targets[key] = max(target, self._grip_targets[key] - step)
                if self._grip_targets[key] <= target:
                    self._preopening.discard(side)
        overrides.update(self._grip_targets)

    def _start_detectors(self, wrist_queries: dict[str, list[str]]) -> None:
        cfg = self.config
        models = {"owlv2": cfg.detector_model, "yoloe": cfg.yoloe_model, "sam3.1": cfg.sam31_model}
        self._detector: AsyncDetector | None = None
        if wrist_queries:
            model = models.get(cfg.detector)
            logger.info("[IBVS] %s 偵測器：%s（%s）", ", ".join(wrist_queries), cfg.detector, model)
            self._detector = AsyncDetector(
                wrist_queries, cfg.detector_threshold, model, cfg.detector_hz, backend=cfg.detector,
            )

    @staticmethod
    def _enable_depth(cam) -> None:
        """啟用腕部 D405 深度，供夾取伺服使用。"""
        if getattr(cam, "use_depth", False) and cam.config.align_depth_to_color:
            return
        cam.disconnect()
        cam.use_depth = True
        cam.config.use_depth = True
        cam.config.align_depth_to_color = True
        cam.connect()

    @staticmethod
    def _intrinsics(cam):
        import pyrealsense2 as rs

        from .servo import Intrinsics

        prof = cam.rs_profile
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
        return Intrinsics(i.fx, i.fy, i.ppx, i.ppy), float(scale)

    def run(self, ctx: RolloutContext) -> None:
        engine = self._require_engine()
        cfg = ctx.runtime.cfg
        robot = ctx.hardware.robot_wrapper
        interpolator = self._require_interpolator()
        timer = CycleTimer(cfg.fps, interpolator.multiplier, records_data=False, report=ctx.runtime.cadence_report)
        dt = 1.0 / (cfg.fps * interpolator.multiplier)

        start = time.perf_counter()
        last_log = 0.0
        recorder = RolloutVideoRecorder(self._run_dir(), cfg.fps)
        self._video_detections = {}
        self._pad_centers: dict[str, dict[int, tuple[float, float]]] = {}
        self._track_trails: dict[str, deque[tuple[int, tuple[int, int]]]] = {}
        self._saved_traces: set[str] = set()
        try:
            engine.resume()
            logger.info("[IBVS] ibvs_assist 控制迴圈開始（%s）", "觀察模式" if self.config.observe_only else "會接手")
            logger.info("[IBVS] ACT %.1f Hz，控制 %.1f Hz，IBVS 速度倍率 %.2f",
                        cfg.fps, cfg.fps * interpolator.multiplier, self.config.ibvs_speed_scale)
            while not ctx.runtime.shutdown_event.is_set():
                timer.tick(new_cycle=interpolator.needs_new_action())
                now = time.perf_counter()
                if cfg.duration > 0 and now - start >= cfg.duration:
                    logger.info("Duration limit reached (%.0fs)", cfg.duration)
                    break

                with timer.section("observe"):
                    obs = robot.get_observation()
                    if self.config.lock_left or (self.config.auto_dual_arm and self._selected_sides is None):
                        self._hold_side_once("left", obs)
                    if self._selected_sides is not None:
                        for side in ("left", "right"):
                            if side not in self._selected_sides:
                                self._hold_side_once(side, obs)
                with timer.section("ibvs"):
                    self._overrides = self._update_servos(obs, now - start, dt, engine, interpolator)
                    if self.config.tray_place and not self.config.observe_only:
                        held_before = set(self._held_poses)
                        self._update_placement(obs, dt, self._overrides)
                        released = held_before.difference(self._held_poses)
                        if released:
                            for side in released:
                                self._soften_handback(side)
                            engine.reset()
                            interpolator.reset()
                    self._retain_gripper_targets(obs, self._overrides, dt)
                annotated = self._annotate_video_frames(obs)
                recorder.submit(now - start, self._camera_frames(obs), annotated)
                with timer.section("process_obs"):
                    obs_processed = self._process_observation_and_notify(ctx.processors, obs)
                if self._handle_warmup(cfg.use_torch_compile, timer):
                    continue

                action_dict = send_next_action(obs_processed, obs, ctx, interpolator, timer)
                if action_dict is None and self._overrides:
                    self._send_controlled_action({})  # ACT 尚無動作時仍送出夾爪和 IBVS 命令
                with timer.section("telemetry"):
                    self._log_telemetry(obs_processed, action_dict, ctx.runtime)
                if self._placement_finished():
                    logger.info("[PLACE] 參與放置的手臂已確認接觸並張開，準備歸位")
                    break
                with timer.section("query"):
                    engine.pump_query(obs_processed)

                if now - last_log > 1.0 and (self._placements or any(s.active for s in self._servos.values())):
                    last_log = now
                    logger.info("[IBVS] " + "  ".join(
                        f"[{side}] {self._control_label(side)} {self._placements[side].status()}"
                        if side in self._placements else servo.status() for side, servo in self._servos.items()))
                timer.wait()
        finally:
            try:
                for side, placement in getattr(self, "_placements", {}).items():
                    self._save_trace(f"{side}_place", placement)
                # A second interrupt may terminate the process before teardown.
                for side, servo in self._servos.items():
                    if servo.active:
                        try:
                            self._save_trace(side, servo)
                            self._saved_traces.add(side)
                        except OSError:
                            logger.exception("[IBVS] %s 紀錄寫入失敗，結束清理時重試", side)
            finally:
                recorder.close()
                logger.info("[IBVS] 結束：" + "  ".join(s.status() for s in self._servos.values()))
                timer.log_run_summary()

    @staticmethod
    def _camera_frames(obs: dict) -> dict[str, np.ndarray | None]:
        return {
            name: None if obs.get(name) is None else np.asarray(obs[name])
            for name in ("ego", "wrist_left", "wrist_right")
        }

    def _placement_finished(self) -> bool:
        """End a single cycle only after measured gripper opening completes release."""
        finish = self.config.place_once or getattr(self.config, "home_after_place", False)
        sides = ("right",) if self._selected_sides is None else self._selected_sides
        return finish and bool(sides) and all(side in self._placements and self._placements[side].phase == "placed" for side in sides)

    def _control_label(self, side: str) -> str:
        if place := getattr(self, "_placements", {}).get(side):
            if getattr(place, "fixed_place", False):
                return "FIXED / " + place.phase.upper()
            if place.phase == "carry":
                return "ACT"
            mode = "PINN" if getattr(place, "body_depth_mode", "rgbd") == "pinn" and place.phase == "align" else "IBVS"
            return mode + " / " + ("PLACE XY" if place.phase == "align" else place.phase.upper())
        if side in self._held_poses:
            return "FROZEN"
        if side in self._frozen:
            return "FROZEN"
        servo = self._servos.get(side)
        if servo is None or not servo.active:
            return "ACT"
        phase = servo.phase.value
        if phase == "servo":
            phase = "TCP" if servo._stroke is not None else "ALIGN"
            if phase == "ALIGN" and getattr(servo, "trace", None) and servo.trace[-1].get("pinn_mode") == "active":
                return "PINN / ALIGN"
        return f"IBVS / {phase.upper()}"

    def _annotate_video_frames(self, obs: dict) -> dict[str, np.ndarray | None]:
        import cv2

        frames = self._camera_frames(obs)
        annotated: dict[str, np.ndarray | None] = {}
        for camera, frame in frames.items():
            if frame is None:
                annotated[camera] = None
                continue
            image = np.array(frame, dtype=np.uint8, copy=True)
            if camera == "ego":
                if tray := getattr(self, "_tray", None):
                    for index, target in enumerate(tray.slots, 1):
                        x, y = tray.project(target)
                        cv2.drawMarker(image, (x, y), (255, 211, 65), cv2.MARKER_CROSS, 18, 2)
                        cv2.putText(image, str(index), (x+10, y-6), cv2.FONT_HERSHEY_SIMPLEX,
                                    .5, (255, 211, 65), 2, cv2.LINE_AA)
                draw_ego_modes(
                    image, self._control_label("left"), self._control_label("right"),
                    pinn_active=bool(self.config.pinn_seed) and not self.config.pinn_shadow,
                )
                annotated[camera] = image
                continue
            side = camera.removeprefix("wrist_")
            servo = self._servos.get(side) if side is not None else None
            detection = self._video_detections.get(side) if side is not None else None
            if detection is not None and detection.rgb is not None:
                for box in detection.boxes:
                    if box.mask is not None and box.mask.shape == image.shape[:2]:
                        image[box.mask] = (
                            0.55 * image[box.mask] + 0.45 * np.array([0, 255, 0])
                        ).astype(np.uint8)
                    x0, y0 = round(box.x0), round(box.y0)
                    x1, y1 = round(box.x1), round(box.y1)
                    cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 0), 2)
                    cv2.putText(
                        image,
                        f"YOLOE {box.score:.2f}",
                        (x0, max(14, y0 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
            phase = servo.phase.value if servo is not None else "no detector"
            if side in self._held_poses:
                phase = "FROZEN"
            trail = None
            if servo is not None and servo.tracked is not None and phase in ("idle", "servo", "close"):
                frame_id, box = servo.tracked
                fresh = detection is not None and frame_id == detection.frame_id
                if fresh and detection.rgb is not None:
                    point = servo.feature(box)
                    u, v = map(round, point)
                    trail = self._track_trails.setdefault(side, deque(maxlen=TRACK_TRAIL_POINTS))
                    if not trail or frame_id != trail[-1][0]:
                        trail.append((frame_id, (u, v)))
                    self._draw_world_up(image, point, servo.projected_world_up(point))
                    cv2.putText(image, "TRACK", (u + 7, v - 7), cv2.FONT_HERSHEY_SIMPLEX,
                                0.4, (255, 0, 0), 1, cv2.LINE_AA)
            if trail is None:
                self._track_trails.pop(side, None)
            live = (phase in ("servo", "close") and servo.camera_range_m is not None
                    and bool(servo.trace) and "camera_range_mm" in servo.trace[-1])
            row = servo.trace[-1] if live and servo.trace else {}
            if row.get("fusion"):
                if "pad_left_px" in row and detection is not None and row["frame"] == detection.frame_id:
                    y = row["pad_row"]
                    for x in (row["pad_left_px"], row["pad_right_px"]):
                        cv2.line(image, (round(x), y - 8), (round(x), y + 8), (255, 150, 50), 2)
            # The wrist camera is fixed to the hand. Keep one center per side
            # across ACT, IBVS, closing, lifting and handback, even without a mask.
            samples = self._pad_centers.setdefault(side, {})
            if (len(samples) < 7 and detection is not None and detection.rgb is not None
                    and detection.frame_id not in samples):
                midpoint = pad_midpoint(detection.rgb)
                if midpoint is not None:
                    samples[detection.frame_id] = midpoint
            if samples:
                x, y = np.median(list(samples.values()), axis=0)
                cv2.drawMarker(image, (round(x), round(y)), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
            if servo is not None and servo.active and servo.pitch_deg is not None:
                distance = f"{servo.camera_range_m * 1000:.0f}" if live else "--"
                angles = f"Pitch {servo.pitch_deg:+.2f} deg"
                if "jaw_error_deg" in row:
                    angles += f" | Jaw err {row['jaw_error_deg']:.2f} deg"
                label = f"D405 {distance} mm"
                if phase == "lift":
                    label = f"Lift {servo._lift_travel * 1000:.1f}/{servo.cfg.lift_m * 1000:.0f} mm"
                elif "tcp_plan_mm" in row:
                    label = f"TCP {row['tcp_done_mm']:.1f}/{row['tcp_plan_mm']:.1f} mm"
                elif row.get("align_only"):
                    label = f"ALIGN {distance} mm"
                if "remaining_mm" in row:
                    label += f" | Axial {row['remaining_mm']:.1f} mm"
                color = (255, 75, 50) if servo.motion_paused else (255, 255, 255)
                # Different stroke widths change glyph spacing in OpenCV 5.
                # Render each line once on a darkened backing.
                font = cv2.FONT_HERSHEY_SIMPLEX
                width = max(cv2.getTextSize(line, font, .48, 1)[0][0] for line in (angles, label))
                panel = image[-46:, :width + 16]
                cv2.addWeighted(panel, .35, np.zeros_like(panel), .65, 0., dst=panel)
                for line, offset in ((angles, 29), (label, 9)):
                    cv2.putText(image, line, (8, image.shape[0] - offset), font, .48, color, 1, cv2.LINE_AA)
            if trail:
                for i, ((_, start), (_, end)) in enumerate(pairwise(trail), 1):
                    red = 100 + 155 * i // (len(trail) - 1)
                    cv2.line(image, start, end, (red, 36, 30), 2, cv2.LINE_AA)
                cv2.circle(image, trail[-1][1], 6, (255, 0, 0), -1, cv2.LINE_AA)
            annotated[camera] = image
        return annotated

    def _update_servos(self, obs: dict, elapsed: float, dt: float, engine, interpolator) -> dict[str, float]:
        if self._detector is None:
            return {}
        if not hasattr(self, "_video_detections"):
            self._video_detections = {}
        overrides: dict[str, float] = {}
        handback = False
        self._tick = getattr(self, "_tick", 0) + 1
        any_active = any(s.active for s in self._servos.values())
        for side, servo in self._servos.items():
            if servo.phase.value == "done" or side in self._held_poses:
                continue
            cam_name, cam = self._cams[side]
            rgb = obs.get(cam_name)
            # 偵測排程：已完成的手臂不再偵測；有手臂接手時，閒置手臂降頻，讓接手的手臂偵測更快
            if any_active and not servo.active:
                want = self._tick % max(self.config.idle_detect_every, 1) == 0
            else:
                want = True
            guard = None
            reg = getattr(self, "_registrations", {}).get(side)
            capture = "缺少腕部影像" if rgb is None else "等待新影格"
            if rgb is not None and want:
                try:
                    color, depth, stamp = cam.read_latest_rgbd(max_age_ms=300)
                except (RuntimeError, TimeoutError) as exc:
                    capture = f"RGB-D 讀取失敗 {exc}"
                else:
                    if stamp > self._last_capture.get(side, -1.0):
                        capture = "已送出 RGB-D"
                        self._last_capture[side] = stamp
                        depth_m = depth.squeeze(-1).astype(np.float32) * self._depth_scale[side]
                        self._detector.submit(cam_name, color, depth_m, captured_at=stamp)
                        if reg is not None and reg.result is None and not servo.playing_stroke:
                            self._calibrate_ego(side, servo, obs, reg, color, depth_m, stamp)
                        if servo.playing_stroke:
                            # Do not wait for YOLO inference to issue timed samples.
                            guard = Detection(cam_name, self._tick, stamp, [], depth_m)
            if reg is not None and reg.result is None:
                if servo.playing_stroke or servo.phase.value in ("close", "lift"):
                    self._report_calibration(side, reg, "unlocked", f"抓取前未完成，最後狀態 {reg.status} {reg.detail}")
                elif want and capture != "已送出 RGB-D":
                    self._report_calibration(side, reg, "no_frame", capture if rgb is None or "失敗" in capture else "未更新影格")
            result = self._detector.latest(cam_name)
            self._video_detections[side] = result
            if elapsed < self.config.min_policy_time_s:
                continue
            was_active = servo.active
            joints = np.array([float(obs[f"{side}_joint_{i}.pos"]) for i in range(1, 8)])
            age = time.perf_counter() - result.t if result is not None else 0.0
            det = result if result is not None and age <= servo.cfg.hold_if_stale_s else None
            if servo.playing_stroke:
                det = guard
                age = time.perf_counter() - self._last_capture.get(side, -1.)
            lifting = servo.phase.value == "lift"
            hold = getattr(self, "_grip_holds", {}).get(side)
            feedback = {}
            if getattr(servo, "at_endpoint", False) is True:
                # Position and torque must refer to the same fresh CAN sample.
                try:
                    bus = getattr(self._robot, f"{side}_arm").bus
                    states = bus.sync_read_all_states(require_fresh=True)
                    angles = np.array([states[name]["position"] for name in ARM_JOINTS], dtype=float)
                    torque = np.array([states[name]["torque"] for name in ARM_JOINTS], dtype=float)
                    if not np.isfinite(np.r_[angles, torque]).all():
                        raise ValueError("invalid endpoint sample")
                    joints = angles
                    feedback["arm_torque"] = torque
                except (OSError, RuntimeError, ValueError, TypeError, KeyError):
                    feedback["arm_torque"] = np.full(7, np.nan)
            if isinstance(hold, ContactGrip) and (lifting or servo.phase.value == "close"):
                feedback["grip_feedback"] = self._read_grip(side)
            cmd = servo.update(joints, float(obs[f"{side}_gripper.pos"]), det, dt, age, **feedback)
            if isinstance(hold, ContactGrip) and not lifting and servo.phase.value == "lift":
                logger.info("[GRIP] %s 目標 %.3f Nm，回授上限 %.3f Nm，命令 %.2f°",
                            side, hold.reference_nm, hold.limit_nm, hold.request)
            if lifting and hold is not None and not isinstance(hold, ContactGrip):
                pos, torque = self._read_grip(side)
                hold.sample(pos, torque)
                servo.trace[-1].update(grip_feedback_deg=pos, grip_nm=torque)
                if servo.phase.value == "done":
                    hold.latch(servo._grip_cmd)
                    logger.info("[IBVS] %s 延續抬升夾持，命令 %.2f°，開度 %s°，馬達扭矩參考 %s Nm",
                                side, hold.target_deg, hold.loaded_deg, hold.reference_nm)
            if not was_active:
                if result is not None and self._logged_frame.get(side) != result.frame_id:
                    self._logged_frame[side] = result.frame_id
                    score = max((b.score for b in result.boxes), default=0.0)
                    if result.rgb is not None and (side not in self._preview or score > self._preview[side][0]):
                        self._preview[side] = (score, result.rgb.copy())
                    message = "[IBVS] %s frame=%d age=%.0fms boxes=%d score=%.2f %s"
                    status = servo.trigger_status if det is not None else "影格過期"
                    args = (side, result.frame_id, age * 1000, len(result.boxes), score, status)
                    if det is not None and not result.boxes:
                        # 空影格只寫入本次 ibvs.log，不送到終端。
                        self._log_handler.handle(logger.makeRecord(logger.name, logging.INFO, __file__, 0,
                                                                   message, args, None))
                    else:
                        logger.info(message, *args)
                    self._idle_report[side] = elapsed
                elif elapsed - self._idle_report.get(side, -1.0) >= 1.0:
                    logger.info("[IBVS] %s 尚無新偵測結果，%s", side, capture)
                    self._idle_report[side] = elapsed
            if cmd:
                overrides.update(cmd)
            if not was_active and servo.active:
                self._save_snapshot(side, rgb, det, "takeover")
            if was_active and not servo.active:
                handback = True
                self._soften_handback(side)
                self._save_snapshot(side, rgb, det, servo.phase.value)
                self._save_trace(side, servo)
        handback |= self._freeze_others(obs, overrides)
        if handback:
            # 交回 ACT：清掉接手前規劃的動作，讓 ACT 從目前姿態重新推論
            engine.reset()
            interpolator.reset()
        return overrides

    def _report_calibration(self, side: str, reg: TrayRegistration, status: str, detail: str) -> None:
        """Report each cause immediately and throttle repeats independently."""
        if status == "unlocked" and status in reg.reported:
            return
        now = time.perf_counter()
        if now - reg.reported.get(status, -np.inf) >= 1.:
            logger.info("[EGO] %s 世界座標標定 %s | %s", side, status, detail)
            reg.reported[status] = now

    def _calibrate_ego(
        self, side: str, servo, obs: dict, reg: TrayRegistration,
        color: np.ndarray, depth_m: np.ndarray, stamp: float,
    ) -> None:
        age = time.perf_counter() - stamp
        if self._tray is None:
            reg.status, reg.detail = "waiting_tray", str(self._tray_info.get("tray_status", "searching"))
        elif not 0 <= age <= .080:
            reg.status, reg.detail = "stale", f"腕部影格延遲 {age*1000:.1f} ms，需 ≤80 ms"
        elif servo.phase.value not in ("idle", "servo"):
            return
        else:
            q = servo.model.deg_to_q([obs[f"{side}_{name}.pos"] for name in ARM_JOINTS])
            r, p = servo.model.fk(q)
            tray = self._tray
            reg.observe(stamp, tray_mask(color), depth_m, servo.intr,
                        r @ servo.target.r_tcp_cam, p + r @ servo.target.cam_p_tcp,
                        np.array([tray.intersect(c, 0.) for c in tray.corners]),
                        tray.basis, tray.up)
            if reg.result is not None:
                calibration = reg.result
                logger.info("[EGO] %s 托盤標定完成，五幀最大偏差 %.2f mm",
                            side, calibration.spread_m * 1000)
                path = os.path.join(self._run_dir(), f"{side}_ego_to_world.json")
                with open(path, "w", encoding="utf-8") as out:
                    json.dump(dict(rotation=calibration.rotation.tolist(),
                                   translation_m=calibration.translation.tolist(),
                                   spread_m=calibration.spread_m), out, indent=2)
        self._tray_info[f"{side}_calibration"] = reg.status
        if reg.result is None:
            self._report_calibration(side, reg, reg.status, reg.detail)

    def _start_tray_search(self) -> None:
        self._tray_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tray")
        self._tray_job: Future[tuple[Tray | None, dict]] | None = None
        self._tray_candidate: Tray | None = None
        self._tray_hits = 0
        self._tray_stamp = -1.
        self._tray_info = {"tray_status": "searching"}
        self._tray_log_time = -np.inf

    def _fit_tray(self, rgb: np.ndarray, depth: np.ndarray) -> tuple[Tray | None, dict]:
        info = {}
        tray = Tray.locate(rgb, depth, self._ego_intr, diagnostics=info)
        return tray, info

    def _search_tray(self, rgb: np.ndarray | None, depth: np.ndarray | None, stamp: float,
                     read_error: str) -> None:
        """Consume only completed fits and submit at most one fresh frame at a time."""
        now = time.perf_counter()
        if self._tray_job is not None and self._tray_job.done():
            try:
                candidate, info = self._tray_job.result()
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                candidate, info = None, {"tray_status": "fit_error", "tray_error": str(exc)}
            self._tray_job = None
            if now - self._tray_stamp > .12:
                candidate, info = None, {"tray_status": "stale_fit"}
            if candidate is None:
                self._tray_hits = 0
            else:
                previous = self._tray_candidate
                if previous is not None:
                    drift = max(np.linalg.norm(candidate.targets[k] - previous.targets[k])
                                for k in candidate.targets)
                    info["tray_drift_mm"] = round(float(drift * 1000), 2)
                    if drift >= .008:
                        self._tray_hits = 0
                        info["tray_status"] = "unstable"
                self._tray_hits += 1
            self._tray_candidate = candidate
            self._tray_info = info
        if read_error:
            self._tray_hits = 0
            self._tray_candidate = None
            self._tray_info = {"tray_status": read_error}
        elif self._tray_hits >= 5:
            self._tray = self._tray_candidate
            self._tray_info["tray_status"] = "locked"
            logger.info("[EGO] 托盤平面已鎖定")
        elif self._tray_job is None and stamp > self._tray_stamp:
            self._tray_stamp = stamp
            self._tray_job = self._tray_worker.submit(self._fit_tray, rgb.copy(), depth)
        if self._tray is None and now - self._tray_log_time >= 1.:
            logger.info("[EGO] 托盤定位 %d/5 %s", self._tray_hits, self._tray_info)
            self._tray_log_time = now

    def _count_bottles(self, rgb: np.ndarray | None, stamp: float) -> None:
        """Freeze a pre-grasp count from distinct EGO detector frames."""
        waiting = self._selected_sides is not None and len(self._selected_sides) < len(self._servos)
        if (self._bottle_count and not waiting) or self._placements or self._detector is None:
            return
        if any(servo.phase.value in ("close", "lift", "done") for servo in self._servos.values()):
            return
        if rgb is not None and stamp > self._count_stamp:
            self._detector.submit("ego", rgb, None, captured_at=stamp)
            self._count_stamp = stamp
        result = self._detector.latest("ego")
        if result is None or result.frame_id <= self._count_frame:
            return
        self._count_frame = result.frame_id
        bottles = [box for box in result.boxes if box.label == 0 and box.score >= .35 and box.size[1] >= 40]
        count = len(bottles)
        self._count_history.append(count)
        if waiting:
            middle = result.image_hw[1] / 2
            visible = frozenset("left" if box.center[0] < middle else "right" for box in bottles)
            self._side_history.append(visible)
            # Once moving, only add an arm for a confirmed pair. A single bottle
            # crossing the image midpoint must never activate a second arm.
            if (visible and visible.issubset(self._servos) and self._side_history.count(visible) >= 5
                    and self._selected_sides < visible):
                for side in visible - self._selected_sides:
                    self._held_poses.pop(side, None)
                self._selected_sides.update(visible)
                if len(visible) == 2:
                    self._bottle_count = max(2, self._bottle_count, int(np.median(self._count_history)))
                logger.info("[EGO] 依瓶子位置啟用手臂：%s", ", ".join(sorted(visible)))
        if not self._bottle_count and count and self._count_history.count(count) >= 5:
            self._bottle_count = count
            logger.info("[EGO] 抓取前確認 %d 瓶", count)

    def _update_placement(self, obs: dict, dt: float, overrides: dict[str, float]) -> None:
        """Acquire the empty tray early and use fresh motor states only after lift."""
        fixed = getattr(self.config, "place_once", False)
        for side, servo in self._servos.items():
            if side not in self._placements and servo.phase.value == "done":
                reg = getattr(self, "_registrations", {}).get(side)
                if reg is not None and reg.result is None:
                    logger.warning("[EGO] %s 獨立標定未完成 (%s)，沿用視覺定位", side, reg.status)
                width = servo._stroke.width_mm if servo._stroke else 60.
                self._placements[side] = Placement(side, servo.model, servo._lift_start[2],
                                                    width / 2000, time.perf_counter(),
                                                    grip_target=servo._grip_cmd, fixed_place=fixed,
                                                    grasp_offset_tcp=getattr(servo, "grasp_offset_tcp", None),
                                                    calibration=reg.result if reg is not None else None,
                                                    hold=getattr(self, "_grip_holds", {}).get(side),
                                                    pinn=servo.pinn, pinn_shadow=servo.cfg.pinn_shadow)
        if fixed:
            if not self._placements:
                return
            rgb, depth, stamp = None, None, -1.
            detection, read_error, use_masks = None, "", False
        else:
            if (self._tray is not None and not self._placements and self._tray.slots
                    and (self._selected_sides is None or self._selected_sides == self._servos.keys())):
                return
            rgb, depth, stamp = None, None, -1.
            read_error = ""
            try:
                rgb, raw, stamp = self._ego.read_latest_rgbd(max_age_ms=120)
            except TimeoutError:
                read_error = "stale_rgbd"
            except (RuntimeError, OSError):
                read_error = "rgbd_unavailable"
            else:
                if rgb is None or raw is None or raw.shape not in (rgb.shape[:2], (*rgb.shape[:2], 1)):
                    read_error = "rgbd_shape"
                elif not 0 <= time.perf_counter() - stamp <= .12:
                    read_error = "stale_rgbd"
                else:
                    depth = raw.reshape(rgb.shape[:2]).astype(np.float32) * self._ego_scale
            if read_error:
                rgb, depth, stamp = None, None, -1.
            if self._tray is None:
                self._search_tray(rgb, depth, stamp, read_error)
            if hasattr(self, "_bottle_count"):
                self._count_bottles(rgb, stamp)
                if self._tray is not None and self._bottle_count and len(self._tray.slots) != self._bottle_count:
                    self._tray.plan_slots(self._bottle_count)
                    pixels = [self._tray.project(v) for v in self._tray.slots]
                    self._tray_info.update(bottle_count=self._bottle_count, slot_pixels=str(pixels))
                    logger.info("[EGO] %d 瓶，放置點 %s", self._bottle_count, pixels)
            use_masks = getattr(self.config, "detector", "") == "yoloe"
            detection = None
            if use_masks and any(side != "right" and p.phase in ("carry", "align")
                                 for side, p in self._placements.items()):
                if rgb is not None and stamp > self._count_stamp:
                    self._detector.submit("ego", rgb, depth, captured_at=stamp)
                    self._count_stamp = stamp
                detection = self._detector.latest("ego")
        for side, place in self._placements.items():
            if place.phase == "placed":
                overrides.update(place.command())
                continue
            previous_phase = place.phase
            keys = [f"{side}_{name}.pos" for name in ARM_JOINTS]
            last = place.model.deg_to_q([self._last_sent.get(k, obs[k]) for k in keys])
            if place.q_cmd is None:
                place.q_cmd = last.copy()
            try:
                arm = getattr(self._robot, f"{side}_arm")
                states = arm.bus.sync_read_all_states(require_fresh=True)
                degrees = np.array([states[name]["position"] for name in ARM_JOINTS])
                torque = np.array([states[name]["torque"] for name in ARM_JOINTS])
                gripper = states["gripper"]
                grip = float(gripper["position"])
                grip_nm = float(gripper.get("torque", np.nan))
                if not np.isfinite(np.r_[degrees, torque, grip]).all():
                    raise ValueError("invalid feedback")
                q = place.model.deg_to_q(degrees)
                load = motor_load(place.model, q, torque)
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                if place.reason != "MOTOR":
                    logger.warning("[IBVS] %s 馬達回授無效，暫停放置：%s", side, exc)
                if place.hold is not None and place.phase != "release":
                    place.grip = place.hold.command(np.nan, np.nan, dt)
                overrides.update(place.pause("MOTOR"))
                continue
            count = None if fixed else getattr(self, "_bottle_count", None)
            unavailable = count == 0 or (count == 1 and side != next(iter(self._placements)))
            overrides.update(place.update(time.perf_counter(), dt*self.config.ibvs_speed_scale,
                                           q, grip, load, None if unavailable else self._tray, rgb, depth, stamp, last,
                                           grip_torque=grip_nm, use_masks=use_masks and side != "right",
                                           use_tip=not fixed and side == "right", detection=detection))
            if unavailable and not place.carry_blocked:
                overrides.update(place.pause("EGO COUNT" if count == 0 else "TRAY OCCUPIED"))
            place.trace[-1].update({} if fixed else self._tray_info, tray_hits=0 if fixed else self._tray_hits, ego_error=read_error,
                                   reason=place.reason, grip_cmd_deg=place.grip, grip_nm=grip_nm,
                                   grip_temp_mos=gripper.get("temp_mos"), grip_temp_rotor=gripper.get("temp_rotor"),
                                   **{f"j{i}_nm": round(float(v),4) for i,v in enumerate(torque,1)})
            if previous_phase != place.phase:
                detail = place.reason
                if previous_phase == "carry":
                    target = "接近 +1" if place.trace[-1].get("near_slot_one") else "位於托盤上方"
                    detail = f"瓶心連續三幀{target}，{self._control_label(side)}"
                elif place.trace[-1].get("release_trigger") == "encoder_35mm":
                    detail = "編碼器確認下降 35 mm，開始鬆爪"
                elif place.phase == "release":
                    detail = f"馬達確認接觸，卸載 {place.contact.drop:.2f} N"
                elif place.phase == "placed":
                    detail = f"編碼器確認已張開，實測 {grip:.2f}°，命令 {place.grip:.2f}°"
                logger.info("[IBVS] %s 放置 %s -> %s %s | %s",
                            side, previous_phase, place.phase, detail, place.status())

    def _freeze_others(self, obs: dict, overrides: dict[str, float]) -> bool:
        """freeze_other_arm：有手臂在 IBVS 時，其他手臂保持最後一次命令的姿態（含夾爪）。
        回傳 True = 這一拍解除停住（要清掉 ACT 的動作佇列，從目前姿態重新推論）。"""
        active = {side for side, s in self._servos.items() if s.active}
        if self.config.freeze_other_arm and active and self._selected_sides != {"left", "right"}:
            for side in ("left", "right"):
                if side in active:
                    self._frozen.pop(side, None)       # 停住的手臂自己觸發了 IBVS：改由 IBVS 控制
                    continue
                if f"{side}_joint_1.pos" not in obs:
                    continue
                if side not in self._frozen:
                    hold = {k: v for k, v in self._last_sent.items() if k.startswith(f"{side}_")}
                    if not hold:                       # 還沒送過命令：用目前的實際角度
                        hold = {k: float(v) for k, v in obs.items() if k.startswith(f"{side}_") and k.endswith(".pos")}
                    self._frozen[side] = hold
                    logger.info("[IBVS] %s 停住（%s 正在 IBVS 夾取），保持目前姿態", side, "、".join(sorted(active)))
                for key, value in self._frozen[side].items():
                    overrides.setdefault(key, value)
            return False
        if not self._frozen:
            return False
        for side in list(self._frozen):
            logger.info("[IBVS] %s 恢復 ACT", side)
            self._soften_handback(side)               # 停住期間 ACT 想去的姿態可能差很多：同樣漸進限速
        self._frozen.clear()
        return True

    def _soften_handback(self, side: str) -> None:
        """交回 ACT：這支手臂的 step_guard 暫時更嚴格，避免 ACT 第一拍大跳動。"""
        if self.config.handback_ramp_s <= 0:
            return
        guard = getattr(getattr(self, "_robot", None), "_step_guard", None)
        if guard is None:
            logger.warning("[IBVS] %s 交回 ACT：沒有 step_guard（不是用 rollout_home.py 啟動，或 OPENARM_STEP_GUARD=0），"
                           "無法限速", side)
            return
        guard.soften(f"{side}_", self.config.handback_ramp_s, self.config.handback_start_step_deg)

    def _attach_log_file(self) -> None:
        """整次 rollout 的 log（含所有 [IBVS] 訊息）另存一份到 runs/<時間>/ibvs.log。"""
        self._log_handler = logging.FileHandler(os.path.join(self._run_dir(), "ibvs.log"), encoding="utf-8")
        self._log_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        candidate_log.addHandler(self._log_handler)
        logging.getLogger().addHandler(self._log_handler)
        if logging.getLogger().level > logging.INFO or logging.getLogger().level == logging.NOTSET:
            logging.getLogger().setLevel(logging.INFO)
        logger.info("[IBVS] 本次 log：%s", os.path.join(self._run_dir(), "ibvs.log"))

    def _run_dir(self) -> str:
        if not hasattr(self, "_run_path"):
            self._run_path = os.path.join(GRASP_DIR, "runs", time.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(self._run_path, exist_ok=True)
        return self._run_path

    def _save_snapshot(self, side: str, rgb, det, tag: str) -> None:
        """接手與完成時存下腕部影像，只畫夾爪在追蹤的那一個框（鎖定的瓶子）。"""
        if tag == "takeover" and det is not None and det.rgb is not None:
            rgb = det.rgb
        if rgb is None:
            return
        try:
            import cv2

            img = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
            servo = self._servos[side]
            tracked = servo.tracked
            if det is not None and tracked is not None and tracked[0] == det.frame_id:
                b = tracked[1]
                if b.mask is not None and b.mask.shape == img.shape[:2]:      # YOLOE-seg：瓶子像素塗綠
                    img[b.mask] = (0.5 * img[b.mask] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
                cv2.rectangle(img, (int(b.x0), int(b.y0)), (int(b.x1), int(b.y1)), (0, 255, 0), 2)
                cv2.putText(img, f"{b.score:.2f}", (int(b.x0) + 2, int(b.y0) + 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 255, 0), 1)
                if tag == "takeover":
                    point = servo.feature(b)
                    self._draw_world_up(img, point, servo.projected_world_up(point), bgr=True)
                    self._draw_red_point(img, *point, "TRACK")
            else:
                cv2.putText(img, "locked bottle not detected in this frame", (6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 0, 255), 1)
            cv2.putText(img, f"{side} {tag} {servo.reason}", (6, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (0, 0, 255), 1)
            path = os.path.join(self._run_dir(), f"{side}_{tag}.png")
            cv2.imwrite(path, img)
            logger.info("[IBVS] 影像已存：%s", path)
        except Exception:  # noqa: BLE001
            logger.exception("[IBVS] 存影像失敗")

    @staticmethod
    def _draw_world_up(
        image: np.ndarray, point: np.ndarray, direction: np.ndarray | None, *, bgr: bool = False
    ) -> None:
        import cv2

        if direction is None:
            return
        h, w = image.shape[:2]
        delta = direction * (0.32 * h)
        start, end = (tuple(np.rint(p).astype(int)) for p in (point - delta, point + delta))
        visible, start, end = cv2.clipLine((3, 3, w - 6, h - 6), start, end)
        if not visible:
            return
        color = (255, 255, 0) if bgr else (0, 255, 255)
        cv2.line(image, start, end, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.line(image, start, end, color, 1, cv2.LINE_AA)

    @staticmethod
    def _draw_red_point(img: np.ndarray, u: float, v: float, label: str) -> None:
        import cv2

        h, w = img.shape[:2]
        x, y = round(u), round(v)
        if not (0 <= x < w and 0 <= y < h):
            return
        radius = 4
        cv2.circle(img, (x, y), radius + 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), radius, (0, 0, 255), -1, cv2.LINE_AA)
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0][0]
        text_y = max(12, y - 9)
        origin = (max(0, min(x + 8, w - width - 2)), text_y)
        cv2.putText(img, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

    def _save_trace(self, side: str, servo) -> None:
        if not servo.trace:
            return
        import csv

        keys = []
        for r in servo.trace:                        # 依出現順序收集欄位（偵測失敗時部分欄位會缺少）
            keys += [k for k in r if k not in keys]
        path = os.path.join(self._run_dir(), f"{side}_trace.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(servo.trace)
        logger.info("[IBVS] 接手紀錄已存：%s（%d 筆偵測）", path, len(servo.trace))

    def return_to_initial_position(self, hw: HardwareContext, duration_s: float = 3., fps: int = 50) -> bool:
        arrived = super().return_to_initial_position(hw, duration_s, fps)
        robot = hw.robot_wrapper.inner
        if not arrived or not getattr(robot, "_grasp_returning", False):
            return arrived
        for side, place in self._placements.items():
            if place.phase == "placed" and not self._close_at_home(hw, side, place, fps):
                return False
        return True

    def _close_at_home(self, hw: HardwareContext, side: str, place: Placement, fps: int) -> bool:
        robot = hw.robot_wrapper.inner
        home = hw.initial_position
        key = f"{side}_gripper.pos"
        cfg = self._servos[side].cfg
        target = cfg.gripper_closed_deg
        try:
            goals = np.array([home[f"{side}_{name}.pos"] for name in ARM_JOINTS])
            request = place.grip
            for _ in range(3 * fps):
                states = getattr(robot, f"{side}_arm").bus.sync_read_all_states(require_fresh=True)
                joints = np.array([states[name]["position"] for name in ARM_JOINTS])
                position = float(states["gripper"]["position"])
                torque = float(states["gripper"]["torque"])
                if not np.isfinite(np.r_[goals, joints, position, torque]).all():
                    raise ValueError("無有效馬達回授")
                if np.max(abs(joints - goals)) <= 5.:
                    if position >= target - 2.:
                        logger.info("[HOME] %s 夾爪合爪完成，實測 %.2f°", side, position)
                        return True
                    if abs(torque) >= 1.5:
                        logger.warning("[HOME] %s 夾爪扭矩 %.2f Nm，停止合爪，實測 %.2f°", side, torque, position)
                        robot._grasp_return_limits[key] = position
                        hw.robot_wrapper.send_action({**home, key: position})
                        return False
                    if request == place.grip:
                        logger.info("[HOME] %s 手臂編碼器確認歸位，開始合爪", side)
                    request = min(target, request + cfg.gripper_speed_deg_s / fps, position + 3.)
                    robot._grasp_return_limits[key] = request
                hw.robot_wrapper.send_action({**home, key: request})
                time.sleep(1 / fps)
            logger.warning("[HOME] %s 歸位後合爪未完成，最後實測開度 %.2f°", side, position)
        except (KeyError, OSError, RuntimeError, ValueError) as exc:
            logger.warning("[HOME] %s 歸位後合爪中止：%s", side, exc)
        return False

    def teardown(self, ctx: RolloutContext) -> None:
        if hasattr(self, "_tray_worker"):
            self._tray_worker.shutdown(wait=True, cancel_futures=True)
        if hasattr(self, "_orig_send"):
            ctx.hardware.robot_wrapper.send_action = self._orig_send
            robot = ctx.hardware.robot_wrapper.inner
            robot._grasp_return_limits = {}
            for side, hold in getattr(self, "_grip_holds", {}).items():
                place = getattr(self, "_placements", {}).get(side)
                if place is not None and place.phase in ("release", "placed"):
                    robot._grasp_return_limits[f"{side}_gripper.pos"] = place.grip
                    continue
                if isinstance(hold, ContactGrip) and hold.request is not None and not hold.slipping:
                    robot._grasp_return_limits[f"{side}_gripper.pos"] = hold.request
            robot._grasp_returning = True
        if getattr(self, "_detector", None) is not None:
            self._detector.stop()
        for side, servo in getattr(self, "_servos", {}).items():
            if servo.phase.value == "idle" and side in self._preview:
                try:
                    import cv2

                    path = os.path.join(self._run_dir(), f"{side}_idle.png")
                    cv2.imwrite(path, cv2.cvtColor(self._preview[side][1], cv2.COLOR_RGB2BGR))
                except Exception:
                    logger.exception("[IBVS] 無法儲存 %s 待機影像", side)
            if servo.active and side not in getattr(self, "_saved_traces", set()):
                self._save_trace(side, servo)
        try:
            super().teardown(ctx)
        finally:
            if getattr(self, "_log_handler", None) is not None:
                candidate_log.removeHandler(self._log_handler)
                logging.getLogger().removeHandler(self._log_handler)
                self._log_handler.close()
