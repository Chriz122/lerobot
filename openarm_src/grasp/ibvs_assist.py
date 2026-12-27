"""
ibvs_assist：腕部 IBVS 夾取並交回 ACT 搬運與放置。

以 lerobot-rollout 的第三方策略註冊（--strategy.type=ibvs_assist）。
import 本模組即完成註冊；rollout_home.py 會自動 import。

每支手臂各自判斷接手條件：
- 另一支手臂照常吃 ACT 的命令；接手的手臂命令被 IBVS 覆寫。
- 每次 rollout 每支手臂只接手一次，夾取完成或中止後交回 ACT。
- 交回時重置 ACT 的動作佇列，讓它從目前姿態重新規劃。

以夾爪幾何和腕部 RGB-D 做免示教 XYZ 伺服。
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

import numpy as np

from lerobot.rollout.configs import RolloutStrategyConfig
from lerobot.rollout.context import RolloutContext
from lerobot.rollout.strategies.base import BaseStrategy
from lerobot.rollout.strategies.core import send_next_action
from lerobot.utils.cycle_timer import CycleTimer

from .detector import DEFAULT_MODEL, DEFAULT_SAM31_MODEL, DEFAULT_YOLOE_MODEL, AsyncDetector
from .video_recording import RolloutVideoRecorder

logger = logging.getLogger(__name__)

GRASP_DIR = os.path.dirname(os.path.abspath(__file__))


@RolloutStrategyConfig.register_subclass("ibvs_assist")
@dataclass
class IbvsAssistStrategyConfig(RolloutStrategyConfig):
    """--strategy.type=ibvs_assist 的參數（皆為 --strategy.<name>）。"""

    arms: str = "left,right"
    pregrasp_m: float = 0.10           # 夾爪中心到瓶軸的預抓距離
    handeye_left: str = ""
    handeye_right: str = ""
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
    lift_m: float = 0.05                # 交回 ACT 前往上抬多少（夾到後、中止時都會抬）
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
        if not 0 < cfg.ibvs_speed_scale <= 1:
            raise ValueError("ibvs_speed_scale must be in (0, 1].")
        super().setup(ctx)
        self._attach_log_file()
        robot = ctx.hardware.robot_wrapper.inner
        self._robot = robot
        self._servos: dict[str, ArmGraspServo] = {}
        self._abort_saved: set[str] = set()   # 已存過中止影像的手臂
        self._cams = {}
        self._depth_scale = {}
        self._last_capture: dict[str, float] = {}
        self._logged_frame: dict[str, int] = {}
        self._idle_report: dict[str, float] = {}
        self._preview: dict[str, tuple[float, np.ndarray]] = {}
        queries = {}
        for side in [s.strip() for s in cfg.arms.split(",") if s.strip()]:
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
            logger.info("[IBVS] %s 免示教 XYZ，預抓距離 %.0f mm，手眼外參 %s",
                        side, cfg.pregrasp_m * 1000, calibration or "名義安裝值")
            servo_cfg = ServoConfig(trigger_score=cfg.trigger_score, trigger_frames=cfg.trigger_frames,
                                    trigger_max_depth_m=cfg.trigger_max_depth_m, gain=cfg.gain,
                                    max_speed_m_s=cfg.max_speed_m_s, lift_m=cfg.lift_m,
                                    speed_scale=cfg.ibvs_speed_scale,
                                    trigger_max_px_from_target=cfg.trigger_max_px,
                                    track_gate_m=cfg.track_gate_m)
            self._servos[side] = ArmGraspServo(side, ArmModel(side), target, intr, (cam.width, cam.height),
                                               servo_cfg, observe_only=cfg.observe_only)
            self._cams[side] = (cam_name, cam)
            self._depth_scale[side] = scale
            # 觸發用指定的瓶子；追蹤時也接受一般的 bottle（近距離看不到標籤時，指定查詢常常認不出來）
            queries[cam_name] = [target.query] if target.query.strip() == "bottle" else [target.query, "bottle"]
            logger.info("[IBVS] %s 手臂啟用：查詢「%s」，s*=(%.0f, %.0f) px、%.1f cm", side, target.query,
                        target.u, target.v, target.depth_m * 100)
        self._start_detectors(queries)
        self._overrides: dict[str, float] = {}
        self._last_sent: dict[str, float] = {}       # 最後一次送出的命令（停住的手臂保持這個姿態）
        self._frozen: dict[str, dict[str, float]] = {}   # freeze_other_arm：停住的手臂 -> 保持的命令

        # 攔截送往機器人的命令：接手中的手臂改用 IBVS 命令
        wrapper = ctx.hardware.robot_wrapper
        orig_send = wrapper.send_action

        def send_with_overrides(action):
            if self._overrides:
                action = {**action, **self._overrides}
            self._last_sent.update({k: float(v) for k, v in action.items() if k.endswith(".pos")})
            return orig_send(action)

        wrapper.send_action = send_with_overrides
        self._orig_send = orig_send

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
                with timer.section("ibvs"):
                    self._overrides = self._update_servos(obs, now - start, dt, engine, interpolator)
                annotated = self._annotate_video_frames(obs)
                recorder.submit(now - start, self._camera_frames(obs), annotated)
                with timer.section("process_obs"):
                    obs_processed = self._process_observation_and_notify(ctx.processors, obs)
                if self._handle_warmup(cfg.use_torch_compile, timer):
                    continue

                action_dict = send_next_action(obs_processed, obs, ctx, interpolator, timer)
                if action_dict is None and self._overrides:
                    self._orig_send(dict(self._overrides))     # ACT 還沒有動作時，接手的手臂照樣前進
                with timer.section("telemetry"):
                    self._log_telemetry(obs_processed, action_dict, ctx.runtime)
                with timer.section("query"):
                    engine.pump_query(obs_processed)

                if now - last_log > 1.0 and any(s.active for s in self._servos.values()):
                    last_log = now
                    logger.info("[IBVS] " + "  ".join(s.status() for s in self._servos.values()))
                timer.wait()
        finally:
            try:
                recorder.close()
            finally:
                logger.info("[IBVS] 結束：" + "  ".join(s.status() for s in self._servos.values()))
                timer.log_run_summary()

    @staticmethod
    def _camera_frames(obs: dict) -> dict[str, np.ndarray | None]:
        return {
            name: None if obs.get(name) is None else np.asarray(obs[name])
            for name in ("ego", "wrist_left", "wrist_right")
        }

    def _annotate_video_frames(self, obs: dict) -> dict[str, np.ndarray | None]:
        import cv2

        frames = self._camera_frames(obs)
        annotated: dict[str, np.ndarray | None] = {}
        for camera, frame in frames.items():
            if frame is None:
                annotated[camera] = None
                continue
            image = np.array(frame, dtype=np.uint8, copy=True)
            side = camera.removeprefix("wrist_") if camera != "ego" else None
            servo = self._servos.get(side) if side is not None else None
            detection = self._video_detections.get(side) if side is not None else None
            if servo is not None:
                target_x, target_y = round(servo.u_star), round(servo.v_star)
                cv2.drawMarker(image, (target_x, target_y), (255, 255, 0), cv2.MARKER_CROSS, 14, 2)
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
                if servo is not None and servo.tracked is not None:
                    frame_id, box = servo.tracked
                    if frame_id == detection.frame_id:
                        u, v = servo.feature(box)
                        cv2.circle(image, (round(u), round(v)), 6, (255, 0, 0), -1, cv2.LINE_AA)
                        cv2.putText(
                            image,
                            "TRACK",
                            (round(u) + 7, round(v) - 7),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (255, 0, 0),
                            1,
                            cv2.LINE_AA,
                        )
            phase = servo.phase.value if servo is not None else "no detector"
            cv2.putText(
                image,
                f"{camera} | {phase}",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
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
            if servo.phase.value in ("done", "aborted"):
                continue
            cam_name, cam = self._cams[side]
            rgb = obs.get(cam_name)
            # 偵測排程：已完成 / 中止的手臂不再偵測；有手臂接手時，閒置手臂降頻，讓接手的手臂偵測更快
            if any_active and not servo.active:
                want = self._tick % max(self.config.idle_detect_every, 1) == 0
            else:
                want = True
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
            result = self._detector.latest(cam_name)
            self._video_detections[side] = result
            if elapsed < self.config.min_policy_time_s:
                continue
            was_active = servo.active
            joints = np.array([float(obs[f"{side}_joint_{i}.pos"]) for i in range(1, 8)])
            age = time.perf_counter() - result.t if result is not None else 0.0
            det = result if result is not None and age <= servo.cfg.hold_if_stale_s else None
            cmd = servo.update(joints, float(obs[f"{side}_gripper.pos"]), det, dt)
            if not was_active:
                if result is not None and self._logged_frame.get(side) != result.frame_id:
                    self._logged_frame[side] = result.frame_id
                    score = max((b.score for b in result.boxes), default=0.0)
                    if result.rgb is not None and (side not in self._preview or score > self._preview[side][0]):
                        self._preview[side] = (score, result.rgb.copy())
                    logger.info("[IBVS] %s frame=%d age=%.0fms boxes=%d score=%.2f %s", side, result.frame_id,
                                age * 1000, len(result.boxes), score, servo.trigger_status if det else "影格過期")
                    self._idle_report[side] = elapsed
                elif elapsed - self._idle_report.get(side, -1.0) >= 1.0:
                    logger.info("[IBVS] %s 尚無新偵測結果，%s", side, capture)
                    self._idle_report[side] = elapsed
            if cmd:
                overrides.update(cmd)
            if not was_active and servo.active:
                self._save_snapshot(side, rgb, det, "takeover")
            if servo.aborting and side not in self._abort_saved:
                self._abort_saved.add(side)              # 中止當下的影像（抬高之前），看得出為什麼跟丟
                self._save_snapshot(side, rgb, det, "aborted")
            if was_active and not servo.active:
                handback = True
                self._soften_handback(side)
                if not (servo.phase.value == "aborted" and side in self._abort_saved):
                    self._save_snapshot(side, rgb, det, servo.phase.value)
                self._save_trace(side, servo)
        handback |= self._freeze_others(obs, overrides)
        if handback:
            # 交回 ACT：清掉接手前規劃的動作，讓 ACT 從目前姿態重新推論
            engine.reset()
            interpolator.reset()
        return overrides

    def _freeze_others(self, obs: dict, overrides: dict[str, float]) -> bool:
        """freeze_other_arm：有手臂在 IBVS 時，其他手臂保持最後一次命令的姿態（含夾爪）。
        回傳 True = 這一拍解除停住（要清掉 ACT 的動作佇列，從目前姿態重新推論）。"""
        active = {side for side, s in self._servos.items() if s.active}
        if self.config.freeze_other_arm and active:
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
        """接手、中止、完成時存下腕部影像，只畫夾爪在追蹤的那一個框（鎖定的瓶子）。"""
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
                    self._draw_red_point(img, *servo.feature(b), "BOTTLE")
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

    def teardown(self, ctx: RolloutContext) -> None:
        if hasattr(self, "_orig_send"):
            ctx.hardware.robot_wrapper.send_action = self._orig_send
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
            if servo.active:                       # 被中斷時也把接手紀錄存下來
                self._save_trace(side, servo)
        try:
            super().teardown(ctx)
        finally:
            if getattr(self, "_log_handler", None) is not None:
                logging.getLogger().removeHandler(self._log_handler)
                self._log_handler.close()
