"""Bottle grasping with wrist RGB-D feedback and a guarded horizontal approach."""
from __future__ import annotations

import enum
import json
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .detector import Box, Detection, box_depth_m, mask_centroid
from .fusion import BottleFusion, Estimate, finger_view
from .kinematics import ARM_JOINTS, ArmModel, rpy_to_matrix
from .pinn import Stable13

if TYPE_CHECKING:
    from .placement import ContactGrip

logger = logging.getLogger(__name__)
candidate_log = logging.getLogger(__name__ + ".candidates")
candidate_log.propagate = False


class Phase(enum.Enum):
    IDLE = "idle"
    SERVO = "servo"
    CLOSE = "close"
    LIFT = "lift"
    DONE = "done"


ACTIVE = {Phase.SERVO, Phase.CLOSE, Phase.LIFT}


@dataclass
class ServoConfig:
    trigger_score: float = 0.25
    trigger_frames: int = 3
    trigger_max_depth_m: float = 0.35
    trigger_max_error_m: float = 0.08          # 接手當下誤差超過這麼大就不接手（多半是太近、框被切到，量測不可信）
    trigger_max_px_from_target: float = 120.0  # 觸發時框中心離 s* 最多幾 px（避免選到別支手臂的瓶子）
    track_score: float = 0.10                  # 追蹤（有位置門檻）時的分數門檻；近距離看不到標籤時分數常只有 0.1 多
    # 鎖定單一瓶子：接手時記下瓶子在基座座標的位置（瓶子不動），之後只接受瓶子點離鎖定位置（水平）這麼近的框，
    # 其他框（別支瓶子、只框到一部分的雜框）一律不看，不會一幀一幀「跳」到別的東西上。
    track_gate_m: float = 0.04
    lock_filter: float = 0.2                   # 每次對上時鎖定位置往新量測靠近的比例（修正手眼 / 深度誤差）
    gain: float = 1.5                          # 1/s
    max_speed_m_s: float = 0.04
    speed_scale: float = 1.0
    tol_m: float = 0.003
    pinn_seed: int = 0
    pinn_shadow: bool = True
    bottle_fusion: bool = False
    tcp_finish: bool = False
    tcp_precompute: bool = True
    settle_detections: int = 3
    hold_if_stale_s: float = 0.3               # 這麼久沒有新偵測就停住
    max_lag_deg: float = 6.0                   # 命令角與實際角差距上限
    forward_speed_m_s: float = 0.02
    lift_m: float = 0.05                       # 夾取後交回 ACT 前的抬升距離
    lift_speed_m_s: float = 0.02
    reach_tol_deg: float = 1.0                 # 視覺對準後等實際關節角到位才閉合
    gripper_open_deg: float = -55.0
    gripper_closed_deg: float = 0.0
    gripper_open_deg_per_mm: float = 0.85
    gripper_clearance_mm: float = 6.0
    gripper_open_tol_deg: float = 3.0
    gripper_speed_deg_s: float = 60.0
    close_hold_s: float = 1.0

    @property
    def tcp_align_tol_m(self) -> float:
        """Pre-stroke alignment only. Preserve tracking and post-stroke tolerances."""
        return 0.0025 if self.pinn_seed and not self.pinn_shadow else self.tol_m


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    def backproject(self, u: float, v: float, z: float) -> np.ndarray:
        return np.array([(u - self.cx) / self.fx * z, (v - self.cy) / self.fy * z, z])


EDGE_PX = 4
AXIS_TOL_DEG = 1.0
JOINT6 = ARM_JOINTS.index("joint_6")
JOINT6_SPEED_DEG_S = 30.0
JOINT7 = ARM_JOINTS.index("joint_7")
JOINT7_SPEED_DEG_S = 12.0
WRIST_TRIM_LIMIT_DEG = 2.0
WRIST_TRIM_SPEED_DEG_S = 1.5
WRIST_SETTLE_S = 0.30
# Horizontal optical-origin to bottle surface reserve, including housing and uncertainty.
CAMERA_RESERVE_M = 0.040
D405_ALIGNMENT_MIN_M = 0.070
TCP_HANDOFF_M = 0.077
TCP_STROKE_MAX_M = 0.040
TCP_CLOSE_TOL_M = 0.003
TCP_TRIM_CROSS_TOL_M = 0.0025
TCP_CLOSE_AXIS_MAX_DEG = 2.0
TCP_CLOSE_JOINT_MAX_DEG = {0: 2.5, JOINT6: 2.0}
TCP_RECOVERY_MAX_M = 0.006
TCP_RECOVERY_SPEED_M_S = 0.004
TURN_CLEARANCE_M = 0.070
CONTINUOUS_TURN_CLEARANCE_M = 0.080
PITCH_NUDGE_MIN_RANGE_M = 0.060
PITCH_NUDGE_LIMIT_DEG = 0.8
MAX_TRACK_AGE_S = 0.12
WORLD_UP = np.array([0.0, 0.0, 1.0])
# 真機 TCP 座標：x = 夾爪上方（側向夾取時朝上）、y = 兩指張開方向、z = 接近軸。
# 腕部相機裝在夾爪上方、往下傾約 35°：影像往右 = TCP +y、影像往下 ≈ TCP -x，光軸 = 接近軸往 -x 傾 35°。
# 注意第三個值 90°：相機 x 軸（影像往右）是 TCP y，不是 TCP x（TCP x 朝上，舊的 -35 0 0 會把左右當成前後）。
NOMINAL_HANDEYE_RPY = (-35.0, 0.0, 90.0)
NOMINAL_CAM_P_TCP = (0.04, 0.0, -0.08)


@dataclass(frozen=True)
class TcpStroke:
    """Fixed straight approach from the last aligned pose, expressed in base coordinates."""

    start: np.ndarray
    axis: np.ndarray
    travel: float
    width_mm: float
    command_start: np.ndarray
    bottle_center: np.ndarray | None = None


@dataclass
class TcpPlan:
    """Uniform time samples of the nominal joint trajectory, before load trim."""

    joints: np.ndarray
    duration: float
    trim: np.ndarray
    elapsed: float = 0.0
    settle_start: float | None = None
    trim_start_remaining: float | None = None
    extra_m: float = 0.0
    trim_samples: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=5))
    trim_reference: np.ndarray | None = None
    trim_progress: deque[float] = field(default_factory=lambda: deque(maxlen=3))


@dataclass
class GeometricTarget:
    """Pregrasp point on the finger centerline, with camera pose relative to the pinch center."""
    u: float
    v: float
    depth_m: float
    image_wh: tuple[int, int]
    r_tcp_cam: np.ndarray
    cam_p_tcp: np.ndarray
    pregrasp_m: float
    query: str
    require_mask: bool

    @property
    def pregrasp_vector(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.pregrasp_m])

    @classmethod
    def from_camera(cls, intr: Intrinsics, image_wh: tuple[int, int], query: str, distance: float,
                    require_mask: bool, calibration: str = "") -> GeometricTarget:
        rotation = rpy_to_matrix(NOMINAL_HANDEYE_RPY)
        origin = np.array(NOMINAL_CAM_P_TCP)
        if calibration:
            with open(calibration, encoding="utf-8") as file:
                data = json.load(file)
            rotation = np.asarray(data["r_tcp_cam"], dtype=float)
            origin = np.asarray(data["cam_p_tcp"], dtype=float)
        if (rotation.shape != (3, 3) or origin.shape != (3,) or not np.isfinite(origin).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rotation), 1.0)):
            raise ValueError("Expected a rigid camera-to-gripper transform.")
        if not 0 < distance <= 0.15:
            raise ValueError("pregrasp_m must be in (0, 0.15].")
        x, y, z = rotation.T @ (np.array([0, 0, distance]) - origin)
        if z <= 0:
            raise ValueError("Pregrasp point is behind the camera.")
        u, v = intr.cx + intr.fx * x / z, intr.cy + intr.fy * y / z
        if not (0 <= u < image_wh[0] and 0 <= v < image_wh[1]):
            raise ValueError("Pregrasp point is outside the wrist image.")
        return cls(u, v, z, image_wh, rotation, origin, distance, query, require_mask)


def bottle_in_tcp(intr: Intrinsics, r_tcp_cam: np.ndarray, cam_p_tcp: np.ndarray, u: float, v: float,
                  z: float) -> np.ndarray:
    """影像點 + 深度 -> TCP 座標的 3D 點。"""
    return r_tcp_cam @ intr.backproject(u, v, z) + cam_p_tcp


class ArmGraspServo:
    def __init__(self, side: str, model: ArmModel, target: GeometricTarget, intr: Intrinsics,
                 image_wh: tuple[int, int], cfg: ServoConfig, observe_only: bool = False):
        self.side = side
        self.model = model
        self.target = target
        self.intr = intr
        self.cfg = cfg
        self.pinn = Stable13(cfg.pinn_seed) if cfg.pinn_seed else None
        if self.pinn is not None:
            logger.info("[PINN] %s Stable13 seed=%d mode=%s", side, cfg.pinn_seed, "shadow" if cfg.pinn_shadow else "active")
        self.fusion = BottleFusion() if cfg.bottle_fusion else None
        self.observe_only = observe_only
        sx, sy = image_wh[0] / target.image_wh[0], image_wh[1] / target.image_wh[1]
        self.u_star, self.v_star = target.u * sx, target.v * sy
        self._q_obs: np.ndarray | None = None
        self.image_w, self.image_h = image_wh
        self.trigger_status = "等待偵測"
        self.phase = Phase.IDLE
        self.reason = ""
        self._streak = 0
        self._last_det_id = -1
        self._lock_w: np.ndarray | None = None       # 鎖定的瓶子點（基座座標，m）
        self.tracked: tuple[int, Box] | None = None  # (frame_id, 框)：目前追蹤的那一個框（存圖用）
        self._edge_recovering = False
        self._bottle_width_mm: float | None = None
        self._last_good_t = 0.0
        self.waiting_for_track = False
        self.motion_paused = False
        self._frozen_at_measurement = False
        self._lag_target: np.ndarray | None = None
        self._previous_cmd: tuple[np.ndarray, float, float, float] | None = None
        self._last_center_xy: np.ndarray | None = None
        self._pending_center_xy: np.ndarray | None = None
        self._pending_center_t = -np.inf
        self._height_samples: deque[float] = deque(maxlen=5)
        self._height_goal: float | None = None
        self._advance_anchor: np.ndarray | None = None
        self._stroke: TcpStroke | None = None
        self._plan: TcpPlan | None = None
        self._close_lag_samples: deque[np.ndarray] = deque(maxlen=3)
        self._level_budget_deg = 0.0
        self._closed_at: float | None = None
        self._aligned: deque[np.ndarray] = deque(maxlen=3)
        self._aligning = False
        self._settled = 0
        self._q_cmd: np.ndarray | None = None
        self.contact_grip: ContactGrip | None = None
        self._grip_cmd = 0.0
        self._observed_grip = 0.0
        self._lift_travel = 0.0
        self._last_err: float | None = None
        self.pitch_deg: float | None = None
        self.camera_range_m: float | None = None
        self._leveling = False
        self._waiting_for_wrist = False
        self._sag_since: float | None = None
        self._refining_sag = False
        self._pitch_nudge_deg = 0.0
        self._pitch_trim_deg = 0.0
        self._jaw_trim_deg = 0.0
        self._jaw_wait_s = 0.0
        self._pitch_wait_s = 0.0
        self._pitch_stable = 0
        self._arm_torque: np.ndarray | None = None
        self._clock = 0.0          # 狀態機時間：每次 update 前進 dt（控制週期），與牆鐘無關
        self.trace: list[dict] = []   # 接手期間每次偵測的紀錄（診斷用，由策略寫成 CSV）
        self._last_log = -1e9

    @property
    def active(self) -> bool:
        return self.phase in ACTIVE

    @property
    def playing_stroke(self) -> bool:
        return self._plan is not None and self.phase in (Phase.SERVO, Phase.CLOSE) and not self._reached

    @property
    def at_endpoint(self) -> bool:
        return self.playing_stroke and self._plan.elapsed >= self._plan.duration

    @property
    def _close_tol_m(self) -> float:
        return TCP_CLOSE_TOL_M if self._plan is not None else self.cfg.tol_m

    def status(self) -> str:
        err = f" 誤差 {self._last_err * 1000:.2f}mm" if self._last_err is not None else ""
        reason = "WAIT TRACK 等待重新偵測瓶子" if self.waiting_for_track and not self.motion_paused else self.reason
        status = f"[{self.side}] {self.phase.value}{err} {reason}".rstrip()
        row = self.trace[-1] if self.trace else {}
        if "joint1_lag_deg" in row:
            lags = " ".join(f"J{i}={row[f'joint{i}_lag_deg']:+.3f}°" for i in range(1, len(ARM_JOINTS) + 1))
            status = f"{status} | 跟隨誤差 {lags}"
        return status

    def update(
        self, obs_deg: np.ndarray, grip_deg: float, det: Detection | None, dt: float, frame_age_s: float = 0.0,
        *, grip_feedback: tuple[float, float] = (np.nan, np.nan), arm_torque: np.ndarray | None = None,
    ) -> dict | None:
        """每個控制週期呼叫。回傳此手臂要覆寫的命令 {joint_1..7, gripper: deg}；None 表示交給 ACT。"""
        self._arm_torque = arm_torque
        self._clock += dt
        dt *= self.cfg.speed_scale
        now = self._clock
        if self.active and not 0 <= frame_age_s <= MAX_TRACK_AGE_S:
            det = None
            if self._plan is None and (self.phase == Phase.SERVO or (self.phase == Phase.CLOSE and not self._reached)):
                self._wait_for_track(now)
        new_det = det is not None and det.frame_id > self._last_det_id
        if new_det:
            self._last_det_id = det.frame_id

        if self.phase == Phase.IDLE:
            self._q_obs = self.model.deg_to_q(obs_deg)
            nxt = self._check_trigger(det) if new_det else None
            if nxt is not None:
                if self.observe_only:
                    logger.info("[IBVS] %s 觀察模式：達到接手條件（%s，不接手）", self.side, nxt.value)
                    self._streak = 0
                    return None
                self._enter(nxt, now, obs_deg, grip_deg)
                logger.info("[IBVS] %s 看到瓶子，接手伺服", self.side)
                return self._command()
            return None
        if not self.active:
            return None

        q_obs = self.model.deg_to_q(obs_deg)
        self._q_obs = q_obs
        self._observed_grip = grip_deg
        rotation, position = self.model.fk(q_obs)
        self.pitch_deg = approach_pitch_deg(rotation)
        self._previous_cmd = (self._q_cmd.copy(), self._grip_cmd, self._jaw_trim_deg, self._pitch_trim_deg)
        motor_target = self._motor_target()
        # A rejected command must not pass the lag check merely because we froze at the encoder pose.
        reference = self._lag_target if self._lag_target is not None else motor_target
        if np.max(np.abs(np.degrees(reference - q_obs))) > self.cfg.max_lag_deg:
            self._lag_target = reference
            self._pause_motion("關節落後過大", measured=True)
            return self._command()
        if self.motion_paused and not new_det:
            return self._command()
        if self._lag_target is not None:
            if self.playing_stroke:
                # Resume only when the encoders are back at the interrupted sample.
                nominal = self._lag_target - self._plan.trim
                if np.max(np.abs(np.degrees(nominal - q_obs))) > self.cfg.reach_tol_deg:
                    self._pause_motion("TCP 等待關節回到暫停位置", measured=True)
                    return self._command()
                self._q_cmd = nominal
                self._jaw_trim_deg = float(np.degrees(self._plan.trim[JOINT6]))
                self._pitch_trim_deg = float(np.degrees(self._plan.trim[JOINT7]))
            else:
                self._q_cmd = q_obs.copy()
            self._lag_target = None
            self._previous_cmd = (self._q_cmd.copy(), self._grip_cmd, self._jaw_trim_deg, self._pitch_trim_deg)
        if self.motion_paused:
            self.motion_paused = False
            self.reason = ""

        if self.phase == Phase.SERVO or (self.phase == Phase.CLOSE and not self._reached):
            if self._waiting_for_wrist and not rotation[2, 0] > 0:
                self._pause_motion("腕部朝向異常", measured=True)
                return self._command()
            if self._plan is not None:
                if new_det:
                    self._last_good_t = now - frame_age_s
                if now - self._last_good_t > MAX_TRACK_AGE_S or not 0 <= frame_age_s <= MAX_TRACK_AGE_S:
                    self._pause_motion("D405 障礙物影格過期")
                else:
                    self._tcp_step(det if new_det else None, now, dt, rotation, position)
            else:
                self._servo_step(det if new_det else None, now, dt)
        elif self.contact_grip is not None and self.phase in (Phase.CLOSE, Phase.LIFT):
            hold = self.contact_grip
            pos, torque = grip_feedback
            self._grip_cmd = hold.close(self._grip_cmd, pos, torque, dt)
            self.reason = hold.reason
            if self.phase == Phase.LIFT and hold.ready:
                self._lift_step(position, dt, now)
            else:
                self.trace.append(dict(t=round(now, 3), phase=self.phase.value, pitch_deg=round(self.pitch_deg, 3)))
                if not hold.ready:
                    self._closed_at = None
                elif self._closed_at is None:
                    self._closed_at = now
                elif now - self._closed_at >= self.cfg.close_hold_s:
                    logger.info("[GRIP] %s 扭矩 %.3f Nm 達標，開始抬升 %.0f mm",
                                self.side, abs(torque), self.cfg.lift_m * 1000)
                    hold.begin_lift(pos)
                    self._enter(Phase.LIFT, now)
            self.trace[-1].update(grip_feedback_deg=pos, grip_nm=torque, grip_ref_nm=hold.reference_nm,
                                  grip_contact_nm=hold.contact_nm, grip_limit_nm=hold.limit_nm,
                                  grip_close_limit_deg=hold.target_deg, grip_state=hold.reason,
                                  grip_cmd_deg=self._grip_cmd)
            if self.phase == Phase.DONE:
                return None
        elif self.phase == Phase.CLOSE:
            self._grip_cmd = min(self._grip_cmd + self.cfg.gripper_speed_deg_s * dt, self.cfg.gripper_closed_deg)
            self.trace.append(dict(t=round(now, 3), phase=self.phase.value, pitch_deg=round(self.pitch_deg, 3)))
            if self._stroke is not None:
                # Send the fully closed target before starting the hold timer.
                if self._grip_cmd < self.cfg.gripper_closed_deg:
                    self._closed_at = None
                elif self._closed_at is None:
                    self._closed_at = now
                elif now - self._closed_at >= self.cfg.close_hold_s:
                    self._enter(Phase.LIFT, now)
            elif self._grip_cmd >= self.cfg.gripper_closed_deg and now - self._close_t0 > self.cfg.close_hold_s + 1.0:
                self._enter(Phase.LIFT, now)
        elif self.phase == Phase.LIFT:
            self._lift_step(position, dt, now)
            if self.phase == Phase.DONE:
                logger.info("[IBVS] %s 夾取並抬高 %.1f mm 完成，交回 ACT 搬運", self.side, self._lift_travel * 1000)
                return None
        return self._command() if self.active else None

    # ------------------------------------------------------------------ 內部
    def _enter(self, phase: Phase, now: float, obs_deg: np.ndarray | None = None, grip_deg: float | None = None):
        self.phase = phase
        self._reached = False
        if phase == Phase.LIFT:
            self._lift_grip = self._observed_grip
            self._r_ref, self._lift_command_start = self.model.fk(self._q_cmd)
            grasp_r, self._lift_start = self.model.fk(self._q_obs)
            self.grasp_offset_tcp = None
            center = getattr(self._stroke, "bottle_center", None)
            if center is not None:
                offset = center[:2] - self._lift_start[:2]
                if np.linalg.norm(offset) <= .010:
                    self.grasp_offset_tcp = grasp_r.T @ np.r_[offset, 0.]
            self._last_err = None
            self.reason = ""
            logger.info("[IBVS] %s 閉爪保持完成，沿世界 +Z 抬升 %.0f mm", self.side, self.cfg.lift_m * 1000)
        if obs_deg is not None:
            self._q_cmd = self.model.deg_to_q(obs_deg)
            self._r_ref, self._takeover_position = self.model.fk(self._q_cmd)
            self._height_samples.clear()
            self._height_goal = None
            self._grip_cmd = float(grip_deg)
            self._last_good_t = now
            self._settled = 0

    def _pause_motion(
        self, reason: str, *, measured: bool = False, keep_jaw: bool = False, keep_pitch: bool = False
    ) -> None:
        """Reject this command without handing control to ACT. Recheck on fresh feedback."""
        # A subsequent lag/orientation fault overrides a compensated range pause.
        release_trim = (not keep_jaw and self._jaw_trim_deg != 0) or (not keep_pitch and self._pitch_trim_deg != 0)
        new_lag = self._lag_target is not None and not self.motion_paused
        if measured and (not self._frozen_at_measurement or release_trim or new_lag):
            self._frozen_at_measurement = True
            previous = self._q_cmd
            self._q_cmd = self._q_obs.copy()
            self._grip_cmd = self._observed_grip
            if keep_jaw:
                self._q_cmd[JOINT6] = previous[JOINT6]
            else:
                self._jaw_trim_deg = 0.0
            if keep_pitch:
                self._q_cmd[JOINT7] = previous[JOINT7]
            else:
                self._pitch_trim_deg = 0.0
        elif self._previous_cmd is not None:
            self._q_cmd, self._grip_cmd, self._jaw_trim_deg, self._pitch_trim_deg = self._previous_cmd
        self.motion_paused = True
        if self._plan is not None:
            self._plan.settle_start = None
        self._close_lag_samples.clear()
        self._aligned.clear()
        self._sag_since = None
        self.reason = reason
        self._settled = self._pitch_stable = 0
        self._jaw_wait_s = self._pitch_wait_s = 0.0
        if self.phase == Phase.CLOSE and not self._reached:
            self._enter(Phase.SERVO, self._clock)
        stamp = round(self._clock, 3)
        if not self.trace or self.trace[-1]["t"] != stamp:
            self.trace.append(dict(t=stamp, phase=self.phase.value, pitch_deg=self.pitch_deg))
        self.trace[-1].update(motion_wait=1, forward_mm_s=0.0, reason=reason)

    def _pause_for_clearance(self, reason: str) -> None:
        """Stop advancing without unloading an already settled, compensated wrist."""
        # A motor target includes the offset needed to support the wrist. Replacing
        # it with the encoder reading on every range trip can ratchet the hand down.
        settled = np.abs(np.degrees(self._q_cmd - self._q_obs)) <= self.cfg.reach_tol_deg
        approaching = self._stroke is not None or self._advance_anchor is not None
        keep_jaw = approaching and not self._leveling and self._jaw_trim_deg != 0 and settled[JOINT6]
        keep_pitch = approaching and not self._leveling and self._pitch_trim_deg != 0 and settled[JOINT7]
        if self._plan is not None:
            # Freeze playback at the last issued sample, retaining the load offsets.
            self._pause_motion(reason)
            keep_jaw = self._jaw_trim_deg != 0
            keep_pitch = self._pitch_trim_deg != 0
        else:
            self._pause_motion(reason, measured=True, keep_jaw=keep_jaw, keep_pitch=keep_pitch)
        self.trace[-1].update(range_keep_trim=int(keep_jaw or keep_pitch),
                              range_keep_j6=int(keep_jaw), range_keep_j7=int(keep_pitch))

    def _check_range(self, det: Detection, pixel: np.ndarray, depth: float) -> bool:
        """Estimate horizontal distance from camera to the visible upright bottle surface."""
        rotation, _ = self.model.fk(self._q_obs)
        ray = rotation @ self.target.r_tcp_cam @ self.intr.backproject(*pixel, depth)
        self.camera_range_m = float(np.linalg.norm(ray[:2]))
        if not self._check_foreground(det.depth_m):
            return False
        reserve = CAMERA_RESERVE_M + self.cfg.max_speed_m_s * MAX_TRACK_AGE_S
        if not self.camera_range_m > reserve:
            self._pause_for_clearance(f"D405 距離不足，瓶面水平距離 {self.camera_range_m * 1000:.1f} mm")
            return False
        return True

    def _check_foreground(self, z: np.ndarray) -> bool:
        """Raw near pixels remain an independent veto, never a target for the TCP stroke."""
        speed = self.cfg.max_speed_m_s
        reserve = CAMERA_RESERVE_M + speed * MAX_TRACK_AGE_S
        near = (z > 0) & (z < reserve)
        count = np.count_nonzero(near)
        if count >= 5:
            if self._stroke is not None and self.camera_range_m <= D405_ALIGNMENT_MIN_M:
                # No reflected pixels at image borders. A coherent return still
                # stops on the first frame, even inside the tracked bottle mask.
                density = cv2.boxFilter(near.astype(np.uint8), -1, (5, 5), normalize=False,
                                        borderType=cv2.BORDER_CONSTANT)
                peak = int(density.max())
                self.trace[-1].update(near_pixels=int(count), near_peak_5x5=peak)
                if peak < 5:
                    self.trace[-1]["near_scattered"] = 1
                    return True
            self._pause_for_clearance(f"D405 近距離障礙物（深度低於 {reserve * 1000:.1f} mm）")
            y, x = np.unravel_index(np.argmin(np.where(near, z, np.inf)), z.shape)
            self.trace[-1].update(near_pixels=int(count), near_min_mm=round(float(z[y, x]) * 1000, 1),
                                  near_u=int(x), near_v=int(y))
            return False
        return True

    @staticmethod
    def _wrist_trim(trim: float, wait_s: float, remaining: float, correction: float, dt: float) -> tuple[float, float]:
        """Compensate a small persistent encoder offset only after the nominal slew finishes (degrees)."""
        if abs(remaining) >= 0.15 or abs(correction) >= 3.0:
            return trim, 0.0
        wait_s += dt
        if wait_s >= WRIST_SETTLE_S:
            rate = np.clip(2 * correction, -WRIST_TRIM_SPEED_DEG_S, WRIST_TRIM_SPEED_DEG_S)
            trim = float(np.clip(trim + rate * dt, -WRIST_TRIM_LIMIT_DEG, WRIST_TRIM_LIMIT_DEG))
        return trim, wait_s

    @property
    def _turn_clearance_m(self) -> float:
        # Continuous feedback keeps tracking inside the precomputed TCP handoff range.
        return TURN_CLEARANCE_M if self.cfg.tcp_finish else CONTINUOUS_TURN_CLEARANCE_M

    def _level_wrist(self, dt: float) -> bool:
        """Adjust wrist orientation alongside the visual height and lateral corrections."""
        rotation, _ = self.model.fk(self._q_obs)
        out_of_spec = max(gripper_vertical_axis_error_deg(rotation), abs(self.pitch_deg)) >= AXIS_TOL_DEG - 1e-9
        if out_of_spec:
            self._leveling = True
        if not self._leveling:
            return True
        near = self.camera_range_m < self._turn_clearance_m
        if near and out_of_spec:
            self._pause_motion(f"D405 距瓶面不足 {self._turn_clearance_m * 1000:g} mm，禁止大幅轉腕")
            return False

        # TCP planning starts from the encoders. A loaded motor's nominal
        # command can remain tilted even after both measured axes settle.
        pitch_ready = abs(self.pitch_deg) < AXIS_TOL_DEG - 1e-9
        jaws_ready = near or (self.cfg.tcp_finish and not out_of_spec) or self._level_jaws(self._q_obs, dt)
        if self.motion_paused:
            return False
        if not self.cfg.tcp_finish:
            # Continuous visual control still refines trim against its nominal pose.
            refining = (not near and 0 < abs(self._pitch_trim_deg) < WRIST_TRIM_LIMIT_DEG
                        and abs(self.pitch_deg) > 0.35)
            nominal_pitch = approach_pitch_deg(self.model.fk(self._q_cmd)[0])
            pitch_ready = pitch_ready and not refining and abs(nominal_pitch) < AXIS_TOL_DEG - 1e-9
        if pitch_ready:
            if not jaws_ready:
                self._pitch_stable = 0
                self._pitch_wait_s = 0.0
                return False
            self._pitch_stable += 1
            if self._pitch_stable < self.cfg.settle_detections:
                return False
            self._r_ref, _ = self.model.fk(self._q_cmd)
            self._leveling = False
            self._pitch_wait_s = 0.0
            self._pitch_stable = 0
            self.reason = ""
            logger.info("[IBVS] %s joint7 仰角 %.2f°，補償 %+.2f°，調平完成",
                        self.side, self.pitch_deg, self._pitch_trim_deg)
            return True
        self._pitch_stable = 0
        if near:
            self._pause_motion(f"D405 距瓶面不足 {self._turn_clearance_m * 1000:g} mm，禁止大幅轉腕")
            return False

        # Mirrored wrists rotate in opposite directions about local TCP Y.
        pitch_sign = self.model.jacobian_local(self._q_obs)[4, JOINT7]
        goal = self._q_obs.copy()
        goal[JOINT7] -= pitch_sign * np.arctan2(rotation[2, 2], rotation[2, 0])
        degrees = self.model.q_to_deg(goal)
        if not self.model.lower_deg[JOINT7] <= degrees[JOINT7] <= self.model.upper_deg[JOINT7]:
            self._pause_motion("joint7 限位內無法調平")
            return False
        if abs(approach_pitch_deg(self.model.fk(goal)[0])) >= AXIS_TOL_DEG:
            self._pause_motion("joint7 預測仰角不符")
            return False
        # A constant load can leave the encoder short of the commanded angle.
        # Integrate only after reaching the nominal command, never during the initial slew.
        remaining = np.degrees(goal[JOINT7] - self._q_cmd[JOINT7])
        before = self._pitch_trim_deg
        self._pitch_trim_deg, self._pitch_wait_s = self._wrist_trim(
            before, self._pitch_wait_s, remaining, -pitch_sign * self.pitch_deg, dt
        )
        self.reason = f"joint7 調平中（仰角 {self.pitch_deg:.2f}°，補償 {self._pitch_trim_deg:+.2f}°）"
        # The nominal pose drives FK, IK and arrival checks. Only motor output gets the trim.
        step = max(0.0, JOINT7_SPEED_DEG_S * dt - abs(self._pitch_trim_deg - before))
        self._q_cmd[JOINT7] += np.deg2rad(np.clip(remaining, -step, step))
        return False

    def _level_jaws(self, q_obs: np.ndarray, dt: float) -> bool:
        """Adjust only joint 6 until the measured closing axis is less than 1° from horizontal."""
        actual_rotation, _ = self.model.fk(q_obs)
        error_deg = gripper_vertical_axis_error_deg(actual_rotation)
        refining = 0 < abs(self._jaw_trim_deg) < WRIST_TRIM_LIMIT_DEG and error_deg > 0.35
        if error_deg < AXIS_TOL_DEG - 1e-9 and not refining:
            self._jaw_wait_s = 0.0
            return True

        # Joint 6 is perpendicular to TCP Y on OpenArm. After a joint increment d,
        # the vertical component of TCP Y is a*cos(d) + b*sin(d).
        axis = self.model.jacobian_local(q_obs)[3:, JOINT6]
        up = actual_rotation.T @ WORLD_UP
        a = up[1]
        b = up @ np.cross(axis, [0.0, 1.0, 0.0])
        delta = (np.arctan2(-a, b) + np.pi / 2) % np.pi - np.pi / 2
        goal = q_obs.copy()
        goal[JOINT6] += delta
        limited = self.model.clip_deg(self.model.q_to_deg(goal))
        goal[JOINT6] = self.model.deg_to_q(limited)[JOINT6]
        predicted, _ = self.model.fk(goal)
        if not gripper_vertical_axis_error_deg(predicted) < AXIS_TOL_DEG - 1e-9:
            self._pause_motion(f"joint6 限位內無法對準（誤差 {error_deg:.2f}°）")
            return False

        remaining = np.degrees(goal[JOINT6] - self._q_cmd[JOINT6])
        before = self._jaw_trim_deg
        self._jaw_trim_deg, self._jaw_wait_s = self._wrist_trim(
            before, self._jaw_wait_s, remaining, np.degrees(delta), dt
        )
        self.reason = f"joint6 對準中（誤差 {error_deg:.2f}°，補償 {self._jaw_trim_deg:+.2f}°）"
        step = max(0.0, JOINT6_SPEED_DEG_S * dt - abs(self._jaw_trim_deg - before))
        self._q_cmd[JOINT6] += np.deg2rad(np.clip(remaining, -step, step))
        return False

    def _candidates(
        self, det: Detection, min_score: float, specific_only: bool = False,
        reasons: list[str] | None = None, decisions: dict[int, str] | None = None,
    ) -> list[tuple[Box, float]]:
        out = []
        for b in det.boxes:
            if b.score < min_score:
                reason = f"分數低 {b.score:.2f}"
            elif specific_only and b.label != 0:
                reason = "非指定類別"
            elif det.depth_m is None or det.depth_m.shape != (self.image_h, self.image_w):
                reason = "缺少對齊深度"
            elif b.mask is None and self.target.require_mask:
                reason = "缺少遮罩"
            elif b.mask is not None and (b.mask.shape != det.depth_m.shape or not b.mask.any()):
                reason = "遮罩無效"
            elif b.x0 <= EDGE_PX or b.x1 >= self.image_w - 1 - EDGE_PX:
                reason = "瓶身左側裁切" if b.x0 <= EDGE_PX else "瓶身右側裁切"
            else:
                z = box_depth_m(det, b, center=self.feature(b))
                if z is not None and (not self.cfg.tcp_finish or z > D405_ALIGNMENT_MIN_M + 1e-9):
                    out.append((b, z))
                    continue
                reason = "瓶身深度不足" if z is None else "對準深度須大於 70 mm"
            if decisions is not None:
                decisions[id(b)] = reason
            if reasons is not None:
                reasons.append(reason)
        return out

    def _log_candidates(self, det: Detection, decisions: dict[int, str]) -> str:
        detail = " | ".join(f"#{i} {decisions[id(b)]} ({b.score:.2f})"
                            for i, b in enumerate(det.boxes)) or "無候選框"
        candidate_log.info("[%s] %s frame=%d %s", self.side, self.phase.value, det.frame_id, detail)
        return detail

    def _recover_left_edge(
        self, det: Detection, rotation: np.ndarray, position: np.ndarray, dt: float, now: float, rec: dict
    ) -> bool:
        """Turn around the optical center using only the locked bottle's visible silhouette."""
        if self._lock_w is None or det.depth_m is None or det.depth_m.shape != (self.image_h, self.image_w):
            return False
        r_cam = self.target.r_tcp_cam
        point = r_cam.T @ (rotation.T @ (self._lock_w - position) - self.target.cam_p_tcp)
        if not np.isfinite(point).all() or point[2] <= D405_ALIGNMENT_MIN_M:
            return False
        focal = np.array([self.intr.fx, self.intr.fy])
        center = np.array([self.intr.cx, self.intr.cy])
        expected = center + focal * point[:2] / point[2]
        matches = [b for b in det.boxes if b.score >= self.cfg.track_score and b.mask is not None
                   and b.mask.shape == det.depth_m.shape and b.mask.any()
                   and b.x0 - EDGE_PX <= expected[0] <= b.x1 + EDGE_PX
                   and b.y0 - EDGE_PX <= expected[1] <= b.y1 + EDGE_PX]
        if len(matches) != 1:
            return False
        box = matches[0]
        clipped = box.x0 <= EDGE_PX
        if (not self._edge_recovering and not clipped) or box.x1 >= self.image_w - 1 - EDGE_PX:
            return False
        pixel = self.feature(box)
        error = (pixel - center) / focal
        if not clipped and max(abs(error)) <= .10:
            self._edge_recovering = False
            return False
        self._edge_recovering = True
        self._wait_for_track(now)
        self.tracked = (det.frame_id, box)
        rec.update(edge_recenter=1, u=round(pixel[0], 1), v=round(pixel[1], 1),
                   align_streak=0, forward_mm_s=0.)
        if not np.any(np.isfinite(det.depth_m) & (det.depth_m > .03)):
            self.reason = "EDGE WAIT DEPTH"
            rec["reason"] = self.reason
            return True
        depth = box_depth_m(det, box, center=pixel)
        if depth is None:
            if not self._check_foreground(det.depth_m):
                return True
        elif not self._check_range(det, pixel, depth):
            return True
        elif min(depth, self.camera_range_m) <= D405_ALIGNMENT_MIN_M:
            self._pause_for_clearance("貼邊恢復深度不足 70 mm")
            return True
        # Camera-local pitch/yaw turn the optical axis toward the contour.
        # Offset the TCP translation to keep the camera center stationary.
        omega = r_cam @ np.array([-error[1], error[0], 0.])
        omega *= min(1., np.deg2rad(8.) / max(np.linalg.norm(omega), 1e-9)) * dt
        twist = np.r_[-np.cross(omega, self.target.cam_p_tcp), omega]
        dq = self.model.tcp_twist_to_dq(self._q_obs, twist)
        dq *= min(1., np.deg2rad(12.) * dt / max(np.max(abs(dq)), 1e-9))
        motor = self.model.q_to_deg(self._motor_target() + dq)
        if not np.isfinite(motor).all() or np.any(motor != self.model.clip_deg(motor)):
            self._pause_motion("貼邊恢復關節限位")
            return True
        self._q_cmd += dq
        self._r_ref, _ = self.model.fk(self._q_cmd)
        self.waiting_for_track = False
        self.reason = "EDGE RECENTER"
        rec["reason"] = self.reason
        return True

    def feature(self, b: Box) -> np.ndarray:
        """Use the current mask centroid for tracking, depth sampling and display."""
        return mask_centroid(b.mask) if b.mask is not None else b.center

    def _center_inside(self, b: Box) -> bool:
        c = self.feature(b)
        return EDGE_PX < c[0] < self.image_w - 1 - EDGE_PX and EDGE_PX < c[1] < self.image_h - 1 - EDGE_PX

    def _box_point_w(self, c: np.ndarray, z: float, q: np.ndarray) -> np.ndarray:
        """框中心 + 框內深度 -> 瓶子表面點（基座座標）。"""
        r_t, p_t = self.model.fk(q)
        return p_t + r_t @ bottle_in_tcp(self.intr, self.target.r_tcp_cam, self.target.cam_p_tcp, c[0], c[1], z)

    def projected_world_up(self, pixel: np.ndarray) -> np.ndarray | None:
        """Unit image direction of world +Z through pixel, independent of point depth."""
        if self._q_obs is None:
            return None
        rotation, _ = self.model.fk(self._q_obs)
        up = self.target.r_tcp_cam.T @ rotation.T @ WORLD_UP
        focal = np.array([self.intr.fx, self.intr.fy])
        offset = pixel - np.array([self.intr.cx, self.intr.cy])
        direction = focal * up[:2] - offset * up[2]
        length = np.linalg.norm(direction)
        return direction / length if length > 1e-6 else None

    def _track_box(self, frame_id: int, box: Box, depth_m: float) -> None:
        self.tracked = (frame_id, box)
        # 框碰到左右邊界時，量到的只是可見部分，沿用最後一次完整寬度。
        if box.x0 <= EDGE_PX or box.x1 >= self.image_w - 1 - EDGE_PX:
            return
        width_mm = (box.x1 - box.x0) * depth_m * 1000.0 / self.intr.fx
        if np.isfinite(width_mm) and width_mm > 0:
            self._bottle_width_mm = float(width_mm)

    def _pick_locked(
        self, cands: list[tuple[Box, float]], q: np.ndarray, gate_m: float
    ) -> tuple[tuple[Box, float, np.ndarray, np.ndarray] | None, float | None]:
        """Find the nearest candidate without changing the lock until range and geometry pass."""
        best, best_d = None, None
        for box, depth in cands:
            pixel = self.feature(box)
            surface = self._box_point_w(pixel, depth, q)
            d = float(np.linalg.norm((surface - self._lock_w)[:2]))
            if best_d is None or d < best_d:
                best, best_d = (box, depth, pixel, surface), d
        if best_d is None or best_d > gate_m:
            return None, best_d
        return best, best_d

    def position_error(
        self, c: np.ndarray, z: float, q: np.ndarray, box: Box, *, update_height: bool = True,
        estimate: Estimate | None = None,
    ) -> np.ndarray:
        """Base-frame error to the bottle axis. Only the takeover gate uses a standoff."""
        r_t, p_t = self.model.fk(q)
        # D405 measures the near surface. Estimate the upright cylinder axis along the horizontal ray.
        ray = r_t @ self.target.r_tcp_cam @ self.intr.backproject(*c, z)
        surface = r_t @ self.target.cam_p_tcp + ray
        radius = estimate.radius if estimate else box.size[0] * z / (2 * self.intr.fx)
        horizontal = ray.copy()
        horizontal[2] = 0
        axis = surface + radius * horizontal / max(np.linalg.norm(horizontal), 1e-6)
        error = axis.copy()
        cropped = box.y0 <= EDGE_PX or box.y1 >= self.image_h - 1 - EDGE_PX
        if not self.active:
            error -= r_t @ self.target.pregrasp_vector
            if cropped:
                error[2] = 0.0
            return error

        # Preserve measured world height across intermittent cap clipping.
        if update_height and self.phase == Phase.SERVO and not cropped:
            self._height_samples.append(float(p_t[2] + surface[2]))
            if len(self._height_samples) >= 3:
                self._height_goal = float(np.median(self._height_samples))
        height = self._height_goal if self._height_goal is not None else self._takeover_position[2]
        if estimate is not None and estimate.lateral_m is not None:
            side = r_t[:2, 1]
            side_norm = np.linalg.norm(side)
            if side_norm > 0.99:
                side = side / side_norm
                weight = 1.0 if estimate.blocked else 0.5
                error[:2] += weight * (estimate.lateral_m - error[:2] @ side) * side
        error[2] = height - p_t[2]
        return error

    @staticmethod
    def _transverse(error: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        """World height and lateral error, excluding advance toward the bottle."""
        side = np.cross(WORLD_UP, rotation[:, 2])
        side /= max(np.linalg.norm(side), 1e-9)
        return WORLD_UP * error[2] + side * (side @ error)

    def _apply_visual_velocity(
        self, velocity: np.ndarray, previous: np.ndarray, previous_trim: tuple[float, float], dt: float
    ) -> None:
        """Rate-limit one joint command combining XYZ feedback and wrist leveling."""
        rotation, _ = self.model.fk(previous)
        speed = np.linalg.norm(velocity)
        velocity = velocity * min(1.0, self.cfg.max_speed_m_s / max(speed, 1e-9))
        # Keep the leveling increment instead of pulling back to the takeover orientation.
        angular = np.zeros(3) if self._leveling else (
            0.3 * self.cfg.speed_scale * self.model.orientation_error(previous, self._r_ref)
        )
        twist = np.r_[rotation.T @ velocity * dt, angular]
        delta = self._q_cmd - previous + self.model.tcp_twist_to_dq(previous, twist)
        rates = np.full(len(ARM_JOINTS), 20.0)
        rates[JOINT6] = JOINT6_SPEED_DEG_S
        rates[JOINT7] = JOINT7_SPEED_DEG_S
        limits = rates * dt
        limits[JOINT6] -= abs(self._jaw_trim_deg - previous_trim[0])
        limits[JOINT7] -= abs(self._pitch_trim_deg - previous_trim[1])
        scale = min(1.0, np.min(limits / np.maximum(np.abs(np.degrees(delta)), 1e-9)))
        degrees = self.model.q_to_deg(previous + scale * delta)
        self._q_cmd = self.model.deg_to_q(self.model.clip_deg(degrees))

    def _check_trigger(self, det: Detection) -> Phase | None:
        cfg = self.cfg
        star = np.array([self.u_star, self.v_star])
        ok, reasons = [], []
        decisions: dict[int, str] = {}
        for b, z in self._candidates(det, cfg.trigger_score, specific_only=True, reasons=reasons, decisions=decisions):
            px = float(np.linalg.norm(self.feature(b) - star))
            if z > cfg.trigger_max_depth_m:
                reasons.append(f"太遠 {z * 100:.0f}cm")
            elif b.y0 <= EDGE_PX and self.feature(b)[1] < self.image_h / 15:
                # A sliver at the top can leave the field of view as the wrist settles.
                reasons.append("瓶身僅露出上緣，等待進入視野")
            elif not self._center_inside(b) or px > cfg.trigger_max_px_from_target:
                reasons.append(f"離 s* {px:.0f}px")
            else:
                err = float(np.linalg.norm(self.position_error(self.feature(b), z, self._q_obs, b)))
                if err > cfg.trigger_max_error_m:
                    reasons.append(f"誤差 {err * 1000:.0f}mm 太大")
                else:
                    ok.append((b, z))
                    continue
            decisions[id(b)] = reasons[-1]
        if not ok:
            self._log_candidates(det, decisions)
            self.trigger_status = "、".join(reasons) or "未偵測到瓶子"
            self._streak = 0
            return None
        best = min(ok, key=lambda bz: np.linalg.norm(self.feature(bz[0]) - star))
        for b, _ in ok:
            decisions[id(b)] = "採用" if b is best[0] else "其他框較接近接手點"
        self._log_candidates(det, decisions)
        p_w = self._box_point_w(self.feature(best[0]), best[1], self._q_obs)
        if self._streak and self._lock_w is not None and \
                np.linalg.norm((p_w - self._lock_w)[:2]) > cfg.track_gate_m:
            self._streak = 0                  # 連續幾次看到的不是同一支瓶子：重新計數
        if not self._streak:
            self._bottle_width_mm = None
        self._lock_w = p_w
        self._track_box(det.frame_id, best[0], best[1])
        self._streak += 1
        self.trigger_status = f"符合 {self._streak}/{cfg.trigger_frames}，深度 {best[1]*1000:.0f} mm"
        if self._streak < cfg.trigger_frames:
            return None
        return Phase.SERVO

    def _wait_for_wrist(self, error: float) -> bool:
        """Inhibit translation and closing until the measured wrist is level."""
        if error < AXIS_TOL_DEG - 1e-9:
            self._sag_since = None
            if self._waiting_for_wrist:
                self._waiting_for_wrist = False
                self.reason = ""
            return False
        if not self._waiting_for_wrist:
            if ((self._advance_anchor is None and self.phase != Phase.CLOSE) or self._leveling
                    or self.camera_range_m >= self._turn_clearance_m):
                return False
            self._waiting_for_wrist = True
            self._settled = 0
            logger.info("[IBVS] %s 近距離暫停，等待腕部回穩 (%.3f°)", self.side, error)
        self.reason = f"近距離等待腕部回穩（角度誤差 {error:.2f}°）"
        return True

    def _correct_pitch_sag(self, now: float, dt: float, width_mm: float, jaw_error: float) -> bool:
        """Apply a bounded upward joint7 correction during a persistent near-field pitch wait."""
        # Range, tracking, lag and endpoint gates have already passed on this frame.
        # Keep full leveling outside the near field. Never chase a large excursion.
        # Once correction has started, leave a small margin for encoder noise
        # before resuming translation. A brief excursion alone never starts it.
        threshold = 0.75 if self._sag_since is not None and self._refining_sag else AXIS_TOL_DEG
        if not (
            self.fusion is not None and self.phase == Phase.SERVO and self._advance_anchor is not None
            and PITCH_NUDGE_MIN_RANGE_M <= self.camera_range_m < self._turn_clearance_m
            and jaw_error < AXIS_TOL_DEG and -1.7 <= self.pitch_deg <= -threshold
            and self._pitch_nudge_deg < PITCH_NUDGE_LIMIT_DEG
        ):
            self._sag_since = None
            return False
        if self._sag_since is None:
            self._sag_since = now
            self._refining_sag = False
        if now - self._sag_since < WRIST_SETTLE_S:
            return False

        step = min(WRIST_TRIM_SPEED_DEG_S * dt, 0.05, PITCH_NUDGE_LIMIT_DEG - self._pitch_nudge_deg)
        candidate = self._q_cmd.copy()
        joint_step = self.model.jacobian_local(self._q_obs)[4, JOINT7] * np.deg2rad(step)
        candidate[JOINT7] += joint_step
        motor = self._motor_target()
        motor[JOINT7] += joint_step
        goal = self.model.q_to_deg(motor)[JOINT7]
        if not self.model.lower_deg[JOINT7] <= goal <= self.model.upper_deg[JOINT7]:
            return False
        # Check the proposed motion from the measured pose, independently of the
        # nominal target and its load trim. Joint7 rotates about the jaw axis.
        predicted = self._q_obs.copy()
        predicted[JOINT7] += joint_step
        rotation, _ = self.model.fk(predicted)
        if (abs(approach_pitch_deg(rotation)) >= abs(self.pitch_deg)
                or predicted_camera_gap(rotation, self.target.cam_p_tcp, width_mm)
                <= CAMERA_RESERVE_M + max(self.cfg.tol_m, 0.003)):
            return False
        # Keep the new reference so the translation controller won't undo this step.
        self._q_cmd = candidate
        self._r_ref, _ = self.model.fk(candidate)
        self._pitch_nudge_deg += step
        self._refining_sag = True
        self.reason = f"近距離 joint7 微調 +{self._pitch_nudge_deg:.2f}°（仰角 {self.pitch_deg:.2f}°）"
        self.trace[-1]["pitch_nudge_step_deg"] = round(step, 4)
        return True

    def _wait_for_track(self, now: float) -> None:
        """Keep the compensated command and original lock, discarding stale arrival evidence."""
        self.waiting_for_track = True
        self._aligned.clear()
        self._sag_since = None
        self._pending_center_xy = None
        self._jaw_wait_s = self._pitch_wait_s = 0.0
        self._settled = self._pitch_stable = 0
        self.camera_range_m = None
        self._last_err = None
        if self.phase == Phase.CLOSE and not self._reached:
            self._enter(Phase.SERVO, now)

    def _servo_step(self, det: Detection | None, now: float, dt: float) -> None:
        """Drive directly to the measured grasp center, one update per fresh RGB-D frame."""
        cfg = self.cfg
        # A newly observed jump needs a second fresh frame, even if the last
        # fully accepted measurement was already stale when it arrived.
        last_seen = self._pending_center_t if self._pending_center_xy is not None else self._last_good_t
        if now - last_seen > MAX_TRACK_AGE_S:
            self._wait_for_track(now)
        if det is None:
            return

        confirming = self.phase == Phase.CLOSE
        q = self._q_obs
        rotation, position = self.model.fk(q)
        if self._stroke is not None:
            self._tcp_step(det, now, dt, rotation, position)
            return
        decisions: dict[int, str] = {}
        candidates = self._candidates(det, cfg.track_score, decisions=decisions)
        pick, lock_d = self._pick_locked(candidates, q, cfg.track_gate_m)
        for box, depth in candidates:
            if pick is not None and box is pick[0]:
                decisions[id(box)] = "採用"
            else:
                surface = self._box_point_w(self.feature(box), depth, q)
                distance = np.linalg.norm((surface - self._lock_w)[:2])
                decisions[id(box)] = (f"超出鎖定範圍 {distance*1000:.1f} mm" if distance > cfg.track_gate_m
                                      else "其他框較接近鎖定點")
        rec = dict(
            candidate_decisions=self._log_candidates(det, decisions),
            t=round(now, 3), frame=det.frame_id, phase=self.phase.value, n_boxes=len(det.boxes),
            best_score=round(max((b.score for b in det.boxes), default=0.0), 3),
            n_scored=sum(b.score >= cfg.track_score for b in det.boxes), n_with_depth=len(candidates),
            locked=int(pick is not None), lock_d_mm=None if lock_d is None else round(lock_d * 1000, 1),
            depth_valid_frac=round(float((det.depth_m > 0.03).mean()), 3) if det.depth_m is not None else -1,
            tcp_z=round(float(position[2]), 4), pitch_deg=round(self.pitch_deg, 3),
            **dict(zip(("lock_x", "lock_y", "lock_z"), np.round(self._lock_w, 4).tolist())),
        )
        self.trace.append(rec)
        if (self.side == "left" and not confirming and (self._edge_recovering or pick is None)
                and self._recover_left_edge(det, rotation, position, dt, now, rec)):
            return
        if pick is None or self._edge_recovering:
            rec.update(track_wait=1, forward_mm_s=0.0)
            self._wait_for_track(now)
            return

        self.waiting_for_track = False
        box, depth, pixel, surface = pick
        if not self._check_range(det, pixel, depth):
            return
        raw_depth = depth
        raw_radius = float(box.size[0] * depth / (2 * self.intr.fx))
        raw_gap = self.camera_range_m
        if cfg.tcp_finish and raw_gap <= D405_ALIGNMENT_MIN_M:
            return self._pause_motion("未鎖定 TCP 行程，瓶面間距已不足 70 mm")
        estimate = None
        view = None
        if self.fusion is not None:
            camera = (position + rotation @ self.target.cam_p_tcp)[:2]
            direction = (surface[:2] - camera) / raw_gap
            view = finger_view(det.rgb, box.mask, rotation @ self.target.r_tcp_cam,
                               self.intr.fx, self.intr.fy, self.intr.cx, self.intr.cy)
            if view is not None:
                rec.update(pad_left_px=view.left, pad_right_px=view.right, pad_row=view.row,
                           margin_left_px=view.margins[0], margin_right_px=view.margins[1])
            estimate = self.fusion.estimate(camera, direction, raw_gap, view, align_early=cfg.tcp_finish)
            rec.update(fusion="collect", raw_width_mm=round(raw_radius * 2000, 1),
                       raw_gap_mm=round(raw_gap * 1000, 1))
            if estimate is not None:
                rec.update(fusion="visual" if estimate.visual else "geometry",
                           depth_rejected=int(estimate.rejected), pad_blocked=int(estimate.blocked),
                           world_gap_mm=round(estimate.world_gap * 1000, 1),
                           range_limited=int(estimate.range_limited),
                           fused_gap_mm=round(estimate.gap * 1000, 1))
                # Raw obstacles and range were checked above. Also respect a
                # closer surface inferred from the stable world reference.
                self.camera_range_m = min(raw_gap, estimate.gap)
                if cfg.tcp_finish and self.camera_range_m <= D405_ALIGNMENT_MIN_M:
                    return self._pause_motion("未鎖定 TCP 行程，融合間距已不足 70 mm")
                if not self.camera_range_m > CAMERA_RESERVE_M + cfg.max_speed_m_s * MAX_TRACK_AGE_S:
                    return self._pause_for_clearance("D405 融合估計間距不足")
                depth = raw_depth * estimate.gap / raw_gap
                surface = self._box_point_w(pixel, depth, q)
        blocked = estimate is not None and estimate.blocked
        width_mm = (estimate.radius if estimate else raw_radius) * 2000
        gap_width = max(width_mm, self._bottle_width_mm or 0.0) if confirming else width_mm
        gap = predicted_camera_gap(rotation, self.target.cam_p_tcp, gap_width)
        error = self.position_error(pixel, depth, q, box, update_height=False, estimate=estimate)
        forward = rotation[:, 2].copy()
        forward[2] = 0
        forward /= max(np.linalg.norm(forward), 1e-9)
        distance = float(error @ forward)
        rec.update(
            u=round(float(pixel[0]), 1), v=round(float(pixel[1]), 1), z=round(raw_depth, 4),
            bottle_width_mm=round(width_mm, 1),
            camera_range_mm=round(self.camera_range_m * 1000, 1), end_gap_mm=round(gap * 1000, 1),
            remaining_mm=round(distance * 1000, 1),
            ex=round(float(error[0]), 4), ey=round(float(error[1]), 4),
            ex_mm=round(float(error[0]) * 1000, 3), ey_mm=round(float(error[1]) * 1000, 3),
        )
        center_xy = (position + error)[:2]
        jaw_error = gripper_vertical_axis_error_deg(rotation)
        rec["jaw_error_deg"] = round(jaw_error, 3)
        angle_error = max(abs(self.pitch_deg), jaw_error)
        if not rotation[2, 0] > 0:
            return self._pause_motion("腕部朝向異常", measured=True)
        if self._advance_anchor is not None and np.linalg.norm(center_xy - self._advance_anchor) > cfg.track_gate_m:
            return self._pause_motion("瓶心偏離接近時位置")
        # Check end clearance before committing a measurement, except while correcting
        # the initial pitch at a safe turning distance.
        if confirming or self._advance_anchor is not None or angle_error < AXIS_TOL_DEG - 1e-9:
            clearance = max(cfg.tol_m, 0.003) if self.fusion is not None else cfg.tol_m
            if not gap > CAMERA_RESERVE_M + clearance:
                return self._pause_motion("預測終點 D405 與瓶身間距不足")
            if distance < -cfg.tol_m:
                return self._pause_motion("夾爪已越過瓶心")
        # A single depth spike can make the controller chase a fictitious, more distant bottle.
        # Require corroboration of a large shift within the original tracking gate.
        if self._advance_anchor is not None and self._last_center_xy is not None:
            jump = cfg.track_gate_m / 2
            if np.linalg.norm(center_xy - self._last_center_xy) > jump and (
                self._pending_center_xy is None or np.linalg.norm(center_xy - self._pending_center_xy) > cfg.tol_m
            ):
                self._pending_center_xy = center_xy.copy()
                self._pending_center_t = now
                return self._pause_motion("瓶心量測跳動，等待新影格確認")
        self._pending_center_xy = None
        self._last_center_xy = center_xy.copy()
        self._last_good_t = now
        if confirming:
            self.tracked = (det.frame_id, box)
        else:
            self._lock_w = self._lock_w + cfg.lock_filter * (surface - self._lock_w)
            if self.fusion is not None and angle_error < AXIS_TOL_DEG:
                self.fusion.observe(camera, direction, raw_gap, raw_radius, view, estimate)
            if estimate is not None:
                self.tracked = (det.frame_id, box)
                self._bottle_width_mm = width_mm
            else:
                self._track_box(det.frame_id, box, depth)
            error = self.position_error(pixel, depth, q, box, estimate=estimate,
                                        update_height=estimate is None or not estimate.rejected)
        transverse = self._transverse(error, rotation)
        cross = float(np.linalg.norm(transverse))
        rec.update(height_goal_m=self._height_goal, cross_mm=round(cross * 1000, 1), ez=round(float(error[2]), 4))
        self._last_err = float(np.linalg.norm(error))
        correcting = False
        if self._waiting_for_wrist:
            if blocked or (estimate is not None and estimate.rejected):
                self._sag_since = None
            else:
                correcting = self._correct_pitch_sag(now, dt, gap_width, jaw_error)
        if correcting or self._wait_for_wrist(angle_error):
            self._aligned.clear()
            rec.update(wrist_wait=1, forward_mm_s=0.0, reason=self.reason)
            return
        if confirming:
            ready = not blocked and angle_error < AXIS_TOL_DEG - 1e-9 and self._last_err < cfg.tol_m
            self._confirm_close(now, rec, ready)
            return

        opened = self._open_gripper(dt) and self._gripper_open_enough()
        rec["grip_ready"] = int(opened)
        previous, previous_trim = self._q_cmd.copy(), (self._jaw_trim_deg, self._pitch_trim_deg)
        leveled = self._level_wrist(dt)
        rec["level_streak"] = self._pitch_stable
        if self.motion_paused:
            return
        rec["leveling"] = int(self._leveling)
        if cfg.tcp_finish:
            if min(raw_depth, self.camera_range_m) <= TCP_HANDOFF_M:
                self._aligning = True
            if self._aligning:
                rec.update(align_only=1, forward_mm_s=0.0)
                valid = (leveled and opened and not blocked and angle_error < AXIS_TOL_DEG
                         and cross <= cfg.tcp_align_tol_m and (estimate is None or not estimate.rejected))
                if not valid:
                    self._aligned.clear()
                else:
                    self._aligned.append(np.r_[position + error, width_mm])
                rec["align_streak"] = len(self._aligned)
                if valid and self._lock_stroke(position, forward, rotation, rec):
                    return
        elif leveled and opened and not blocked and self._last_err < cfg.tol_m:
            self._settled += 1
            if self._settled >= cfg.settle_detections:
                self._enter(Phase.CLOSE, now)
            return
        self._settled = 0

        # Continuously taper axial speed with transverse error and remaining range.
        # Angular and aperture gates inhibit forward motion while XYZ corrections converge.
        corridor = cfg.tol_m + np.clip(0.06 * distance, 0.0, 2 * cfg.tol_m)
        weight = np.clip(2.0 - 2.0 * cross / corridor, 0.0, 1.0)
        advance = min(cfg.forward_speed_m_s, cfg.gain * max(0.0, distance)) * weight if leveled and opened and not blocked else 0.0
        if self._aligning:
            advance = 0.0
        if self.camera_range_m < self._turn_clearance_m + 0.020:
            # Reduce approach speed before reaching the no-turn zone.
            margin = AXIS_TOL_DEG - max(abs(self.pitch_deg), jaw_error)
            advance *= float(np.clip(margin / 0.45, 0.5, 1.0))
        if self.pinn is not None and leveled and not blocked and (estimate is None or not estimate.rejected):
            correction = self.pinn.align(
                self.intr.backproject(*pixel, depth), rotation @ self.target.r_tcp_cam,
                forward, transverse, width_mm / 1000, np.array([self.intr.fx, self.intr.fy]),
            )
            rec.update(pinn_seed=cfg.pinn_seed, pinn_mode="fallback")
            if correction is not None:
                rec.update(pinn_mode="shadow" if cfg.pinn_shadow else "active",
                           pinn_delta_mm=round(float(np.linalg.norm(correction - transverse)) * 1000, 5))
                if not cfg.pinn_shadow:
                    transverse = correction
        velocity = cfg.gain * transverse + advance * forward
        rec["forward_mm_s"] = round(float(advance * 1000), 2)
        if now - self._last_log >= 0.5:
            self._last_log = now
            logger.info("[IBVS] %s 瓶心剩餘 %.1f mm，側向及高度誤差 %.1f mm，仰角 %.2f°",
                        self.side, distance * 1000, cross * 1000, self.pitch_deg)
        if advance > 0 and self._advance_anchor is None:
            self._advance_anchor = center_xy.copy()
        self._apply_visual_velocity(velocity, previous, previous_trim, dt)

    def _lock_stroke(self, position: np.ndarray, forward: np.ndarray, rotation: np.ndarray, rec: dict) -> bool:
        """Use three aligned frames to determine a single signed TCP travel, not a depth offset."""
        if len(self._aligned) < self._aligned.maxlen:
            return False
        samples = np.asarray(self._aligned)
        center = np.median(samples[:, :3], axis=0)
        if np.max(np.linalg.norm(samples[:, :3] - center, axis=1)) > self.cfg.tcp_align_tol_m:
            return False
        width = float(np.median(samples[:, 3]))
        travel = float((center - position) @ forward)
        endpoint = predicted_camera_gap(rotation, self.target.cam_p_tcp, width)
        if not 0 < travel <= TCP_STROKE_MAX_M or endpoint <= CAMERA_RESERVE_M + max(self.cfg.tol_m, .003):
            self._pause_motion("TCP 補償行程或預測終點間距不符")
            return True
        _, command_start = self.model.fk(self._q_cmd)
        stroke = TcpStroke(position.copy(), forward.copy(), travel, width, command_start.copy(), center.copy())
        if self.cfg.tcp_precompute:
            self._plan = self._plan_stroke(stroke)
            if self._plan is None:
                self._pause_motion("TCP 預先規劃的軌跡超限或無法到位")
                return True
            rec["tcp_duration_s"] = round(self._plan.duration, 3)
        self._stroke = stroke
        self._settled = 0
        self.reason = ""
        rec.update(tcp_plan_mm=round(travel * 1000, 2), tcp_done_mm=0.0, tcp_lock=1)
        logger.info("[IBVS] %s 對準完成，深度 %.1f mm，水平間距 %.1f mm，TCP 前進 %.1f mm",
                    self.side, rec["z"] * 1000, rec["camera_range_mm"], travel * 1000)
        return True

    def _plan_stroke(self, stroke: TcpStroke) -> TcpPlan | None:
        """Solve IK once for a straight stroke with a smooth start and stop."""
        speed = min(self.cfg.forward_speed_m_s, self.cfg.max_speed_m_s)
        if speed <= 0:
            return None
        count = max(8, int(np.ceil(stroke.travel / .0005)))
        samples = [self._q_cmd.copy()]
        q = self._q_obs.copy()
        trim = self._motor_target() - self._q_cmd
        center = stroke.start + stroke.travel * stroke.axis
        for u in np.linspace(0., 1., count + 1)[1:]:
            target = stroke.start + (u * u * (3 - 2 * u) * stroke.travel) * stroke.axis
            r, pos = self.model.fk(q)
            q = q + self.model.tcp_translation_to_dq(q, r.T @ (target - pos))
            nominal = self._q_cmd + (q - self._q_obs)
            motor = self.model.q_to_deg(nominal + trim)
            r, pos = self.model.fk(q)
            camera = pos + r @ self.target.cam_p_tcp
            gap = np.linalg.norm((center - camera)[:2]) - stroke.width_mm / 2000
            if (not np.all(np.isfinite(motor)) or np.any(motor < self.model.lower_deg)
                    or np.any(motor > self.model.upper_deg) or np.linalg.norm(pos - target) > .0005
                    or gap <= CAMERA_RESERVE_M + self.cfg.max_speed_m_s * MAX_TRACK_AGE_S):
                return None
            samples.append(nominal)
        joints = np.array(samples)
        rates = np.full(len(ARM_JOINTS), 20.)
        rates[JOINT6], rates[JOINT7] = JOINT6_SPEED_DEG_S, JOINT7_SPEED_DEG_S
        # Cubic smoothstep peaks at 1.5 times the average speed.
        joint_time = count * np.max(np.abs(np.degrees(np.diff(joints, axis=0))) / rates)
        return TcpPlan(joints, max(1.5 * stroke.travel / speed, float(joint_time)), trim)

    def _play_stroke(self, now: float, dt: float, rec: dict, jaw_deg: float) -> None:
        """Advance the playback clock only. No image feedback, replanning or online IK."""
        plan = self._plan
        rec["fusion"] = "TCP PLAY"
        if plan.elapsed < plan.duration:
            plan.elapsed = min(plan.duration, plan.elapsed + dt)
            index = plan.elapsed / plan.duration * (len(plan.joints) - 1)
            i = min(int(index), len(plan.joints) - 2)
            self._q_cmd = plan.joints[i] + (index - i) * (plan.joints[i + 1] - plan.joints[i])
            rec["tcp_elapsed_s"] = round(plan.elapsed, 3)
            fraction = plan.elapsed / plan.duration
            speed = 6 * self._stroke.travel * fraction * (1 - fraction) / plan.duration
            rec["forward_mm_s"] = round(1000 * speed * self.cfg.speed_scale, 2)
            return
        # Confirm the physical endpoint only after the last sample was sent.
        # Apply the wider attitude tolerance only at the playback endpoint.
        angle = max(abs(self.pitch_deg), jaw_deg)
        in_spec = angle <= TCP_CLOSE_AXIS_MAX_DEG
        if not in_spec:
            self._close_lag_samples.clear()
            self.reason = "WAIT WRIST"
            rec["wrist_wait"] = 1
            return
        if self._last_err > self._close_tol_m + 1e-12:
            self._close_lag_samples.clear()
            self.reason = "WAIT TCP"
            rec["travel_wait"] = 1
            return
        if not self._gripper_open_enough():
            rec["open_wait"] = 1
            return self._pause_motion("TCP 夾爪開度不足")
        if self.phase != Phase.CLOSE:
            self._enter(Phase.CLOSE, now)
        self._confirm_close(now, rec, True)

    def _trim_endpoint(
        self, now: float, dt: float, remaining: float, cross: float,
        rotation: np.ndarray, center: np.ndarray, rec: dict,
    ) -> None:
        """Correct a small, persistent undershoot after the last planned sample."""
        plan, stroke = self._plan, self._stroke
        rec.update(tcp_extra_mm=round(plan.extra_m * 1000, 3),
                   tcp_error_mm=round(self._last_err * 1000, 3))
        if (not self._gripper_open_enough() or not 0 < remaining <= .0045
                or cross >= TCP_TRIM_CROSS_TOL_M or self._last_err > .0045):
            plan.settle_start = None
            rec["trim_status"] = "geometry"
            self.reason = "WAIT TCP GEOMETRY"
            return
        if plan.settle_start is None:
            plan.settle_start = now
        # Compare fresh, gravity-compensated joint torque to a stationary
        # endpoint baseline. This is a change in load, not a force sensor.
        load_ok = False
        if self._arm_torque is not None:
            gravity = self.model.pin.computeGeneralizedGravity(
                self.model.model, self.model.data, self.model._full_q(self._q_obs)
            )[self.model.v_idx]
            residual = self._arm_torque * self.model.signs - gravity
            arm = stroke.axis @ rotation @ self.model.jacobian_local(self._q_obs)[:3]
            if not np.isfinite(residual).all() or arm @ arm < .01:
                self.reason = "WAIT TCP LOAD UNKNOWN"
                rec["trim_status"] = "load_unknown"
                return
            if plan.trim_reference is None:
                plan.trim_samples.append(residual)
                if len(plan.trim_samples) < 5 or now - plan.settle_start < WRIST_SETTLE_S:
                    rec["trim_status"] = "baseline"
                    return
                plan.trim_reference = np.median(plan.trim_samples, axis=0)
            change = residual - plan.trim_reference
            axial = abs(float(arm @ change / (arm @ arm)))
            peak = float(np.max(abs(change)))
            rec.update(trim_load_delta_n=round(axial, 3), trim_peak_delta_nm=round(peak, 4))
            if axial >= 2. or peak >= .5:
                rec["trim_status"] = "load_rise"
                self.reason = f"WAIT TCP LOAD {axial:.2f} N / {peak:.2f} Nm"
                plan.trim_progress.clear()
                return
            load_ok = axial < 1. and peak < .25
        if now - plan.settle_start < WRIST_SETTLE_S:
            rec["trim_status"] = "settling"
            return
        if plan.trim_start_remaining is None:
            plan.trim_start_remaining = remaining
        progress = plan.trim_start_remaining - remaining
        lead = plan.extra_m - progress
        if not load_ok:
            plan.trim_progress.clear()
        else:
            plan.trim_progress.append(progress)
        # Require three successive samples confirming net forward travel.
        # Never reset the reference on a stall or a transient torque spike.
        tracking = load_ok and len(plan.trim_progress) == 3 and min(plan.trim_progress) >= .00010
        lead_limit = .00085 if tracking else .0005
        budget = .0025 if tracking else .002
        step = min(.002 * dt, self.cfg.max_speed_m_s * dt, budget - plan.extra_m,
                   TCP_STROKE_MAX_M - stroke.travel - plan.extra_m, lead_limit - lead,
                   remaining - max(0., lead))
        rec.update(trim_progress_mm=round(progress * 1000, 3), trim_lead_mm=round(lead * 1000, 3),
                   trim_limit_mm=lead_limit * 1000, trim_status="tracking" if tracking else "initial")
        if step <= 1e-8:
            cause = "lead" if lead >= lead_limit - 1e-8 else "budget"
            rec["trim_status"] = cause
            self.reason = f"WAIT TCP {cause.upper()} | 已前進 {progress*1000:.2f} mm，超前 {lead*1000:.2f} mm"
            return
        dq = self.model.tcp_translation_to_dq(self._q_obs, rotation.T @ (stroke.axis * step))
        if not np.isfinite(dq).all():
            return self._pause_motion("TCP 終點補償無效")
        scale = min(1., np.deg2rad(JOINT7_SPEED_DEG_S * dt) / max(np.max(abs(dq)), 1e-9))
        dq *= scale
        predicted, point = self.model.fk(self._q_obs + dq)
        if (np.linalg.norm(center - point) >= self._last_err
                or max(abs(approach_pitch_deg(predicted)), gripper_vertical_axis_error_deg(predicted))
                > TCP_CLOSE_AXIS_MAX_DEG):
            rec["trim_status"] = "prediction"
            self.reason = "WAIT TCP PREDICTION"
            return
        if self._apply_stroke_correction(stroke, center, dq):
            plan.extra_m += step * scale
            self.reason = "TCP 終點低速補償"
            rec.update(fusion="TCP TRIM", travel_wait=0, tcp_extra_mm=round(plan.extra_m * 1000, 3),
                       forward_mm_s=round(step * scale * 1000 / dt, 2))

    def _stroke_box(self, det: Detection, rotation: np.ndarray, to_center: np.ndarray) -> Box | None:
        """Check the locked bottle bearing in RGB without sampling bottle depth."""
        best = None
        limit = min(self.cfg.track_gate_m, .012)
        for box in det.boxes:
            if box.score < self.cfg.track_score or box.x0 <= EDGE_PX or box.x1 >= self.image_w - 1 - EDGE_PX:
                continue
            if box.mask is None and self.target.require_mask:
                continue
            if box.mask is not None and (box.mask.shape != (self.image_h, self.image_w) or not box.mask.any()):
                continue
            ray = (rotation @ self.target.r_tcp_cam @ self.intr.backproject(*self.feature(box), 1.0))[:2]
            length = np.linalg.norm(ray)
            if length < 1e-6 or ray @ to_center <= 0:
                continue
            lateral = abs(ray[0] * to_center[1] - ray[1] * to_center[0]) / length
            if lateral < limit:
                best, limit = box, lateral
        return best

    def _level_stroke(self, stroke: TcpStroke, rotation: np.ndarray, center: np.ndarray,
                      dt: float, rec: dict) -> None:
        """Rotate about the TCP using encoder feedback without advancing the locked stroke."""
        # Local Y raises the approach axis. Local Z rotates the closing axis toward -X.
        up = rotation.T @ WORLD_UP
        correction = np.array([0., -up[2], up[1]])
        error = np.linalg.norm(correction)
        if error > np.sin(np.deg2rad(6.)):
            return self._pause_motion("TCP 調平偏差超過 6°")
        # Do not integrate corrections indefinitely against a stationary encoder.
        if self._level_budget_deg <= 1e-6:
            return self._pause_motion("TCP 調平未跟上命令")
        step = np.deg2rad(min(WRIST_TRIM_SPEED_DEG_S * dt, .05, self._level_budget_deg))
        if step <= 0:
            return
        twist = np.r_[np.zeros(3), correction * (step / error)]
        dq = self.model.tcp_twist_to_dq(self._q_obs, twist)
        dq *= min(1., step / max(np.max(np.abs(dq)), 1e-9))
        if not self._apply_stroke_correction(stroke, center, dq, level_error=error):
            return
        self._level_budget_deg -= float(np.rad2deg(step))
        self.reason = "TCP 原地調平中"
        rec.update(tcp_level=1, reason=self.reason)

    def _recover_stroke_line(
        self, stroke: TcpStroke, drift: np.ndarray, center: np.ndarray, dt: float, rec: dict
    ) -> None:
        """Return to the locked line without commanding motion along the approach axis."""
        cross = float(np.linalg.norm(drift))
        rotation, position = self.model.fk(self._q_cmd)
        direction = -drift / cross
        # Bound the command lead if encoders stop following. Compare each pose
        # against its own origin so pre-existing load offsets cancel.
        travel = position - stroke.command_start
        lead = float(travel @ direction) + cross
        speed = min(self.cfg.gain * cross, TCP_RECOVERY_SPEED_M_S, self.cfg.max_speed_m_s)
        step = min(speed * dt, .001 - lead)
        if step <= 1e-8:
            rec["reach_wait"] = 1
            return
        dq = self.model.tcp_translation_to_dq(self._q_cmd, rotation.T @ (direction * step))
        dq *= min(1., np.deg2rad(JOINT7_SPEED_DEG_S * dt) / max(np.max(np.abs(dq)), 1e-9))
        if self._apply_stroke_correction(stroke, center, dq, cross_error=cross):
            rec["line_realign"] = 1

    def _apply_stroke_correction(
        self, stroke: TcpStroke, center: np.ndarray, dq: np.ndarray, *,
        level_error: float | None = None, cross_error: float | None = None,
    ) -> bool:
        """Check measured and commanded geometry before committing a correction."""
        motor = self.model.q_to_deg(self._motor_target() + dq)
        if np.any(motor < self.model.lower_deg) or np.any(motor > self.model.upper_deg):
            self._pause_motion("TCP 修正超出關節限位")
            return False
        predicted, point = self.model.fk(self._q_obs + dq)
        if level_error is not None and np.linalg.norm(predicted[2, 1:]) >= level_error:
            self._pause_motion("TCP 調平無法減少偏差")
            return False
        offset = point - stroke.start
        if cross_error is not None and np.linalg.norm(offset - (offset @ stroke.axis) * stroke.axis) >= cross_error:
            self._pause_motion("TCP 回線無法減少偏差")
            return False
        candidate = self._q_cmd + dq
        reference, target = self.model.fk(candidate)
        for r, pos in ((predicted, point), (reference, target)):
            camera = pos + r @ self.target.cam_p_tcp
            gap = np.linalg.norm((center - camera)[:2]) - stroke.width_mm / 2000
            if (gap <= CAMERA_RESERVE_M + self.cfg.max_speed_m_s * MAX_TRACK_AGE_S
                    or predicted_camera_gap(r, self.target.cam_p_tcp, stroke.width_mm)
                    <= CAMERA_RESERVE_M + max(self.cfg.tol_m, .003)):
                self._pause_for_clearance("TCP 修正預測 D405 間距不足")
                return False
        self._q_cmd = candidate
        self._r_ref = reference
        return True

    def _tcp_step(
        self, det: Detection | None, now: float, dt: float, rotation: np.ndarray, position: np.ndarray
    ) -> None:
        """Follow the frozen axis using measured FK. No new RGB-D point may move the endpoint."""
        stroke = self._stroke
        cfg = self.cfg
        offset = position - stroke.start
        progress = float(offset @ stroke.axis)
        remaining = stroke.travel - progress
        drift = offset - progress * stroke.axis
        center = stroke.start + stroke.axis * stroke.travel
        camera = position + rotation @ self.target.cam_p_tcp
        to_center = (center - camera)[:2]
        self.camera_range_m = float(np.linalg.norm(to_center) - stroke.width_mm / 2000)
        end_gap = predicted_camera_gap(rotation, self.target.cam_p_tcp, stroke.width_mm)
        jaw = gripper_vertical_axis_error_deg(rotation)
        error = center - position
        self._last_err = float(np.linalg.norm(error))
        rec = dict(
            t=round(now, 3), frame=self._last_det_id, phase=self.phase.value, fusion="tcp" if self.fusion else "",
            tcp_plan_mm=round(stroke.travel * 1000, 2), tcp_done_mm=round(progress * 1000, 2),
            ex=round(float(error[0]), 4), ey=round(float(error[1]), 4),
            ex_mm=round(float(error[0]) * 1000, 3), ey_mm=round(float(error[1]) * 1000, 3),
            remaining_mm=round(remaining * 1000, 2), cross_mm=round(np.linalg.norm(drift) * 1000, 2),
            camera_range_mm=round(self.camera_range_m * 1000, 1), end_gap_mm=round(end_gap * 1000, 1),
            bottle_width_mm=round(stroke.width_mm, 1), tcp_z=round(float(position[2]), 4),
            pitch_deg=round(self.pitch_deg, 3), jaw_error_deg=round(jaw, 3), forward_mm_s=0.0,
        )
        self.trace.append(rec)
        if det is not None:
            if det.depth_m is None or det.depth_m.shape != (self.image_h, self.image_w):
                return self._pause_motion("缺少 D405 障礙物影格")
            if not self._check_foreground(det.depth_m):
                return
        if (self.camera_range_m <= CAMERA_RESERVE_M + cfg.max_speed_m_s * MAX_TRACK_AGE_S
                or end_gap <= CAMERA_RESERVE_M + max(cfg.tol_m, .003)):
            return self._pause_for_clearance("TCP 行程預測 D405 間距不足")
        if not rotation[2, 0] > 0 or remaining < -self._close_tol_m - 1e-12 or progress < -cfg.tol_m:
            return self._pause_motion("TCP 行程或手腕朝向異常")
        if self._plan is not None:
            self.waiting_for_track = False
            finished = self._plan.elapsed >= self._plan.duration
            if finished and self._arm_torque is not None:
                rec["tcp_error_mm"] = round(self._last_err * 1000, 3)
                if self._arm_torque.shape != (7,) or not np.isfinite(self._arm_torque).all():
                    self._close_lag_samples.clear()
                    self._plan.trim_progress.clear()
                    self._plan.settle_start = None
                    rec["trim_status"] = "motor_feedback"
                    self.reason = "WAIT TCP MOTOR FEEDBACK"
                    return
                rec.update({f"j{i}_nm": round(float(v), 4) for i, v in enumerate(self._arm_torque, 1)})
            self._play_stroke(now, dt, rec, jaw)
            if finished and rec.get("travel_wait") and det is not None:
                self._trim_endpoint(now, dt, remaining, float(np.linalg.norm(drift)), rotation, center, rec)
                if rec.get("travel_wait"):
                    rec["reason"] = self.reason
            elif not rec.get("travel_wait"):
                self._plan.settle_start = None
            return
        assert det is not None
        box = self._stroke_box(det, rotation, to_center)
        rec["locked"] = int(box is not None)
        if box is None:
            rec["track_wait"] = 1
            self._wait_for_track(now)
            return
        self._last_good_t = now
        self.waiting_for_track = False
        self.tracked = (det.frame_id, box)
        if self.fusion:
            view = finger_view(det.rgb, box.mask, rotation @ self.target.r_tcp_cam,
                               self.intr.fx, self.intr.fy, self.intr.cx, self.intr.cy)
            if view is not None:
                rec.update(pad_left_px=view.left, pad_right_px=view.right, pad_row=view.row,
                           margin_left_px=view.margins[0], margin_right_px=view.margins[1])
                if min(view.margins) < 2:
                    rec["pad_blocked"] = 1
                    return self._pause_motion("TCP 行程中夾指餘量不足")
        angle_error = max(abs(self.pitch_deg), jaw)
        cross = float(np.linalg.norm(drift))
        if not self._gripper_open_enough():
            rec["open_wait"] = 1
            return self._pause_motion("TCP 夾爪開度不足")
        if cross > TCP_RECOVERY_MAX_M:
            rec["cross_wait"] = 1
            return self._pause_motion("TCP 偏離直線超過 6 mm")
        threshold = .95 if self._waiting_for_wrist else AXIS_TOL_DEG
        if angle_error >= threshold - 1e-9:
            if not self._waiting_for_wrist:
                self._level_budget_deg = float(np.hypot(self.pitch_deg, jaw))
            self._waiting_for_wrist = True
            self._level_stroke(stroke, rotation, center, dt, rec)
            return
        if self._waiting_for_wrist:
            self._waiting_for_wrist = False
            self.reason = ""
        if cross > .001 or cross >= cfg.tol_m:
            self._recover_stroke_line(stroke, drift, center, dt, rec)
            return
        rec["grip_ready"] = 1
        _, commanded = self.model.fk(self._q_cmd)
        budget = stroke.travel - float((commanded - stroke.command_start) @ stroke.axis)
        arrived = self._last_err < cfg.tol_m and (remaining < 0.0008 or budget < 1e-5)
        if arrived or self.phase == Phase.CLOSE:
            # Alignment was already confirmed before locking the stroke.
            if self.phase != Phase.CLOSE:
                self._enter(Phase.CLOSE, now)
            self._confirm_close(now, rec, arrived)
            return
        rec["travel_wait"] = int(budget < 1e-5)
        # Bound commanded travel independently, even if encoders stop following.
        speed = min(cfg.forward_speed_m_s, cfg.gain * max(remaining, 0.), max(budget, 0.) / max(dt, 1e-6))
        rec["forward_mm_s"] = round(speed * 1000, 2)
        if speed > 0:
            self._apply_visual_velocity(speed * stroke.axis, self._q_cmd.copy(),
                                        (self._jaw_trim_deg, self._pitch_trim_deg), dt)

    def _confirm_close(self, now: float, rec: dict, ready: bool) -> None:
        """Recheck the target and encoder lag before the first close command."""
        if not ready or not self._gripper_open_enough():
            self._close_lag_samples.clear()
            self._enter(Phase.SERVO, now)
            self._settled = 0
            rec.update(realign=1, forward_mm_s=0.0)
            return
        errors = np.degrees(self._q_cmd - self._q_obs)
        magnitudes = np.abs(errors)
        worst = int(np.argmax(magnitudes))
        rec.update(lag_joint=worst + 1, lag_deg=round(float(magnitudes[worst]), 3))
        rec.update({f"joint{i}_lag_deg": round(float(error), 3) for i, error in enumerate(errors, 1)})
        outside_nominal = magnitudes > self.cfg.reach_tol_deg
        settled = not np.any(outside_nominal)
        blocking_joint = worst
        samples = self._close_lag_samples
        if self._plan is not None:
            limits = np.full(len(ARM_JOINTS), self.cfg.reach_tol_deg)
            for joint, limit in TCP_CLOSE_JOINT_MAX_DEG.items():
                limits[joint] = limit
            outside_limits = magnitudes > limits + 1e-9
            if np.any(outside_limits):
                samples.clear()
                settled = False
                blocking_joint = int(np.argmax(np.where(outside_limits, magnitudes, -np.inf)))
            else:
                samples.append(errors)
                spans = np.ptp(samples, axis=0) if len(samples) == samples.maxlen else None
                unstable = []
                for joint in TCP_CLOSE_JOINT_MAX_DEG:
                    stable = spans is not None and spans[joint] <= .1 + 1e-9
                    rec[f"close_j{joint + 1}_settled"] = int(stable)
                    if not stable:
                        unstable.append(joint)
                settled = not unstable
                if unstable:
                    blocking_joint = max(unstable, key=magnitudes.__getitem__)
        if settled:
            self.reason = ""
            self._reached = True
            self._close_t0 = now
            self._closed_at = None
            logger.info("[IBVS] %s，閉合夾爪", self.status())
        else:
            self.reason = f"WAIT JOINT{blocking_joint + 1} 跟隨誤差 {magnitudes[blocking_joint]:.2f}°"
            rec.update(reach_wait=1, forward_mm_s=0.0, reason=self.reason)

    def _lift_step(self, position: np.ndarray, dt: float, now: float) -> None:
        """Keep the grip closed and verify vertical travel before releasing control."""
        if self.contact_grip is None:
            self._grip_cmd = self.cfg.gripper_closed_deg
        self._lift_travel = float(position[2] - self._lift_start[2])
        _, commanded = self.model.fk(self._q_cmd)
        remaining = self.cfg.lift_m - (commanded[2] - self._lift_command_start[2])
        self.trace.append(dict(t=round(now, 3), phase="lift", tcp_z=round(float(position[2]), 5),
                               lift_mm=round(self._lift_travel * 1000, 2), lift_goal_mm=self.cfg.lift_m * 1000))
        if self._observed_grip < self._lift_grip - 8.:
            self.reason = "夾爪開度異常增加，暫停抬升及交接"
            self.trace[-1].update(grip_slip=1, reason=self.reason)
            return
        # Keep aiming for the requested lift. Once the nominal command finishes,
        # judge loaded FK travel independently of the millimetre-scale close tolerance.
        goal = self.cfg.lift_m
        if goal > 0 and self._lift_travel > 1.10 * goal + 1e-9:
            self.reason = "實測抬升超過目標 110%，暫停交接"
            self.trace[-1].update(lift_over=1, reason=self.reason)
            return
        if goal <= 0 or self._lift_travel >= goal - .0001 or (
            remaining <= .0001 and self._lift_travel >= .90 * goal - 1e-9
        ):
            self.reason = ""
            self._enter(Phase.DONE, now)
            return
        speed_limit = self.cfg.lift_speed_m_s
        if remaining <= .0001:
            # Under load the commanded stroke can finish several mm early in FK.
            # Bound the extra command and never chase a stalled arm.
            remaining += min(.006, .10 * goal)
            lag = self.cfg.lift_m - self._lift_travel
            if remaining <= .0001 or lag > .008:
                self.reason = "等待實測抬升到位"
                return
            self.reason = "低速補償抬升高度"
            self.trace[-1]["lift_correcting"] = 1
            speed_limit = min(speed_limit, .003)
        if dt > 0:
            speed = min(speed_limit, remaining / dt)
            self._apply_visual_velocity(WORLD_UP * speed, self._q_cmd.copy(),
                                        (self._jaw_trim_deg, self._pitch_trim_deg), dt)

    def _gripper_open_enough(self) -> bool:
        return self._observed_grip <= self._grip_cmd + self.cfg.gripper_open_tol_deg

    def _open_gripper(self, dt: float) -> bool:
        cfg = self.cfg
        target = cfg.gripper_open_deg
        if self._bottle_width_mm is not None:
            opening_mm = self._bottle_width_mm + cfg.gripper_clearance_mm
            target = float(np.clip(cfg.gripper_closed_deg - opening_mm * cfg.gripper_open_deg_per_mm,
                                   cfg.gripper_open_deg, cfg.gripper_closed_deg))
        # Do not squeeze a partially occluded bottle as its apparent width changes.
        target = min(target, self._grip_cmd)
        step = cfg.gripper_speed_deg_s * dt
        self._grip_cmd += float(np.clip(target - self._grip_cmd, -step, step))
        return abs(self._grip_cmd - target) <= 1e-6

    def _motor_target(self) -> np.ndarray:
        target = self._q_cmd.copy()
        target[JOINT6] += np.deg2rad(self._jaw_trim_deg)
        target[JOINT7] += np.deg2rad(self._pitch_trim_deg)
        return target

    def _command(self) -> dict:
        degrees = self.model.q_to_deg(self._motor_target())
        for joint, trim in ((JOINT6, self._jaw_trim_deg), (JOINT7, self._pitch_trim_deg)):
            if trim and not (
                self.model.lower_deg[joint] <= degrees[joint] <= self.model.upper_deg[joint]
            ):
                self._pause_motion(f"joint{joint + 1} 補償超出軟限位")
                degrees = self.model.q_to_deg(self._motor_target())
                break
        deg = self.model.clip_deg(degrees)
        # Intermittent range trips during the same wrist wait must not
        # repeatedly replace the frozen arm target with a sagging encoder pose.
        if not self.motion_paused and not (self._stroke is not None and self._waiting_for_wrist):
            self._frozen_at_measurement = False
        if self.trace and self.trace[-1]["t"] == round(self._clock, 3):
            self.trace[-1].update(
                grip_obs_deg=round(float(self._observed_grip), 3),
                grip_cmd_deg=round(float(self._grip_cmd), 3),
                joint6_obs_deg=round(float(self.model.q_to_deg(self._q_obs)[JOINT6]), 3),
                joint6_goal_deg=round(float(self.model.q_to_deg(self._q_cmd)[JOINT6]), 3),
                joint6_cmd_deg=round(float(deg[JOINT6]), 3),
                joint6_trim_deg=round(self._jaw_trim_deg, 3),
                nominal_pitch_deg=round(approach_pitch_deg(self.model.fk(self._q_cmd)[0]), 3),
                joint7_obs_deg=round(float(self.model.q_to_deg(self._q_obs)[JOINT7]), 3),
                joint7_goal_deg=round(float(self.model.q_to_deg(self._q_cmd)[JOINT7]), 3),
                joint7_cmd_deg=round(float(deg[JOINT7]), 3),
                joint7_trim_deg=round(self._pitch_trim_deg, 3),
                pitch_nudge_deg=round(self._pitch_nudge_deg, 4),
            )
        cmd = {f"{self.side}_{m}.pos": float(deg[i]) for i, m in enumerate(ARM_JOINTS)}
        cmd[f"{self.side}_gripper.pos"] = float(self._grip_cmd)
        return cmd


def gripper_vertical_axis_error_deg(rotation: np.ndarray) -> float:
    """Deviation of TCP Y from perpendicular to the vertical through the tracked point."""
    return float(np.degrees(np.arcsin(np.clip(abs(WORLD_UP @ rotation[:, 1]), 0, 1))))


def approach_pitch_deg(rotation: np.ndarray) -> float:
    """Signed elevation of TCP +Z above the world horizontal plane."""
    return float(np.degrees(np.arcsin(np.clip(rotation[2, 2], -1, 1))))


def predicted_camera_gap(rotation: np.ndarray, camera_tcp: np.ndarray, width_mm: float | None) -> float:
    """Lower bound along horizontal approach for an upright cylinder at the intended pinch center."""
    forward = rotation[:2, 2]
    length = np.linalg.norm(forward)
    if length < 1e-6 or width_mm is None or width_mm <= 0:
        return 0.0
    return float(-(rotation @ camera_tcp)[:2] @ (forward / length) - width_mm / 2000)
