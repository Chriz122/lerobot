"""Bottle grasping with wrist RGB-D feedback and a fixed takeover orientation."""
from __future__ import annotations

import enum
import json
import logging
from dataclasses import dataclass

import numpy as np

from .detector import Box, Detection, box_depth_m, mask_centroid
from .kinematics import ARM_JOINTS, ArmModel, rpy_to_matrix

logger = logging.getLogger(__name__)


class Phase(enum.Enum):
    IDLE = "idle"
    SERVO = "servo"
    DESCEND = "descend"
    CLOSE = "close"
    LIFT = "lift"
    DONE = "done"
    ABORTED = "aborted"


ACTIVE = {Phase.SERVO, Phase.DESCEND, Phase.CLOSE, Phase.LIFT}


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
    settle_detections: int = 3
    hold_if_stale_s: float = 0.3               # 這麼久沒有新偵測就停住
    lost_timeout_s: float = 1.5
    servo_timeout_s: float = 15.0
    max_lag_deg: float = 6.0                   # 命令角與實際角差距上限
    descend_speed_m_s: float = 0.02
    lift_m: float = 0.05                       # 交回 ACT 前往上抬多少：夾到後、或中止（跟丟、未收斂）時都會先抬
    lift_speed_m_s: float = 0.02
    reach_tol_deg: float = 1.0                 # 下降後等實際關節角追到命令這麼近才閉合
    reach_timeout_s: float = 2.0
    gripper_open_deg: float = -55.0
    gripper_closed_deg: float = 0.0
    gripper_open_deg_per_mm: float = 0.85
    gripper_speed_deg_s: float = 60.0
    close_hold_s: float = 1.0


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    def backproject(self, u: float, v: float, z: float) -> np.ndarray:
        return np.array([(u - self.cx) / self.fx * z, (v - self.cy) / self.fy * z, z])


EDGE_PX = 4
# 真機 TCP 座標：x = 夾爪上方（側向夾取時朝上）、y = 兩指張開方向、z = 接近軸。
# 腕部相機裝在夾爪上方、往下傾約 35°：影像往右 = TCP +y、影像往下 ≈ TCP -x，光軸 = 接近軸往 -x 傾 35°。
# 注意第三個值 90°：相機 x 軸（影像往右）是 TCP y，不是 TCP x（TCP x 朝上，舊的 -35 0 0 會把左右當成前後）。
NOMINAL_HANDEYE_RPY = (-35.0, 0.0, 90.0)
NOMINAL_CAM_P_TCP = (0.04, 0.0, -0.08)


@dataclass
class GeometricTarget:
    """Pregrasp point on the finger centerline, with camera pose relative to the pinch center."""
    u: float
    v: float
    depth_m: float
    image_wh: tuple[int, int]
    r_tcp_cam: np.ndarray
    cam_p_tcp: np.ndarray
    descent_m: float
    query: str
    require_mask: bool

    @property
    def descent_vector(self) -> np.ndarray:
        return np.array([0.0, 0.0, self.descent_m])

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
        self._bottle_width_mm: float | None = None
        self._last_good_t = 0.0
        self._v_tcp = np.zeros(3)
        self._v_tcp_t = 0.0
        self._settled = 0
        self._q_cmd: np.ndarray | None = None
        self._grip_cmd = 0.0
        self._phase_t0 = 0.0
        self._moved = 0.0
        self._last_err: float | None = None
        self._clock = 0.0          # 狀態機時間：每次 update 前進 dt（控制週期），與牆鐘無關
        self._lift_end = Phase.DONE  # 抬高完要進入的狀態：DONE（夾到）或 ABORTED（中止，先抬高再交回）
        self.trace: list[dict] = []   # 接手期間每次偵測的紀錄（診斷用，由策略寫成 CSV）
        self._last_log = -1e9

    @property
    def active(self) -> bool:
        return self.phase in ACTIVE

    def status(self) -> str:
        err = f" 誤差 {self._last_err * 1000:.0f}mm" if self._last_err is not None else ""
        return f"[{self.side}] {self.phase.value}{err} {self.reason}".rstrip()

    def update(self, obs_deg: np.ndarray, grip_deg: float, det: Detection | None, dt: float) -> dict | None:
        """每個控制週期呼叫。回傳此手臂要覆寫的命令 {joint_1..7, gripper: deg}；None 表示交給 ACT。"""
        self._clock += dt
        dt *= self.cfg.speed_scale
        now = self._clock
        new_det = det is not None and det.frame_id != self._last_det_id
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
            return None
        if not self.active:
            return None

        q_obs = self.model.deg_to_q(obs_deg)
        self._q_obs = q_obs
        if np.max(np.abs(np.degrees(self._q_cmd - q_obs))) > self.cfg.max_lag_deg:
            # 手臂沒跟上（碰撞、卡住）：命令拉回實際位置，暫停一拍
            self._q_cmd = q_obs.copy()
            return self._command()

        if self.phase == Phase.SERVO:
            self._servo_step(det if new_det else None, now, dt)
        elif self.phase == Phase.DESCEND:
            if self._open_gripper(dt):
                vec = self.target.descent_vector
                dist = float(np.linalg.norm(vec))
                self._move_tcp(vec, self.cfg.descend_speed_m_s, dist, dt, Phase.CLOSE, now)
        elif self.phase == Phase.CLOSE:
            # 先等手臂真的走到底（有重力時實際位置會落後命令），再閉合夾爪
            if not self._reached:
                lag = float(np.max(np.abs(np.degrees(self._q_cmd - q_obs))))
                if lag <= self.cfg.reach_tol_deg or now - self._phase_t0 > self.cfg.reach_timeout_s:
                    self._reached = True
                    self._close_t0 = now
                    # 實際 TCP 比命令少前進多少（沿下降方向）：關節落後幾度，換成夾爪少伸進去幾 mm
                    r_c, p_c = self.model.fk(self._q_cmd)
                    d_w = r_c @ (self.target.descent_vector / np.linalg.norm(self.target.descent_vector))
                    short_mm = float((p_c - self.model.fk(q_obs)[1]) @ d_w) * 1000
                    j = int(np.argmax(np.abs(self._q_cmd - q_obs)))
                    msg = (f"[IBVS] {self.side} 下降到底：實際比命令少往前 {short_mm:.0f} mm"
                           f"（關節最多落後 {lag:.1f}° @ joint_{j + 1}），閉合夾爪")
                    if lag > self.cfg.reach_tol_deg:
                        logger.warning(msg)
                    else:
                        logger.info(msg)
                return self._command()
            self._grip_cmd = min(self._grip_cmd + self.cfg.gripper_speed_deg_s * dt, self.cfg.gripper_closed_deg)
            if self._grip_cmd >= self.cfg.gripper_closed_deg and now - self._close_t0 > self.cfg.close_hold_s + 1.0:
                self._enter(Phase.LIFT, now)
        elif self.phase == Phase.LIFT:
            r_tcp, _ = self.model.fk(self._q_cmd)
            up_tcp = r_tcp.T @ np.array([0.0, 0.0, 1.0])       # 基座 +z 換到 TCP 座標
            self._move_tcp(up_tcp, self.cfg.lift_speed_m_s, self.cfg.lift_m, dt, self._lift_end, now)
            if self.phase == Phase.DONE:
                logger.info("[IBVS] %s 夾取並抬高 %.0f cm 完成，交回 ACT 搬運", self.side, self.cfg.lift_m * 100)
                return None
            if self.phase == Phase.ABORTED:
                logger.info("[IBVS] %s 已抬高 %.0f cm，交回 ACT", self.side, self.cfg.lift_m * 100)
                return None
        return self._command() if self.active else None

    # ------------------------------------------------------------------ 內部
    def _enter(self, phase: Phase, now: float, obs_deg: np.ndarray | None = None, grip_deg: float | None = None):
        self.phase = phase
        self._reached = False
        self._phase_t0 = now
        self._moved = 0.0
        if obs_deg is not None:
            self._q_cmd = self.model.deg_to_q(obs_deg)
            self._r_ref, self._takeover_position = self.model.fk(self._q_cmd)     # 接手當下的夾爪姿態，全程保持
            self._grip_cmd = float(grip_deg)
            self._last_good_t = now
            self._settled = 0
            self._v_tcp[:] = 0.0

    @property
    def aborting(self) -> bool:
        """已中止、正在抬高（抬完才交回 ACT）。"""
        return self.phase == Phase.LIFT and self._lift_end == Phase.ABORTED

    def _abort(self, reason: str) -> None:
        """中止：夾爪維持目前開合，先往上抬 lift_m 再交回 ACT（不讓 ACT 從貼著瓶子的位置接手）。"""
        self.reason = reason
        if self.active and self._q_cmd is not None and self.cfg.lift_m > 0:
            logger.warning("[IBVS] %s 中止：%s，先抬高 %.0f cm 再交回 ACT", self.side, reason, self.cfg.lift_m * 100)
            self._lift_end = Phase.ABORTED
            self._enter(Phase.LIFT, self._clock)
            return
        self.phase = Phase.ABORTED
        logger.warning("[IBVS] %s 中止：%s，交回 ACT", self.side, reason)

    def _candidates(
        self, det: Detection, min_score: float, specific_only: bool = False,
        reasons: list[str] | None = None,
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
                reason = "瓶身左右裁切"
            else:
                z = box_depth_m(det, b, center=self.feature(b))
                if z is not None:
                    out.append((b, z))
                    continue
                reason = "瓶身深度不足"
            if reasons is not None:
                reasons.append(reason)
        return out

    def feature(self, b: Box) -> np.ndarray:
        if b.mask is not None:
            return mask_centroid(b.mask)
        return b.center

    def _center_inside(self, b: Box) -> bool:
        c = self.feature(b)
        return EDGE_PX < c[0] < self.image_w - 1 - EDGE_PX and EDGE_PX < c[1] < self.image_h - 1 - EDGE_PX

    def _box_point_w(self, c: np.ndarray, z: float, q: np.ndarray) -> np.ndarray:
        """框中心 + 框內深度 -> 瓶子表面點（基座座標）。"""
        r_t, p_t = self.model.fk(q)
        return p_t + r_t @ bottle_in_tcp(self.intr, self.target.r_tcp_cam, self.target.cam_p_tcp, c[0], c[1], z)

    def _track_box(self, frame_id: int, box: Box, depth_m: float) -> None:
        self.tracked = (frame_id, box)
        # 框碰到左右邊界時，量到的只是可見部分，沿用最後一次完整寬度。
        if box.x0 <= EDGE_PX or box.x1 >= self.image_w - 1 - EDGE_PX:
            return
        width_mm = (box.x1 - box.x0) * depth_m * 1000.0 / self.intr.fx
        if np.isfinite(width_mm) and width_mm > 0:
            self._bottle_width_mm = float(width_mm)

    def _pick_locked(self, det: Detection, cands: list[tuple[Box, float]], q: np.ndarray,
                     gate_m: float) -> tuple[tuple[Box, float, np.ndarray] | None, float | None]:
        """從候選框裡只挑「鎖定的那支瓶子」：瓶子點離鎖定位置（水平）最近，且在 gate_m 以內。

        回傳 ((框, 深度, 框中心) 或 None, 最近的距離 m)。對上時鎖定位置稍微往新量測靠近。
        直立瓶子表面任何一點的水平位置都差不多，所以框被畫面上下切到、框中心上下移動都不影響。
        """
        best, best_d, best_p = None, None, None
        for b, z in cands:
            c = self.feature(b)
            p = self._box_point_w(c, z, q)
            d = float(np.linalg.norm((p - self._lock_w)[:2]))
            if best_d is None or d < best_d:
                best, best_d, best_p = (b, z, c), d, p
        if best is None or best_d > gate_m:
            return None, best_d
        self._lock_w = self._lock_w + self.cfg.lock_filter * (best_p - self._lock_w)
        self._track_box(det.frame_id, best[0], best[1])
        return best, best_d

    def position_error(self, c: np.ndarray, z: float, q: np.ndarray, box: Box) -> np.ndarray:
        """Translation from the pregrasp point to the estimated bottle axis in the base frame (m)."""
        r_t, p_t = self.model.fk(q)
        # D405 measures the near surface. Estimate the upright cylinder axis along the horizontal ray.
        ray = r_t @ self.target.r_tcp_cam @ self.intr.backproject(*c, z)
        surface = r_t @ self.target.cam_p_tcp + ray
        radius = box.size[0] * z / (2 * self.intr.fx)
        horizontal = ray.copy()
        horizontal[2] = 0
        axis = surface + radius * horizontal / max(np.linalg.norm(horizontal), 1e-6)
        error = axis - r_t @ self.target.descent_vector
        if box.y0 <= EDGE_PX or box.y1 >= self.image_h - 1 - EDGE_PX:
            # A vertically truncated silhouette has no observable midpoint.
            error[2] = self._takeover_position[2] - p_t[2] if self.active else 0.0
        return error

    def _check_trigger(self, det: Detection) -> Phase | None:
        cfg = self.cfg
        star = np.array([self.u_star, self.v_star])
        ok, reasons = [], []
        for b, z in self._candidates(det, cfg.trigger_score, specific_only=True, reasons=reasons):
            px = float(np.linalg.norm(self.feature(b) - star))
            if z > cfg.trigger_max_depth_m:
                reasons.append(f"太遠 {z * 100:.0f}cm")
            elif not self._center_inside(b) or px > cfg.trigger_max_px_from_target:
                reasons.append(f"離 s* {px:.0f}px")
            else:
                err = float(np.linalg.norm(self.position_error(self.feature(b), z, self._q_obs, b)))
                if err > cfg.trigger_max_error_m:
                    reasons.append(f"誤差 {err * 1000:.0f}mm 太大")
                else:
                    ok.append((b, z))
        if not ok:
            self.trigger_status = "、".join(reasons) or "未偵測到瓶子"
            self._streak = 0
            return None
        best = min(ok, key=lambda bz: np.linalg.norm(self.feature(bz[0]) - star))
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

    def _servo_step(self, det: Detection | None, now: float, dt: float) -> None:
        cfg = self.cfg
        timeout_s = cfg.servo_timeout_s / cfg.speed_scale
        if now - self._phase_t0 > timeout_s:
            return self._abort(f"{timeout_s:.0f} 秒內未收斂")
        self._open_gripper(dt)
        if det is not None:
            q_img = self._q_obs if self._q_obs is not None else self._q_cmd
            scored = [b for b in det.boxes if b.score >= cfg.track_score]
            cands = self._candidates(det, cfg.track_score)
            pick, lock_d = self._pick_locked(det, cands, q_img, cfg.track_gate_m)
            rec = {"t": round(now, 3), "frame": det.frame_id, "n_boxes": len(det.boxes),
                   "best_score": round(max((b.score for b in det.boxes), default=0.0), 3),
                   "n_scored": len(scored), "n_with_depth": len(cands), "locked": int(pick is not None),
                   "lock_d_mm": None if lock_d is None else round(lock_d * 1000, 1),
                   "depth_valid_frac": round(float((det.depth_m > 0.03).mean()), 3) if det.depth_m is not None else -1,
                   "tcp_z": round(float(self.model.fk(q_img)[1][2]), 4),
                   **dict(zip(("lock_x", "lock_y", "lock_z"), np.round(self._lock_w, 4).tolist()))}
            self.trace.append(rec)
            if pick is None:
                self._settled = 0
                self._v_tcp[:] = 0.0
            if pick is not None:
                box, z, c = pick
                self._last_good_t = now
                err = self.position_error(c, z, q_img, box)
                self._last_err = float(np.linalg.norm(err))
                rec.update(u=round(float(c[0]), 1), v=round(float(c[1]), 1), z=round(z, 4),
                           bottle_width_mm=None if self._bottle_width_mm is None else round(self._bottle_width_mm, 1),
                           ex=round(float(err[0]), 4), ey=round(float(err[1]), 4), ez=round(float(err[2]), 4))
                if now - self._last_log >= 0.5:
                    self._last_log = now
                    logger.info("[IBVS] %s 伺服：特徵 (%.0f, %.0f) 深度 %.1f cm｜水平誤差 %.0f mm、高度誤差 %+.0f mm",
                                self.side, c[0], c[1], z * 100, np.hypot(err[0], err[1]) * 1000, err[2] * 1000)
                if self._last_err < cfg.tol_m:
                    self._settled += 1
                    if self._settled >= cfg.settle_detections:
                        self._v_tcp[:] = 0.0
                        logger.info("[IBVS] %s 對準完成（誤差 %.1f mm），前進 %.1f cm", self.side,
                                    self._last_err * 1000, self.target.descent_m * 100)
                        return self._enter(Phase.DESCEND, now)
                else:
                    self._settled = 0
                v_w = cfg.gain * err
                speed = np.linalg.norm(v_w)
                if speed > cfg.max_speed_m_s:
                    v_w *= cfg.max_speed_m_s / speed
                r_t, _ = self.model.fk(self._q_cmd)
                self._v_tcp = r_t.T @ v_w
                self._v_tcp_t = now
            elif now - self._last_log >= 0.5:
                self._last_log = now
                far = "" if lock_d is None else f"，最近的框離鎖定的瓶子 {lock_d * 100:.1f} cm > {cfg.track_gate_m * 100:.0f} cm"
                logger.info("[IBVS] %s 伺服：這幀沒有鎖定的瓶子（框 %d 個、分數夠 %d、有深度 %d%s）",
                            self.side, len(det.boxes), len(scored), len(cands), far)
        if now - self._last_good_t > cfg.lost_timeout_s:
            return self._abort("瓶子跟丟")
        if now - self._v_tcp_t > cfg.hold_if_stale_s:
            self._v_tcp[:] = 0.0
        if np.any(self._v_tcp):
            self._step_tcp(self._v_tcp * dt)

    def _move_tcp(self, direction_tcp: np.ndarray, speed: float, distance: float, dt: float,
                  next_phase: Phase, now: float) -> None:
        step = min(speed * dt, distance - self._moved)
        if step > 0:
            self._step_tcp(direction_tcp / np.linalg.norm(direction_tcp) * step)
            self._moved += step
        if self._moved >= distance - 1e-6:
            self._enter(next_phase, now)

    def _step_tcp(self, v_tcp: np.ndarray) -> None:
        """Translate in TCP coordinates while holding the wrist orientation at takeover."""
        rot = 0.3 * self.cfg.speed_scale * self.model.orientation_error(self._q_cmd, self._r_ref)
        dq = self.model.tcp_twist_to_dq(self._q_cmd, np.concatenate([v_tcp, rot]))
        deg = self.model.q_to_deg(self._q_cmd + dq)
        self._q_cmd = self.model.deg_to_q(self.model.clip_deg(deg))

    def _open_gripper(self, dt: float) -> bool:
        cfg = self.cfg
        target = cfg.gripper_open_deg
        if self._bottle_width_mm is not None:
            target = float(np.clip(cfg.gripper_closed_deg - self._bottle_width_mm * cfg.gripper_open_deg_per_mm,
                                   cfg.gripper_open_deg, cfg.gripper_closed_deg))
        step = cfg.gripper_speed_deg_s * dt
        self._grip_cmd += float(np.clip(target - self._grip_cmd, -step, step))
        return abs(self._grip_cmd - target) <= 1e-6

    def _command(self) -> dict:
        deg = self.model.clip_deg(self.model.q_to_deg(self._q_cmd))
        cmd = {f"{self.side}_{m}.pos": float(deg[i]) for i, m in enumerate(ARM_JOINTS)}
        cmd[f"{self.side}_gripper.pos"] = float(self._grip_cmd)
        return cmd
