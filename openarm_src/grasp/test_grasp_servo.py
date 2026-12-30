"""ibvs_assist 夾取狀態機的離線閉迴路測試（真實 URDF 運動學 + 合成腕部相機，不需硬體）。

執行：PYTHONPATH=$HOME/lerobot pytest openarm_src/grasp/test_grasp_servo.py
"""
import json
import os

import numpy as np
import pytest

pytest.importorskip("pinocchio")
if not os.environ.get("OPENARM_URDF"):
    pytest.skip("需要 OPENARM_URDF", allow_module_level=True)

from openarm_src.grasp.detector import Box, Detection  # noqa: E402
from openarm_src.grasp.kinematics import ArmModel, rpy_to_matrix  # noqa: E402
from openarm_src.grasp.pinn import Stable13  # noqa: E402
from openarm_src.grasp.servo import (  # noqa: E402
    ArmGraspServo,
    approach_pitch_deg,
    predicted_camera_gap,
    GeometricTarget,
    gripper_vertical_axis_error_deg,
    Intrinsics,
    Phase,
    ServoConfig,
)

HERE = os.path.dirname(os.path.abspath(__file__))
INTR = Intrinsics(215.0, 215.0, 212.0, 120.0)
WH = (424, 240)
# 真機 TCP 座標：x = 夾爪上方（側向夾取時朝上）、y = 兩指張開方向、z = 接近軸。相機裝在夾爪上方往下傾約 35°：
# 合成相機與名義安裝角相差 3°。
CAM_P = np.array([0.04, 0.0, -0.08])          # 相機在 TCP 座標的位置
CAM_R = rpy_to_matrix([-35.0, 0.0, 93.0])
APPROACH = np.array([0.0, 0.0, 1.0])
DESCENT = 0.10


def home_q(model: ArmModel) -> np.ndarray:
    with open(os.path.join(HERE, "..", "reset.json"), encoding="utf-8") as f:
        wp = json.load(f)["waypoints"][-1]
    return model.deg_to_q([wp[f"{model.side}_joint_{i}.pos"] for i in range(1, 8)])


def side_grasp_q(model: ArmModel) -> np.ndarray:
    """側向夾取姿態，夾爪水平朝前、TCP x 朝上。"""
    q = home_q(model)
    _, p_des = model.fk(q)
    p_des = p_des - np.array([0.0, 0.0, 0.055])
    yaw = np.radians(0.0)
    a = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    x = np.array([0.0, 0.0, 1.0])
    r_des = np.column_stack([x, np.cross(a, x), a])
    for _ in range(400):
        r, p = model.fk(q)
        twist = np.concatenate([0.5 * (r.T @ (p_des - p)), 0.5 * model.orientation_error(q, r_des)])
        q = q + model.tcp_twist_to_dq(q, twist, damping=0.01)
    return q


def move_tcp(model, q, delta, n=50):
    for _ in range(n):
        q = q + model.tcp_translation_to_dq(q, delta / n, damping=1e-3)
    return q


def camera_point(model, q, p_world):
    r, p = model.fk(q)
    return CAM_R.T @ (r.T @ (p_world - p) - CAM_P)


BOTTLE_R, BOTTLE_H = 0.033, 0.22   # 瓶子半徑、高度；夾取點在瓶身中段（瓶底上方 BOTTLE_H/2）


def project(model, q, p_world):
    pc = camera_point(model, q, p_world)
    return np.array([INTR.cx + INTR.fx * pc[0] / pc[2], INTR.cy + INTR.fy * pc[1] / pc[2]]), pc[2]


def make_detection(model, q, p_world, fid, *, wide: bool = False):
    """瓶子 = 以夾取點為中心的直立圓柱；框 = 圓柱外緣點投影的外接框，超出畫面就裁切（與 OWLv2 相同）。"""
    _, z = project(model, q, p_world)
    pts = []
    for dz in (-BOTTLE_H / 2, BOTTLE_H / 2):
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            uv, zz = project(model, q, p_world + np.array([BOTTLE_R * np.cos(a), BOTTLE_R * np.sin(a), dz]))
            if zz > 0.02:
                pts.append(uv)
    pts = np.array(pts)
    if len(pts) == 0:
        return Detection("wrist_left", fid, 0.0, [], None, (WH[1], WH[0]))
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    x0, x1 = np.clip([x0, x1], 0, WH[0] - 1)
    y0, y1 = np.clip([y0, y1], 0, WH[1] - 1)
    # D405 在框中心量到的是「那一段瓶身」的深度：找投影最接近框中心的瓶軸點，深度取它（減去半徑，打在表面）
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    hs = np.linspace(-BOTTLE_H / 2, BOTTLE_H / 2, 89)
    proj = [project(model, q, p_world + np.array([0.0, 0.0, h])) for h in hs]
    k = int(np.argmin([np.linalg.norm(uv - c) for uv, _ in proj]))
    depth = np.full((WH[1], WH[0]), proj[k][1] - BOTTLE_R, dtype=np.float32)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return Detection("wrist_left", fid, 0.0, [], depth, (WH[1], WH[0]))
    if not wide:
        # A tight detection at the measured depth, not the full perspective silhouette.
        half = INTR.fx * BOTTLE_R / depth[0, 0]
        x0, x1 = max(0, c[0] - half), min(WH[0] - 1, c[0] + half)
    return Detection("wrist_left", fid, 0.0, [Box(x0, y0, x1, y1, 0.5)], depth, (WH[1], WH[0]))


@pytest.fixture(scope="module")
def setup():
    model = ArmModel("left")
    q_grasp = side_grasp_q(model)
    _, p_grasp = model.fk(q_grasp)
    q_start = move_tcp(model, q_grasp, -APPROACH * DESCENT)
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    return model, q_grasp, p_grasp, q_start, target


def check_idle(servo: ArmGraspServo, model: ArmModel, q: np.ndarray, p_grasp: np.ndarray) -> None:
    for frame in range(30):
        det = make_detection(model, q, p_grasp, frame)
        assert servo.update(model.q_to_deg(q), -20.0, det, 1 / 30) is None
        assert servo.phase == Phase.IDLE


def test_servo_waits_until_bottle_is_close(setup):
    model, _, p_grasp, q_start, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig(trigger_max_depth_m=0.05))
    check_idle(servo, model, q_start, p_grasp)
    assert servo.phase == Phase.IDLE                    # 太遠不接手


def test_observe_only_never_commands(setup):
    model, _, p_grasp, q_start, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig(), observe_only=True)
    for k in range(30):
        assert servo.update(model.q_to_deg(q_start), -20.0, make_detection(model, q_start, p_grasp, k + 1),
                            1 / 30) is None


def test_lost_bottle_before_approach_waits_without_lifting_or_handback(setup) -> None:
    model, _, p_grasp, q_start, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    q = move_tcp(model, q_start, np.array([0.0, -0.03, 0.0]))     # 瓶子偏一邊（TCP y = 左右）
    for k in range(5):
        cmd = servo.update(model.q_to_deg(q), -20.0, make_detection(model, q, p_grasp, k + 1), 1 / 30)
        if cmd is not None:
            q = model.deg_to_q([cmd[f"left_joint_{i}.pos"] for i in range(1, 8)])
    assert servo.active
    empty = Detection("wrist_left", 99, 0.0, [], None, (WH[1], WH[0]))
    lock = servo._lock_w.copy()
    for _ in range(300):
        empty.frame_id += 1
        assert servo.update(model.q_to_deg(q), -20.0, empty, 1 / 30) == cmd
    assert servo.waiting_for_track and servo.phase == Phase.SERVO
    np.testing.assert_array_equal(servo._lock_w, lock)
    det = make_detection(model, q, p_grasp, empty.frame_id + 1)
    servo.update(model.q_to_deg(q), -20.0, det, 1 / 30)
    assert not servo.waiting_for_track and servo.trace[-1]["locked"] == 1


def test_no_trigger_when_bottle_out_of_view(setup):
    model, _, p_grasp, q_start, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    q = move_tcp(model, q_start, np.array([-0.3, 0.0, 0.0]))     # 往下 30 cm（TCP -x），瓶子在畫面之外
    assert not make_detection(model, q, p_grasp, 1).boxes
    check_idle(servo, model, q, p_grasp)
    assert servo.phase == Phase.IDLE


@pytest.mark.parametrize("wide", [False, True])
def test_waits_for_arm_to_reach_before_closing(setup, wide: bool):
    """手臂落後命令時（重力、追蹤落後），要等追上才閉合夾爪。"""
    model, _, p_grasp, q_start, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    q, grip, fid = q_start.copy(), -20.0, 0
    lagging = True
    for k in range(2000):
        det = None
        if k % 2 == 0:
            fid += 1
            det = make_detection(model, q, p_grasp, fid, wide=wide)
        cmd = servo.update(model.q_to_deg(q), grip, det, 1 / 30)
        if wide and servo.motion_paused:
            assert "預測終點" in servo.reason
            assert servo._advance_anchor is None
            return
        if cmd is None:
            continue
        q_cmd = model.deg_to_q([cmd[f"left_joint_{i}.pos"] for i in range(1, 8)])
        if servo.phase == Phase.CLOSE and lagging:
            q = q + 0.05 * (q_cmd - q)                 # 很慢才追上
            if np.max(np.abs(np.degrees(q_cmd - q))) < 0.5:
                lagging = False
            assert cmd["left_gripper.pos"] == pytest.approx(grip), "手臂還沒到位就開始閉合"
        else:
            q = q_cmd
        grip = cmd["left_gripper.pos"]
        if servo.phase == Phase.LIFT:
            break
    assert not wide and servo.phase == Phase.LIFT and not lagging


def test_gripper_opening_uses_depth_scaled_bottle_width(setup):
    model, _, _, _, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig(gripper_clearance_mm=0))
    servo._track_box(1, Box(20, 20, 60, 90, 0.9), INTR.fx / 1000)
    assert not servo._open_gripper(0.1)
    assert servo._grip_cmd == pytest.approx(-6.0)
    assert servo._open_gripper(1.0)
    assert servo._grip_cmd == pytest.approx(-34.0)
    servo._track_box(2, Box(20, 20, 100, 90, 0.9), INTR.fx / 2000)
    assert servo._open_gripper(1.0)
    assert servo._grip_cmd == pytest.approx(-34.0)
    servo._track_box(3, Box(0, 20, 25, 90, 0.9), INTR.fx / 1000)
    assert servo._open_gripper(1.0)
    assert servo._grip_cmd == pytest.approx(-34.0)
    servo._track_box(4, Box(20, 20, 120, 90, 0.9), INTR.fx / 1000)
    assert servo._open_gripper(1.0)
    assert servo._grip_cmd == pytest.approx(-55.0)


def test_gripper_leaves_clearance_within_open_limit(setup) -> None:
    model, _, _, _, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    servo._bottle_width_mm = 57
    assert servo._open_gripper(1.0)
    assert servo._grip_cmd == pytest.approx(-53.55)
    servo._bottle_width_mm = 62.6
    assert servo._open_gripper(1.0)
    assert servo._grip_cmd == pytest.approx(-55)


def test_tracks_only_locked_bottle_not_nearby_distractor(setup):
    """20261123_193345 右臂：目標漏偵測的那幾幀，附近另一個框（像素上很近、實際上是別支瓶子）被當成目標，
    一路跳過去跟丟。鎖定基座座標的瓶子位置後，只追同一支瓶子。"""
    model, _, p_grasp, q_start, target = setup
    cfg = ServoConfig()
    servo = ArmGraspServo("left", model, target, INTR, WH, cfg)
    r_t, _ = model.fk(q_start)
    up = np.array([0.0, 0.0, 1.0])
    x_h = r_t @ CAM_R[:, 0]
    x_h -= (x_h @ up) * up
    a_h = r_t @ APPROACH
    a_h -= (a_h @ up) * up
    # 別支瓶子：往右 3 cm、往後 8 cm（實際相距約 8.5 cm，畫面上卻在舊的 64 px 像素門檻內）
    p_other = p_grasp + 0.03 * x_h / np.linalg.norm(x_h) + 0.08 * a_h / np.linalg.norm(a_h)

    def detect(q, fid):
        d_t = make_detection(model, q, p_grasp, fid)
        d_o = make_detection(model, q, p_other, fid)
        depth = np.zeros((WH[1], WH[0]), np.float32)
        boxes = []
        if d_t.boxes:
            b = d_t.boxes[0]
            depth[int(b.y0):int(b.y1) + 1, int(b.x0):int(b.x1) + 1] = d_t.depth_m[0, 0]
            if fid % 3 or not servo.active:            # 接手後，目標每 3 幀漏偵測一次
                boxes.append(b)
        if d_o.boxes:
            b = d_o.boxes[0]
            c = b.center
            hw = b.size * 0.3 / 2 + 1
            depth[int(c[1] - hw[1]):int(c[1] + hw[1]) + 1, int(c[0] - hw[0]):int(c[0] + hw[0]) + 1] = \
                d_o.depth_m[0, 0]
            boxes.append(Box(b.x0, b.y0, b.x1, b.y1, 0.6, label=1))   # 一般 "bottle"，觸發時不認
        return Detection("wrist_left", fid, 0.0, boxes, depth, (WH[1], WH[0]))

    q = move_tcp(model, q_start, np.array([0.03, 0.0, 0.0]))
    uv_t, _ = project(model, q, p_grasp)
    uv_o, _ = project(model, q, p_other)
    assert np.linalg.norm(uv_t - uv_o) < 0.15 * WH[0]   # 確實落在舊的像素門檻內
    grip, fid, q_desc = -20.0, 0, None
    for k in range(900):
        det = None
        if k % 2 == 0:
            fid += 1
            det = detect(q, fid)
        cmd = servo.update(model.q_to_deg(q), grip, det, 1.0 / 30.0)
        if cmd is not None:
            q = model.deg_to_q([cmd[f"left_joint_{i}.pos"] for i in range(1, 8)])
            grip = cmd["left_gripper.pos"]
        if servo.phase == Phase.CLOSE and q_desc is None:
            q_desc = q.copy()
        if servo.phase == Phase.DONE:
            break
    # Missing every third detection prevents three consecutive confirmations.
    assert servo.phase == Phase.SERVO and servo._clock > 15
    assert q_desc is None
    detections = [r for r in servo.trace if "frame" in r]
    assert any(r["locked"] for r in detections)
    assert all(not r["locked"] for r in detections if r["frame"] % 3 == 0)
    assert all(r.get("lock_d_mm") is None or not r.get("locked") or r["lock_d_mm"] < 40 for r in servo.trace)


@pytest.mark.parametrize("offset", [[0.012, 0.025, -0.018], [0.04, 0, 0], [0, -0.02, 0.02], [-0.01, -0.03, 0.02]])
def test_teach_free_mask_feedback_and_handback(setup, offset: list[float]) -> None:
    model, _, p_grasp, q_start, _ = setup
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, True)
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    q = move_tcp(model, q_start, np.array(offset))
    initial_rotation, _ = model.fk(q)
    grip = -20.0
    at_close = None
    for frame in range(550):
        rotation, position = model.fk(q)
        camera = position + rotation @ target.cam_p_tcp
        direction = p_grasp - camera
        direction[2] = 0
        surface = p_grasp - BOTTLE_R * direction / np.linalg.norm(direction)
        x, y, z = target.r_tcp_cam.T @ (rotation.T @ (surface - position) - target.cam_p_tcp)
        u, v = round(INTR.cx + INTR.fx * x / z), round(INTR.cy + INTR.fy * y / z)
        half = INTR.fx * BOTTLE_R / z
        mask = np.zeros(WH[::-1], dtype=bool)
        mask[max(0, v - 10):max(0, v + 11), max(0, u - 10):max(0, u + 11)] = True
        depth = np.where(mask, z, 1.0)
        box = Box(u-half, v-12, u+half, v+24, 0.9, mask=mask)
        det = Detection("wrist_left", frame, 0, [box], depth, mask.shape)
        if frame == 0:
            np.testing.assert_allclose(servo.feature(box), [u, v])
        cmd = servo.update(model.q_to_deg(q), grip, det, 1 / 30)
        if cmd:
            q = model.deg_to_q([cmd[f"left_joint_{i}.pos"] for i in range(1, 8)])
            grip = cmd["left_gripper.pos"]
        if servo.phase == Phase.CLOSE and at_close is None:
            at_close = model.fk(q)
        if servo.phase == Phase.DONE:
            break
    assert servo.phase == Phase.DONE, servo.status()
    assert at_close is not None
    np.testing.assert_allclose(at_close[0], initial_rotation, atol=0.003)
    assert np.linalg.norm(at_close[1] - p_grasp) < 0.006
    assert model.fk(q)[1][2] - at_close[1][2] > servo.cfg.lift_m - 0.01
    assert grip == pytest.approx(0.0)
    assert servo.update(model.q_to_deg(q), grip, det, 1 / 30) is None


def test_teach_free_rejects_missing_masks_and_holds_height_when_cropped(setup) -> None:
    model, _, _, q, _ = setup
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, True)
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    depth = np.full(WH[::-1], 0.15)
    box = Box(180, 0, 245, 150, 0.9)
    det = Detection("wrist_left", 1, 0, [box], depth, depth.shape)
    assert not servo._candidates(det, 0.25)
    box.mask = np.zeros_like(depth, dtype=bool)
    assert not servo._candidates(det, 0.25)
    box.mask[:150, 180:245] = True
    assert servo._candidates(det, 0.25)
    servo._enter(Phase.SERVO, 0, model.q_to_deg(q), -20)
    assert servo.position_error(servo.feature(box), 0.15, q, box)[2] == pytest.approx(0)


@pytest.mark.parametrize("roll", [-90, -25, -15, -5.1, -5, -4.9, -1.01, -1, -0.99, 0, 0.99, 1, 1.01, 4.9, 5, 5.1, 14.9, 15, 35, 90])
def test_wrist_axis_gate(setup, monkeypatch: pytest.MonkeyPatch, roll: float) -> None:
    model, _, _, q, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    rotation = rpy_to_matrix([0, -90, 0]) @ rpy_to_matrix([0, 0, roll])
    monkeypatch.setattr(model, "fk", lambda _: (rotation, np.zeros(3)))
    servo._enter(Phase.SERVO, 0, model.q_to_deg(q), servo.cfg.gripper_open_deg)
    servo._q_obs = q
    assert servo._level_jaws(q, 1 / 30) == (abs(roll) < 1)


def test_track_vertical_projection(setup) -> None:
    model, _, _, q, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    servo._q_obs = q
    rotation, _ = model.fk(q)
    point = np.array([275.0, 93.0])
    xyz = INTR.backproject(*point, 0.22)
    above = xyz + (rotation @ target.r_tcp_cam).T @ np.array([0.0, 0.0, 0.04])
    projected = above[:2] / above[2] * [INTR.fx, INTR.fy] + [INTR.cx, INTR.cy]
    expected = projected - point
    np.testing.assert_allclose(servo.projected_world_up(point), expected / np.linalg.norm(expected))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("angle", [-18, 18])
def test_joint6_only_for_jaw_leveling(side: str, angle: float) -> None:
    model = ArmModel(side)
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo(side, model, target, INTR, WH, ServoConfig())
    initial = np.array([0., 0., 0., 10., 0., angle, 12.])
    grip = servo.cfg.gripper_open_deg
    servo._enter(Phase.SERVO, 0, initial, grip)
    obs = initial.copy()
    for _ in range(40):
        rotation, _ = model.fk(model.deg_to_q(obs))
        error = gripper_vertical_axis_error_deg(rotation)
        servo._q_obs = model.deg_to_q(obs)
        if servo._level_jaws(servo._q_obs, 1 / 30):
            assert error < 1
            break
        cmd = model.q_to_deg(servo._q_cmd)
        np.testing.assert_allclose(np.delete(cmd, 5), np.delete(initial, 5), atol=1e-9)
        assert 0 < abs(cmd[5] - obs[5]) <= 1.000001
        obs = cmd
    else:
        pytest.fail("joint6 did not converge")


def test_joint6_unreachable_holds_position() -> None:
    model = ArmModel("right")
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo("right", model, target, INTR, WH, ServoConfig())
    obs = np.array([0., 60., 0., 10., 0., 0., 0.])
    grip = servo.cfg.gripper_open_deg
    servo._enter(Phase.SERVO, 0, obs, grip)
    servo._q_obs = model.deg_to_q(obs)
    assert not servo._level_jaws(servo._q_obs, 1 / 30)
    assert servo._advance_anchor is None
    assert "joint6 限位" in servo.reason
    np.testing.assert_allclose(model.q_to_deg(servo._q_cmd), obs)


def start_approach(setup) -> tuple[ArmGraspServo, np.ndarray, Detection]:
    model, _, p, q, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    obs = model.q_to_deg(q)
    servo._enter(Phase.SERVO, 0, obs, servo.cfg.gripper_open_deg)
    det = make_detection(model, q, p, 1)
    det.boxes[0].x0, det.boxes[0].x1 = INTR.cx - 40, INTR.cx + 40
    servo._lock_w = servo._box_point_w(det.boxes[0].center, det.depth_m[0, 0], q)
    return servo, obs, det


def test_forward_velocity_pauses_when_joint6_drifts(setup) -> None:
    servo, obs, det = start_approach(setup)
    grip = servo.cfg.gripper_open_deg
    servo.update(obs, grip, det, 1 / 30)
    assert servo.trace[-1]["forward_mm_s"] > 0
    aligned = servo.model.q_to_deg(servo._q_cmd)
    drifted = aligned.copy()
    drifted[5] += 2
    det.frame_id += 1
    servo.update(drifted, grip, det, 1 / 30)
    assert servo.trace[-1]["forward_mm_s"] == 0
    for _ in range(servo.cfg.settle_detections):
        det.frame_id += 1
        servo.update(aligned, grip, det, 1 / 30)
    assert servo.trace[-1]["forward_mm_s"] > 0


@pytest.mark.parametrize("angle", [-43, -41, -39, -36])
def test_joint7_levels_while_lowering(angle: float) -> None:
    model = ArmModel("right")
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo("right", model, target, INTR, WH, ServoConfig())
    obs = np.array([0., 0., 0., 50., 0., 0., 40. + angle])
    servo._enter(Phase.SERVO, 0, obs, -20)
    q = model.deg_to_q(obs)
    rotation, position = model.fk(q)
    assert approach_pitch_deg(rotation) == pytest.approx(angle, abs=.01)
    assert predicted_camera_gap(rotation, target.cam_p_tcp, 60) < .015
    point = position + rotation @ (target.cam_p_tcp + target.r_tcp_cam @ INTR.backproject(212, 16, .2025))
    servo._lock_w = point
    start_z = position[2]
    simultaneous = 0
    for frame in range(240):
        rotation, position = model.fk(q)
        x, y, z = target.r_tcp_cam.T @ (rotation.T @ (point - position) - target.cam_p_tcp)
        u, v = INTR.cx + INTR.fx*x/z, INTR.cy + INTR.fy*y/z
        det = Detection("wrist_right", frame, 0, [Box(u-35, v-10, u+35, v+10, .9)], np.full(WH[::-1], z))
        cmd = servo.update(model.q_to_deg(q), -20, det, 1 / 30)
        if abs(approach_pitch_deg(rotation)) < 1:
            assert predicted_camera_gap(rotation, target.cam_p_tcp, 60) > .048
            break
        assert servo.phase == Phase.SERVO
        degrees = np.array([cmd[f"right_joint_{i}.pos"] for i in range(1, 8)])
        assert abs(degrees[6] - model.q_to_deg(q)[6]) <= .40001
        q = model.deg_to_q(degrees)
        new_rotation, new_position = model.fk(q)
        if new_position[2] < position[2] - .0001 and approach_pitch_deg(new_rotation) > approach_pitch_deg(rotation):
            simultaneous += 1
    else:
        pytest.fail(servo.status())
    assert simultaneous > 30
    assert start_z - position[2] > .030


@pytest.mark.parametrize("fault", ["depth", "lost", "missing", "stale", "other", "duplicate"])
def test_approach_resumes_only_after_fresh_locked_detection(setup, fault: str) -> None:
    servo, obs, det = start_approach(setup)
    grip = servo.cfg.gripper_open_deg
    cmd = servo.update(obs, grip, det, 1 / 30)
    assert servo.trace[-1]["forward_mm_s"] > 0
    lock, anchor = servo._lock_w.copy(), servo._advance_anchor.copy()
    for _ in range(90):
        if fault != "duplicate":
            det.frame_id += 1
        bad = det
        if fault == "depth":
            bad = Detection("wrist_left", det.frame_id, 0, det.boxes, np.zeros_like(det.depth_m))
        elif fault == "lost":
            bad = Detection("wrist_left", det.frame_id, 0, [], None)
        elif fault == "other":
            bad = Detection("wrist_left", det.frame_id, 0, det.boxes, det.depth_m + .1)
        elif fault == "missing":
            bad = None
        assert servo.update(obs, grip, bad, 1 / 30, .2 if fault == "stale" else 0) == cmd
    assert servo.phase == Phase.SERVO and servo.waiting_for_track
    np.testing.assert_array_equal(servo._lock_w, lock)
    np.testing.assert_array_equal(servo._advance_anchor, anchor)
    det.frame_id += 1
    servo.update(obs, grip, det, 1 / 30)
    assert not servo.waiting_for_track and servo.trace[-1]["forward_mm_s"] > 0


def test_d405_obstacle_waits_without_motion_or_handback(setup) -> None:
    servo, obs, det = start_approach(setup)
    servo._advance_anchor = servo._lock_w[:2].copy()
    clear = det.depth_m.copy()
    det.depth_m[30:50, 5:15] = .032
    for _ in range(60):
        det.frame_id += 1
        cmd = servo.update(obs, -55, det, 1 / 30)
        assert cmd is not None and servo.motion_paused
    np.testing.assert_allclose(servo.model.q_to_deg(servo._q_cmd), obs, atol=1e-8)
    det.depth_m = clear
    assert servo.update(obs, -55, det, 1 / 30) == cmd
    assert servo.motion_paused
    det.frame_id += 1
    servo.update(obs, -55, det, 1 / 30)
    assert not servo.motion_paused and servo.trace[-1]["forward_mm_s"] > 0


def test_d405_refuses_pitch_change_close_to_surface() -> None:
    model = ArmModel("right")
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo("right", model, target, INTR, WH, ServoConfig())
    obs = np.array([0., 0., 0., 50., 0., 0., -1.])
    servo._enter(Phase.SERVO, 0, obs, -20)
    box = Box(180, 60, 244, 100, .9)
    servo._lock_w = servo._box_point_w(box.center, .16, model.deg_to_q(obs))
    det = Detection("wrist_right", 1, 0, [box], np.full(WH[::-1], .16))
    servo.update(obs, -20, det, 1 / 30)
    assert servo.motion_paused and "80 mm" in servo.reason


def near_pitch_excursion() -> tuple[ArmGraspServo, np.ndarray, Detection]:
    """Approximate the wrist view and pitch at frame 361 of 20261227_233950."""
    model = ArmModel("right")
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo("right", model, target, INTR, WH, ServoConfig())
    obs = np.array([-35., 0., 0., 100., 0., 0., 25.])
    servo._enter(Phase.SERVO, 0, obs, -55)
    servo._pitch_trim_deg = 2
    obs[6] -= 1.02
    box = Box(145, 0, 279, 210, .9)
    servo._lock_w = servo._box_point_w(box.center, .0916, model.deg_to_q(obs))
    servo._advance_anchor = servo._lock_w[:2].copy()
    det = Detection("wrist_right", 361, 0, [box], np.full(WH[::-1], .0916))
    return servo, obs, det


def test_depth_spikes_do_not_move_lock_or_latch_stop() -> None:
    """Use depths and estimated widths from 20261228_001306, frames 400–403."""
    servo, obs, det = near_pitch_excursion()
    for frame, depth, width, pitch, pause in [
        (400, .0731, 53.2, -.816, False),
        (401, .0961, 70.0, -.854, True),
        (402, .0709, 52.4, -1.192, False),
        (403, .1019, 76.4, -1.098, True),
        (404, .0709, 52.4, -.82, False),  # synthetic recovery
    ]:
        obs[6] = 25 + pitch
        det.frame_id = frame
        det.depth_m.fill(depth)
        half = INTR.fx * width / (2000 * depth)
        det.boxes = [Box(210 - half, 0, 210 + half, 218, .95)]
        lock = servo._lock_w.copy()
        previous = servo._motor_target()
        old_width = servo._bottle_width_mm
        servo.update(obs, -55, det, 1 / 30)
        assert servo.phase == Phase.SERVO and servo.motion_paused == pause, servo.status()
        if pause:
            np.testing.assert_array_equal(servo._lock_w, lock)
            np.testing.assert_array_equal(servo._motor_target(), previous)
            assert servo._bottle_width_mm == old_width
            assert servo.trace[-1]["forward_mm_s"] == 0
            assert servo.trace[-1]["joint7_trim_deg"] == 2
        if frame == 403:
            assert servo.trace[-1]["end_gap_mm"] < 43
        if frame == 404:
            assert servo.trace[-1]["forward_mm_s"] > 0


def test_near_pitch_pause_preserves_target_and_requires_fresh_feedback() -> None:
    servo, obs, det = near_pitch_excursion()
    previous = servo._motor_target()
    cmd = servo.update(obs, -54, det, 1 / 30)
    assert servo.phase == Phase.SERVO
    assert servo.pitch_deg == pytest.approx(-1.02, abs=.01)
    assert servo.trace[-1]["remaining_mm"] == pytest.approx(26.9, abs=1)
    assert servo.trace[-1]["camera_range_mm"] == pytest.approx(77.6, abs=1)
    assert servo.trace[-1]["grip_obs_deg"] == -54
    assert servo.trace[-1]["grip_cmd_deg"] == -55
    assert servo.trace[-1]["wrist_wait"] == 1
    np.testing.assert_array_equal(servo._motor_target(), previous)
    for _ in range(30):
        det.frame_id += 1
        assert servo.update(obs, -54, det, 1 / 30) == cmd
        assert servo.phase == Phase.SERVO and servo.trace[-1]["forward_mm_s"] == 0
    # 20261228_000845: an encoder excursion between frames must not drop joint7 trim.
    obs[6] = 25 - 1.332
    assert servo.update(obs, -54, None, 1 / 30) == cmd
    det.frame_id += 1
    assert servo.update(obs, -54, det, 1 / 30) == cmd
    obs[6] = 25 - .965
    assert servo.update(obs, -54, det, 1 / 30) == cmd  # duplicate detection
    det.frame_id += 1
    assert servo.update(obs, -54, det, 1 / 30, .16) == cmd  # stale detection
    det.frame_id += 1
    servo.update(obs, -54, det, 1 / 30)
    assert 0 < servo.trace[-1]["forward_mm_s"] < 20
    assert servo.phase == Phase.SERVO and not servo.reason


@pytest.mark.parametrize("joint, excursion, recovered", [(6, -1.332, -.965), (5, 3., 2.25)])
def test_near_wrist_recovers_on_first_valid_frame(joint: int, excursion: float, recovered: float) -> None:
    servo, obs, det = near_pitch_excursion()
    obs[6] = 25
    nominal = obs[joint]
    obs[joint] = nominal + excursion
    previous = servo._motor_target()
    servo.update(obs, -55, det, 1 / 30)
    assert servo.phase == Phase.SERVO and servo.trace[-1]["wrist_wait"] == 1
    np.testing.assert_array_equal(servo._motor_target(), previous)
    det.frame_id += 1
    obs[joint] = nominal + recovered
    servo.update(obs, -55, det, 1 / 30)
    row = servo.trace[-1]
    assert .9 < max(abs(row["pitch_deg"]), row["jaw_error_deg"]) < 1
    assert row["forward_mm_s"] > 0


def test_track_loss_during_wrist_wait_preserves_trim_until_reacquired() -> None:
    servo, obs, det = near_pitch_excursion()
    cmd = servo.update(obs, -55, det, 1 / 30)
    obs[6] = 25
    for _ in range(90):
        assert servo.update(obs, -55, None, 1 / 30) == cmd
    assert servo.waiting_for_track and servo.phase == Phase.SERVO
    assert servo.update(obs, -55, det, 1 / 30) == cmd  # old image
    det.frame_id += 1
    servo.update(obs, -55, det, 1 / 30)
    assert not servo.waiting_for_track and servo.trace[-1]["forward_mm_s"] > 0


@pytest.mark.parametrize("fault", ["lag", "obstacle"])
def test_near_pitch_pause_cannot_bypass_motion_checks(fault: str) -> None:
    servo, obs, det = near_pitch_excursion()
    servo.update(obs, -55, det, 1 / 30)
    if fault == "obstacle":
        det.depth_m[:2, :5] = .034
    if fault == "lag":
        obs[6] -= 4
    det.frame_id += 1
    servo.update(obs, -55, None if fault == "lag" else det, 1 / 30)
    assert servo.motion_paused
    assert not any(row.get("forward_mm_s") for row in servo.trace)
    for _ in range(4):
        det.frame_id += 1
        servo.update(obs, -55, det, 1 / 30)
        assert servo.motion_paused and servo.trace[-1]["forward_mm_s"] == 0
    obs[6] = 25
    det.depth_m.fill(.0916)
    det.frame_id += 1
    servo.update(obs, -55, det, 1 / 30)
    assert not servo.motion_paused and servo.trace[-1]["forward_mm_s"] > 0


@pytest.mark.parametrize("fault", ["lag", "jaw", "grip", "center", "overshoot", "gap", "lost"])
def test_recheck_before_closing(fault: str) -> None:
    servo, obs, det = near_pitch_excursion()
    obs[6] = 25
    det.depth_m.fill(.060)
    det.boxes = [Box(110, 0, 314, 210, .9)]
    for _ in range(servo.cfg.settle_detections):
        det.frame_id += 1
        servo.update(obs, -55, det, 1 / 30)
    assert servo.phase == Phase.CLOSE and not servo._reached
    target = servo._q_cmd.copy()
    if fault == "lost":
        for _ in range(90):
            cmd = servo.update(obs, -55, None, 1 / 30)
            assert cmd["right_gripper.pos"] == -55
        assert servo.phase == Phase.SERVO and servo.waiting_for_track
        for _ in range(servo.cfg.settle_detections):
            det.frame_id += 1
            servo.update(obs, -55, det, 1 / 30)
            assert not servo._reached
        assert servo.phase == Phase.CLOSE
        det.frame_id += 1
        servo.update(obs, -55, det, 1 / 30)
        assert servo._reached
        return
    if fault == "lag":
        servo._q_cmd[0] += np.deg2rad(1.5)
    elif fault == "jaw":
        obs[5] = 2.5  # 1.06 degrees from horizontal
    elif fault == "center":
        det.depth_m.fill(.064)
    elif fault == "overshoot":
        det.depth_m.fill(.056)
    elif fault == "gap":
        servo._bottle_width_mm = 80
    for _ in range(90 if fault in ("lag", "jaw") else 1):
        det.frame_id += 1
        cmd = servo.update(obs, -25 if fault == "grip" else -55, det, 1 / 30)
        assert not servo._reached and cmd["right_gripper.pos"] == -55
    if fault in ("overshoot", "gap"):
        assert servo.motion_paused and servo.phase == Phase.SERVO
    elif fault in ("center", "grip"):
        assert servo.phase == Phase.SERVO and servo.trace[-1]["realign"] == 1
    else:
        assert servo.phase == Phase.CLOSE
        assert servo.trace[-1]["reach_wait" if fault == "lag" else "wrist_wait"] == 1
    servo._q_cmd = target
    det.depth_m.fill(.060)
    obs[5] = 0
    for _ in range(servo.cfg.settle_detections + 1):
        det.frame_id += 1
        servo.update(obs, -55, det, 1 / 30)
        if servo._reached:
            break
    assert servo._reached
    assert servo.update(obs, -55, None, 1 / 30)["right_gripper.pos"] > -55


def test_rejects_old_depth_before_moving(setup) -> None:
    servo, obs, det = start_approach(setup)
    grip = servo.cfg.gripper_open_deg
    servo.update(obs, grip, det, 1 / 30, frame_age_s=.16)
    assert servo._advance_anchor is None
    det.frame_id += 1
    servo.update(obs, grip, det, 1 / 30, frame_age_s=.05)
    assert servo.trace[-1]["forward_mm_s"] > 0
    det.frame_id += 1
    det.depth_m.fill(0)
    command = servo._q_cmd.copy()
    servo.update(obs, grip, det, 1 / 30)
    np.testing.assert_array_equal(servo._q_cmd, command)


def test_waits_for_measured_finger_opening_before_advance(setup) -> None:
    servo, obs, det = start_approach(setup)
    servo.update(obs, -20, det, 1 / 30)
    assert servo.trace[-1]["grip_ready"] == 0
    assert servo.trace[-1]["forward_mm_s"] == 0
    assert servo._advance_anchor is None
    det.frame_id += 1
    servo.update(obs, -54, det, 1 / 30)
    assert servo.trace[-1]["grip_ready"] == 1
    assert servo.trace[-1]["forward_mm_s"] > 0


@pytest.mark.parametrize("lag_deg", [0.0, 2.0, -2.0])
@pytest.mark.parametrize("pitch_dip", [False, True])
def test_right_arm_levels_and_reacquires_before_approaching_bottle(lag_deg: float, pitch_dip: bool) -> None:
    """Synthetic upright 60 mm bottle at the initial depth of the 23:07 run."""
    model = ArmModel("right")
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo("right", model, target, INTR, WH, ServoConfig())
    q = model.deg_to_q([0, 0, 0, 90, 0, 0, -41])
    rotation, position = model.fk(q)
    surface = position + rotation @ (target.cam_p_tcp + target.r_tcp_cam @ INTR.backproject(212, 16, .2025))
    grip = -20.0
    dipped = False
    for frame in range(520):
        rotation, position = model.fk(q)
        camera = position + rotation @ target.cam_p_tcp
        if pitch_dip and not dipped and servo._advance_anchor is not None and surface[0] - camera[0] < .078:
            q[6] -= np.deg2rad(1.332 + approach_pitch_deg(rotation))
            rotation, position = model.fk(q)
            camera = position + rotation @ target.cam_p_tcp
            dipped = True
        # Sample the visible side of the vertical cylinder as it fills the wrist view.
        ray = target.r_tcp_cam.T @ rotation.T @ (surface - camera)
        v = float(np.clip(INTR.cy + INTR.fy * ray[1] / ray[2], 16, 100))
        direction = rotation @ target.r_tcp_cam @ INTR.backproject(INTR.cx, v, 1)
        z = (surface[0] - camera[0]) / direction[0]
        half = INTR.fx * .030 / z
        box = Box(INTR.cx - half, 0, INTR.cx + half, 2 * v, .95)
        det = Detection("wrist_right", frame, 0, [box], np.full(WH[::-1], z))
        cmd = servo.update(model.q_to_deg(q), grip, det, 1 / 30, frame_age_s=.055)
        if servo.phase == Phase.LIFT:
            break
        if cmd:
            q = model.deg_to_q([cmd[f"right_joint_{i}.pos"] for i in range(1, 8)])
            q[6] -= np.deg2rad(lag_deg)
            grip = cmd["right_gripper.pos"]
    assert servo.phase == Phase.LIFT, servo.status()
    assert any(row.get("wrist_wait") for row in servo.trace) == pitch_dip
    assert servo._pitch_trim_deg == pytest.approx(lag_deg, abs=.36)
    assert all(abs(row["joint7_trim_deg"]) <= 2 for row in servo.trace)
    motor = [row["joint7_cmd_deg"] for row in servo.trace if row["phase"] == "servo"]
    assert max(abs(np.diff(motor))) <= .401
    assert servo.trace[0]["pitch_deg"] == pytest.approx(-41 - lag_deg, abs=.01)
    assert any(row.get("end_gap_mm", 0) > 43 for row in servo.trace)
    assert {row["phase"] for row in servo.trace} == {"servo", "close"}
    assert servo.trace[-1]["grip_cmd_deg"] == servo.cfg.gripper_closed_deg
    assert servo.trace[-1]["grip_obs_deg"] == servo.cfg.gripper_closed_deg
    approach = [row for row in servo.trace if row.get("forward_mm_s", 0) > 0]
    assert all(row["phase"] == "servo" for row in approach)
    assert approach[0]["remaining_mm"] > 100
    assert approach[-1]["remaining_mm"] < 5
    assert len(approach) > 100
    assert all(abs(row["pitch_deg"]) < 1 and row["camera_range_mm"] > 42.4 for row in approach)


@pytest.mark.parametrize("jaw_bias", [-2.0, 2.0, 4.0])
def test_joint7_moves_while_joint6_is_out_of_tolerance(jaw_bias: float) -> None:
    """Reproduce the pitch, jaw error and bottle view at takeover in 20261227_235014."""
    model = ArmModel("right")
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo("right", model, target, INTR, WH, ServoConfig())
    obs = np.array([-30., 0., 0., 85., 0., np.copysign(1.885, jaw_bias), -4.15])
    q = model.deg_to_q(obs)
    rotation, position = model.fk(q)
    surface = position + rotation @ (target.cam_p_tcp + target.r_tcp_cam @ INTR.backproject(213, 20, .1965))
    grip = -62.
    servo._enter(Phase.SERVO, 0, obs, grip)
    servo._lock_w = surface.copy()
    for frame in range(520):
        rotation, position = model.fk(q)
        camera = position + rotation @ target.cam_p_tcp
        cam = rotation @ target.r_tcp_cam
        # Reproject a visible point on the same vertical line as the bottle is cropped.
        up = cam.T @ np.array([0., 0., 1.])
        ray = cam.T @ (surface - camera)
        v = float(np.clip(INTR.cy + INTR.fy * ray[1] / ray[2], 20, 100))
        slope = (v - INTR.cy) / INTR.fy
        ray += up * ((slope * ray[2] - ray[1]) / (up[1] - slope * up[2]))
        u = INTR.cx + INTR.fx * ray[0] / ray[2]
        half = INTR.fx * .029 / ray[2]
        box = Box(u - half, 0, u + half, 2 * v, .95)
        det = Detection("wrist_right", frame, 0, [box], np.full(WH[::-1], ray[2]))
        cmd = servo.update(model.q_to_deg(q), grip, det, 1 / 30, .055)
        if servo.motion_paused or servo.phase == Phase.LIFT:
            break
        q = model.deg_to_q([cmd[f"right_joint_{i}.pos"] for i in range(1, 8)])
        q[5] += np.deg2rad(jaw_bias)
        q[6] -= np.deg2rad(1.5)
        grip = cmd["right_gripper.pos"]

    rows = [row for row in servo.trace if row["phase"] == "servo"]
    assert rows[0]["pitch_deg"] == pytest.approx(-39.126, abs=.01)
    assert rows[0]["jaw_error_deg"] == pytest.approx(1.081, abs=.01)
    assert rows[0]["joint7_cmd_deg"] > obs[6] + .3
    assert rows[80]["pitch_deg"] > -12
    assert max(abs(np.diff([r["joint6_cmd_deg"] for r in rows]))) <= 1.001
    assert max(abs(np.diff([r["joint7_cmd_deg"] for r in rows]))) <= .401
    assert all(abs(r["joint6_trim_deg"]) <= 2 for r in rows)
    advance = [r for r in rows if r.get("forward_mm_s", 0) > 0]
    if abs(jaw_bias) > 3:
        assert servo.phase == Phase.SERVO and servo._clock > 15 and not advance
        assert abs(rows[-1]["pitch_deg"]) < 1 and rows[-1]["jaw_error_deg"] > 1
    else:
        assert servo.phase == Phase.LIFT, servo.status()
        assert rows[-1]["joint6_trim_deg"] * jaw_bias < 0
        assert advance and all(max(abs(r["pitch_deg"]), r["jaw_error_deg"]) < 1 for r in advance)


def test_joint7_can_recover_after_15_seconds_without_replaying_takeover_pose() -> None:
    """A long -2° plateau must not cause a lift, handback, early advance or latched hold."""
    model = ArmModel("right")
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo("right", model, target, INTR, WH, ServoConfig())
    obs = np.array([0., 0., 0., 90., 0., 0., -2.])
    servo._enter(Phase.SERVO, 0, obs, -20)
    servo._r_ref = model.fk(model.deg_to_q([0, 0, 0, 90, 0, 0, -39]))[0]
    # Isolate the wrist stall without issuing a vertical translation.
    box = Box(180, 0, 244, 200, .85)
    servo._lock_w = servo._box_point_w(box.center, .2, model.deg_to_q(obs))
    for frame in range(500):
        det = Detection("wrist_right", frame, 0, [box], np.full(WH[::-1], .2))
        cmd = servo.update(obs, -20, det, 1 / 30)
        assert servo.phase == Phase.SERVO
        assert servo._advance_anchor is None
        assert abs(cmd["right_joint_7.pos"]) <= 2.001
    assert servo._clock > 15
    assert max(row["joint7_trim_deg"] for row in servo.trace) == pytest.approx(2)
    obs[6] = 0
    for _ in range(servo.cfg.settle_detections):
        det.frame_id += 1
        servo.update(obs, -55, det, 1 / 30)
    assert servo.trace[-1]["forward_mm_s"] > 0


def test_height_does_not_reverse_on_clipped_bottle(setup) -> None:
    """23:28:43: alternating cap clipping used to reverse -53 mm to +58 mm."""
    model, _, _, q, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    servo._enter(Phase.SERVO, 0, model.q_to_deg(q), -20)
    lowered = move_tcp(model, q, np.array([-.055, 0., 0.]))
    visible = Box(178, 10, 242, 200, .9)
    cropped = Box(178, 0, 242, 200, .9)
    for _ in range(3):
        err = servo.position_error(visible.center, .178, lowered, visible)
    assert err[2] < -.04
    for box in (cropped, visible, cropped, visible):
        measured = servo.position_error(box.center, .178, lowered, box)
        assert measured[2] == pytest.approx(err[2], abs=.001)


def test_approach_corrects_height_while_advancing(setup) -> None:
    servo, obs, det = start_approach(setup)
    r, p = servo.model.fk(servo.model.deg_to_q(obs))
    det.boxes[0].x0, det.boxes[0].x1 = INTR.cx - 40, INTR.cx + 40
    servo._height_goal = p[2] - .006
    servo.update(obs, servo.cfg.gripper_open_deg, det, 1 / 30)
    _, after = servo.model.fk(servo._q_cmd)
    assert after[2] < p[2] and (after - p) @ r[:, 2] > .0001
    # Outside the initial 9 mm tolerance, permit correction only.
    servo._height_goal = p[2] - .013
    det.frame_id += 1
    servo.update(obs, servo.cfg.gripper_open_deg, det, 1 / 30)
    assert servo.trace[-1]["forward_mm_s"] == 0
    assert servo.model.fk(servo._q_cmd)[1][2] < after[2]


def test_simultaneous_pitch_height_and_lateral_tracking() -> None:
    """Upright 60 mm bottle, -37° wrist, 105 mm low target and 2° load offset."""
    model = ArmModel("right")
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo("right", model, target, INTR, WH, ServoConfig())
    q = model.deg_to_q([-35, 0, 0, 100, 0, 0, -12])
    _, start = model.fk(q)
    surface = start + np.array([.112, .008, -.105])
    grip = -20.
    for frame in range(550):
        rotation, position = model.fk(q)
        camera = position + rotation @ target.cam_p_tcp
        x, y, z = target.r_tcp_cam.T @ rotation.T @ (surface - camera)
        u, v = INTR.cx + INTR.fx * x / z, INTR.cy + INTR.fy * y / z
        cropped = frame < 50 or position[2] < start[2] - .05
        if cropped:
            v = np.clip(v, 25, 100)
            direction = rotation @ target.r_tcp_cam @ INTR.backproject(u, v, 1)
            z = (surface[0] - camera[0]) / direction[0]
        half = INTR.fx * .03 / z
        box = Box(u-half, 0 if cropped else v-25, u+half, 2*v if cropped else v+25, .9)
        det = Detection("wrist_right", frame, 0, [box], np.full(WH[::-1], z))
        cmd = servo.update(model.q_to_deg(q), grip, det, 1 / 30, .055)
        if servo.phase == Phase.LIFT:
            break
        if cmd:
            q = model.deg_to_q([cmd[f"right_joint_{i}.pos"] for i in range(1, 8)])
            q[6] -= np.deg2rad(2)
            grip = cmd["right_gripper.pos"]
    assert servo.phase == Phase.LIFT, servo.status()
    assert any(row.get("leveling") and row["pitch_deg"] < -2 and row["tcp_z"] < start[2] - .03
               for row in servo.trace)
    assert np.linalg.norm(position[1:] - surface[1:]) < .003


def test_no_gripper_close_when_ik_cannot_advance(setup, monkeypatch: pytest.MonkeyPatch) -> None:
    servo, obs, det = start_approach(setup)
    servo._height_goal = servo.model.fk(servo.model.deg_to_q(obs))[1][2]
    det.boxes[0].x0, det.boxes[0].x1 = INTR.cx - 40, INTR.cx + 40
    monkeypatch.setattr(servo.model, "tcp_twist_to_dq", lambda q, twist: np.zeros_like(q))
    for frame in range(480):
        det.frame_id = frame
        cmd = servo.update(obs, servo.cfg.gripper_open_deg, det, 1 / 30)
        np.testing.assert_allclose(servo.model.q_to_deg(servo._q_cmd), obs, atol=1e-8)
        assert cmd["left_gripper.pos"] == pytest.approx(servo.cfg.gripper_open_deg)
    assert servo.phase == Phase.SERVO and servo._clock > 15


@pytest.mark.parametrize("initial_distance", [.065, .135])
def test_servo_closes_at_visual_target_without_fixed_travel(setup, initial_distance: float) -> None:
    model, _, _, q, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    rotation, start = model.fk(q)
    center = start + rotation @ np.array([0.0, 0.004, initial_distance])
    grip = servo.cfg.gripper_open_deg
    phases = set()
    for frame in range(380):
        rotation, position = model.fk(q)
        camera = position + rotation @ target.cam_p_tcp
        ray = center - camera
        ray[2] = 0
        surface = center - .03 * ray / np.linalg.norm(ray)
        x, y, z = target.r_tcp_cam.T @ rotation.T @ (surface - camera)
        u, v = INTR.cx + INTR.fx * x / z, INTR.cy + INTR.fy * y / z
        half = INTR.fx * .03 / z
        box = Box(u-half, v-8, u+half, v+8, .92)
        det = Detection("wrist_left", frame, 0, [box], np.full(WH[::-1], z))
        cmd = servo.update(model.q_to_deg(q), grip, det, 1 / 30)
        phases.add(servo.phase.value)
        if servo.phase == Phase.CLOSE:
            break
        if cmd:
            q = model.deg_to_q([cmd[f"left_joint_{i}.pos"] for i in range(1, 8)])
            grip = cmd["left_gripper.pos"]
    assert phases == {"idle", "servo", "close"}, servo.status()
    assert np.linalg.norm(position - center) < servo.cfg.tol_m
    assert all(row["phase"] == "servo" for row in servo.trace)
    assert abs(servo.trace[-1]["remaining_mm"]) < 3


@pytest.mark.parametrize("case", ["both", "bursts", "lost_edges", "obstacle"])
def test_fusion_closed_loop_with_wrist_images(case: str) -> None:
    """Drive the live controller with synthetic RGB pads, a bottle mask and aligned depth."""
    from openarm_src.grasp.sim_compare import trial

    disturbances = (np.full(360, .022), np.full(360, -.4))
    result = trial(ArmModel("right"), "deployed", case, 12, disturbances, 360, 2.)
    assert result["visual_frames"] > 0
    assert result["reserve_breach"] == 0
    if case == "obstacle":
        assert result["close"] == 0
    else:
        assert result["rejects"] > 0
        assert result["ok"] == 1, result


def test_fusion_rechecks_pad_overlap_before_closing() -> None:
    servo, obs, det = near_pitch_excursion()
    servo = ArmGraspServo("right", servo.model, servo.target, INTR, WH,
                          ServoConfig(bottle_fusion=True, tol_m=.002))
    obs[6] = 25
    servo._enter(Phase.SERVO, 0., obs, -55)
    q = servo.model.deg_to_q(obs)
    rotation, position = servo.model.fk(q)
    camera = (position + rotation @ servo.target.cam_p_tcp)[:2]
    direction = rotation[:2, 2]
    servo.fusion.center = camera + direction * .080
    servo.fusion.radius = .030
    servo.fusion.surfaces.append(camera + direction * .050)
    det.depth_m.fill(.060)
    mask = np.zeros(WH[::-1], bool)
    mask[:211, 142:283] = True
    det.boxes = [Box(142, 0, 282, 210, .9, mask=mask)]
    servo._lock_w = servo._box_point_w(det.boxes[0].center, .060, q)
    det.rgb = np.full((*WH[::-1], 3), 190, np.uint8)
    det.rgb[110:, :111] = 20
    det.rgb[110:, 314:] = 20
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -55, det, 1 / 30)
    assert servo.phase == Phase.CLOSE and not servo._reached
    det.rgb[110:, :145] = 20
    det.frame_id += 1
    command = servo.update(obs, -55, det, 1 / 30)
    assert servo.trace[-1]["pad_blocked"] and servo.phase == Phase.SERVO
    assert command["right_gripper.pos"] == -55
    det.frame_id += 1
    servo.update(obs, -55, det, 1 / 30)
    assert servo.trace[-1]["forward_mm_s"] == 0
    assert not servo._reached


def test_range_pause_keeps_settled_wrist_compensation_but_freezes_the_arm() -> None:
    """003811 frame 451: preserve the motor offset instead of sending the encoder reading."""
    servo, obs, det = near_pitch_excursion()
    obs[6] = 25 - .809
    servo._q_cmd[6] = np.deg2rad(obs[6] - .274)  # nominal vs measured joint7 difference at the trip
    servo._q_cmd[0] += np.deg2rad(.35)
    wrist_cmd = servo.model.q_to_deg(servo._motor_target())[6]
    det.depth_m[2:5, 10:15] = .032
    for _ in range(2):
        det.frame_id += 1
        cmd = servo.update(obs, -55, det, 1 / 30)
        assert servo.motion_paused and servo.trace[-1]["range_keep_trim"] == 1
        assert servo.trace[-1]["forward_mm_s"] == 0 and servo.trace[-1]["near_pixels"] == 15
        assert servo.trace[-1]["near_min_mm"] == 32
        assert cmd["right_joint_7.pos"] == pytest.approx(wrist_cmd)
        assert cmd["right_gripper.pos"] == -55
        np.testing.assert_allclose(servo.model.q_to_deg(servo._q_cmd)[:5], obs[:5])
        assert servo._pitch_trim_deg == 2
    det.depth_m.fill(.0916)
    assert servo.update(obs, -55, det, 1 / 30) == cmd  # stale detection cannot release the pause
    det.frame_id += 1
    servo.update(obs, -55, det, 1 / 30)
    assert not servo.motion_paused and servo.trace[-1]["forward_mm_s"] > 0


def test_range_pause_never_preserves_lagging_wrist_command() -> None:
    servo, obs, det = near_pitch_excursion()
    obs[6] = 25
    det.depth_m[2:5, 10:15] = .032
    servo.update(obs, -55, det, 1 / 30)
    assert servo._pitch_trim_deg == 2
    obs[6] -= 5
    det.frame_id += 1
    cmd = servo.update(obs, -55, det, 1 / 30)
    assert servo.motion_paused and "落後" in servo.reason
    assert servo._pitch_trim_deg == 0
    assert cmd["right_joint_7.pos"] == pytest.approx(obs[6])


def test_transient_range_trips_allow_grasp_after_clearance_returns() -> None:
    """Reproduce the 451/452/455 alarm pattern with persistent wrist loading."""
    from openarm_src.grasp.sim_compare import trial

    result = trial(ArmModel("right"), "deployed", "range_pause", 12,
                   (np.zeros(360), np.zeros(360)), 360, 2.)
    assert result["waits"] == 3
    assert result["close"] == result["ok"] == 1
    assert result["reserve_breach"] == 0


def _fusion_sag_fixture() -> tuple[ArmGraspServo, np.ndarray, Detection]:
    original, obs, det = near_pitch_excursion()
    servo = ArmGraspServo("right", original.model, original.target, INTR, WH,
                          ServoConfig(bottle_fusion=True, tol_m=.002))
    obs[6] = 25
    servo._enter(Phase.SERVO, 0., obs, -55)
    servo._pitch_trim_deg = 1.87
    obs[6] -= 1.30
    servo._lock_w = servo._box_point_w(det.boxes[0].center, .0916, servo.model.deg_to_q(obs))
    servo._advance_anchor = servo._lock_w[:2].copy()
    return servo, obs, det


def test_persistent_sag_only_nudges_joint7_and_never_creeps_past_cap() -> None:
    """004554 ended with a persistent -1.3 degree pitch at about 79 mm camera range."""
    servo, obs, det = _fusion_sag_fixture()
    start = servo._motor_target()
    for i in range(90):
        det.frame_id += 1
        cmd = servo.update(obs, -55, det, 1 / 30)
        assert cmd["right_gripper.pos"] == -55
        assert servo.trace[-1]["forward_mm_s"] == 0
        assert servo.trace[-1]["wrist_wait"] == 1
        np.testing.assert_allclose(servo._motor_target()[:6], start[:6])
        if i < 9:
            np.testing.assert_allclose(servo._motor_target(), start)
    assert np.degrees(servo._motor_target()[6] - start[6]) == pytest.approx(.8)
    assert servo._pitch_trim_deg == 1.87 and servo.phase == Phase.SERVO
    assert max(np.diff([row["joint7_cmd_deg"] for row in servo.trace])) <= .0501


@pytest.mark.parametrize("fault", ["near", "obstacle", "large", "stale", "missing", "limit", "jaw"])
def test_sag_correction_keeps_guard_conditions(fault: str) -> None:
    servo, obs, det = _fusion_sag_fixture()
    if fault == "near":
        det.depth_m.fill(.067)
        det.boxes = [Box(121, 0, 303, 210, .9)]
    elif fault == "obstacle":
        det.depth_m[3:10, 4:8] = .031
    elif fault == "large":
        obs[6] = 22.
    elif fault == "limit":
        servo.model.upper_deg[6] = 26.88
    elif fault == "jaw":
        obs[5] = 3.
    for i in range(30):
        det.frame_id += 1
        bad = i % 4 == 3
        # A fresh frame with no bottle is a loss. A tick between camera frames is not.
        missing = Detection("wrist_right", det.frame_id, 0, [], det.depth_m)
        servo.update(obs, -55, missing if fault == "missing" and bad else det, 1 / 30,
                     frame_age_s=.20 if fault == "stale" and bad else 0.)
    assert servo._pitch_nudge_deg == 0 and not servo._reached
    assert not any(row.get("forward_mm_s") for row in servo.trace)


def test_no_new_joint7_step_between_detector_frames() -> None:
    servo, obs, det = _fusion_sag_fixture()
    for _ in range(15):
        det.frame_id += 1
        cmd = servo.update(obs, -55, det, 1 / 30)
    assert servo._pitch_nudge_deg > 0
    for _ in range(10):
        assert servo.update(obs, -55, None, 1 / 30) == cmd
        assert servo.update(obs, -55, det, 1 / 30) == cmd
    assert servo.waiting_for_track
    det.frame_id += 1
    assert servo.update(obs, -55, det, 1 / 30) == cmd


def test_pitch_sag_recovers_with_measured_feedback_and_closes() -> None:
    from openarm_src.grasp.sim_compare import trial

    result = trial(ArmModel("right"), "deployed", "pitch_sag", 0,
                   (np.zeros(360), np.zeros(360)), 360, 2.)
    assert result["waits"] >= 9
    assert result["close"] == result["ok"] == 1
    assert result["reserve_breach"] == 0


def _tcp_fixture(gap: float = .076, width: float = .060, *, precompute: bool = True, side: str = "right") -> tuple[ArmGraspServo, np.ndarray, Detection]:
    base, obs, det = near_pitch_excursion()
    model = base.model if side == "right" else ArmModel(side)
    obs[6] = 25.
    if side == "left":
        obs[[0, 6]] *= -1
    det.camera = f"wrist_{side}"
    servo = ArmGraspServo(side, model, base.target, INTR, WH,
                          ServoConfig(bottle_fusion=True, tcp_finish=True, tol_m=.002, tcp_precompute=precompute))
    servo._enter(Phase.SERVO, 0., obs, -62.)
    q = servo.model.deg_to_q(obs)
    rotation, _ = servo.model.fk(q)
    ray = rotation @ servo.target.r_tcp_cam @ INTR.backproject(212., 105., 1.)
    z = gap / np.linalg.norm(ray[:2])
    half = INTR.fx * width / (2 * z)
    det.boxes = [Box(212 - half, 0, 212 + half, 210, .99)]
    det.depth_m.fill(z)
    servo._lock_w = servo._box_point_w(det.boxes[0].center, z, q)
    return servo, obs, det


@pytest.mark.parametrize("width", [.054, .060, .066])
@pytest.mark.parametrize("side", ["right", "left"])
def test_tcp_finish_locks_geometry_once_and_ignores_near_depth(width: float, side: str) -> None:
    """The camera offset is 80 mm behind the TCP. Only the remaining axial distance is commanded."""
    servo, obs, det = _tcp_fixture(width=width, side=side)
    for i in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
        assert servo.trace[-1]["forward_mm_s"] == 0
        assert (servo._stroke is not None) == (i == 2)
    stroke = servo._stroke
    assert servo.trace[-1]["z"] > .070 and servo.trace[-1]["camera_range_mm"] > 70.
    assert stroke.travel == pytest.approx(.076 + width / 2 - .080, abs=1e-5)
    for i in range(220):
        det.frame_id += 1
        det.depth_m[:, 30:-30] = (0., .065, .23)[i % 3]
        cmd = servo.update(obs, -62., det, 1 / 30)
        assert servo._stroke is stroke
        if cmd[f"{side}_gripper.pos"] > -62.:
            break
        obs = np.array([cmd[f"{side}_joint_{j}.pos"] for j in range(1, 8)])
    assert servo._reached and cmd[f"{side}_gripper.pos"] > -62.
    _, pos = servo.model.fk(servo.model.deg_to_q(obs))
    assert np.linalg.norm(pos - stroke.start - stroke.travel * stroke.axis) < .001
    assert sum(row.get("tcp_lock", 0) for row in servo.trace) == 1


@pytest.mark.parametrize("fault", ["near", "below_z", "offset", "open", "stale"])
def test_no_tcp_finish_without_alignment_outside_70_mm(fault: str) -> None:
    servo, obs, det = _tcp_fixture(.069 if fault == "near" else .076)
    if fault == "below_z":
        det.depth_m.fill(.070)
    if fault == "offset":
        det.boxes[0].x0 += 12
        det.boxes[0].x1 += 12
    for i in range(15):
        det.frame_id += 1
        servo.update(obs, -15. if fault == "open" else -62., det, 1 / 30,
                     frame_age_s=.2 if fault == "stale" and i % 3 == 2 else 0.)
        assert servo._stroke is None and not servo._reached
        assert not servo.trace[-1].get("forward_mm_s")


@pytest.mark.parametrize("fault", ["blocked", "lost", "drift", "stale", "pitch", "depth_frame"])
def test_feedback_tcp_stroke_stops_on_fault_and_keeps_the_same_endpoint(fault: str) -> None:
    servo, obs, det = _tcp_fixture(precompute=False)
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
    stroke = servo._stroke
    assert stroke is not None
    boxes = det.boxes
    if fault == "blocked":
        det.depth_m[12:14, 2:8] = .032
    elif fault == "lost":
        det.boxes = []
    elif fault == "drift":
        det.boxes[0].x0 += 55
        det.boxes[0].x1 += 55
    elif fault == "pitch":
        obs[6] -= 1.3
        det.depth_m.fill(.065)
    elif fault == "depth_frame":
        det.depth_m = None
    for _ in range(16):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1 / 30, frame_age_s=.16 if fault == "stale" else 0.)
        assert servo._stroke is stroke and not servo._reached
        assert not servo.trace[-1].get("forward_mm_s")
        assert servo._pitch_nudge_deg == 0 and cmd["right_gripper.pos"] == -62.
    det.depth_m = np.full(WH[::-1], .065)
    det.boxes = boxes
    if fault == "drift":
        det.boxes[0].x0 -= 55
        det.boxes[0].x1 -= 55
    obs[6] = 25.
    det.frame_id += 1
    servo.update(obs, -62., det, 1 / 30)
    assert servo._stroke is stroke and servo.trace[-1]["forward_mm_s"] > 0


def test_tcp_arrival_closes_then_lifts_50mm_before_act() -> None:
    servo, obs, det = _tcp_fixture()
    grip = -62.
    closed_ticks = 0
    lift_start = None
    for _ in range(500):
        det.frame_id += 1
        cmd = servo.update(obs, grip, det, 1 / 30)
        if servo.phase == Phase.LIFT:
            assert not servo.playing_stroke and cmd["right_gripper.pos"] == 0.
            if lift_start is None:
                grasp_r, lift_start = servo.model.fk(servo.model.deg_to_q(obs))
                np.testing.assert_allclose(
                    (lift_start + grasp_r @ servo.grasp_offset_tcp)[:2], servo._stroke.bottle_center[:2],
                    atol=1e-8,
                )
        if cmd is None:
            break
        row = servo.trace[-1]
        if row.get("remaining_mm", 1.) < .79 and row.get("grip_ready"):
            assert servo.phase == Phase.CLOSE and servo._reached
        obs = np.array([cmd[f"right_joint_{j}.pos"] for j in range(1, 8)])
        grip = cmd["right_gripper.pos"]
        if grip == servo.cfg.gripper_closed_deg and servo.phase == Phase.CLOSE:
            closed_ticks += 1
    assert lift_start is not None
    end = servo.model.fk(servo.model.deg_to_q(obs))[1]
    np.testing.assert_allclose(end - lift_start, [0, 0, .050], atol=.001)
    assert cmd is None and servo.phase == Phase.DONE and not servo.active
    assert servo.cfg.close_hold_s <= closed_ticks / 30 <= servo.cfg.close_hold_s + .04


def test_tcp_wrist_wait_keeps_first_freeze_across_range_trips() -> None:
    servo, obs, det = _tcp_fixture(precompute=False)
    servo._advance_anchor = servo._lock_w[:2].copy()  # Already advanced before locking, as in 154807.
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
    assert servo._stroke is not None
    obs[6] -= 1.3
    frozen = obs[0]
    for blocked in (True, False, True):
        det.frame_id += 1
        det.depth_m.fill(.065)
        if blocked:
            det.depth_m[12:14, 2:8] = .032
        cmd = servo.update(obs, -62., det, 1 / 30)
        assert servo.motion_paused == blocked, servo.reason
        if not blocked:
            assert servo.trace[-1]["tcp_level"]
            frozen = cmd["right_joint_1.pos"]
        assert cmd["right_joint_1.pos"] == pytest.approx(frozen)
        assert cmd["right_gripper.pos"] == -62.
        obs[0] -= .05


def _inside_stroke() -> tuple[ArmGraspServo, np.ndarray, Detection]:
    servo, obs, det = _tcp_fixture(precompute=False)
    for _ in range(100):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1 / 30)
        obs = np.array([cmd[f"right_joint_{j}.pos"] for j in range(1, 8)])
        if servo._stroke is not None and servo.camera_range_m < .062:
            det.depth_m.fill(.065)
            return servo, obs, det
    pytest.fail("did not enter near field")


@pytest.mark.parametrize("pitch,jaw", [(-4.795, 1.456), (1.4, 0.), (0., -1.4)])
def test_tcp_active_level_inside_70_mm(pitch: float, jaw: float) -> None:
    servo, obs, det = _inside_stroke()
    stroke = servo._stroke
    q = servo.model.deg_to_q(obs)
    # Inject a rotation about the TCP, with zero intended translation.
    for _ in range(20):
        q += servo.model.tcp_twist_to_dq(q, np.r_[np.zeros(4), np.deg2rad([pitch, jaw]) / 20])
    servo._q_cmd = q.copy()
    obs = servo.model.q_to_deg(q)
    start = servo.model.fk(q)[1]
    det.depth_m.fill(0.)
    for i in range(300):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1 / 30)
        rec = servo.trace[-1]
        assert servo._stroke is stroke
        assert not servo.motion_paused, servo.reason
        if rec.get("forward_mm_s", 0.) > 0:
            assert i > 0 and max(abs(rec["pitch_deg"]), rec["jaw_error_deg"]) < 1.
            break
        assert cmd["right_gripper.pos"] == -62.
        if i == 0:
            assert rec["tcp_level"]
        obs = np.array([cmd[f"right_joint_{j}.pos"] for j in range(1, 8)])
        if rec.get("tcp_level"):
            assert np.linalg.norm(servo.model.fk(servo.model.deg_to_q(obs))[1] - start) < .0005
    else:
        pytest.fail(str(rec))


def test_tcp_scattered_returns_vs_obstacle_inside_70_mm() -> None:
    servo, obs, det = _inside_stroke()
    det.depth_m[0:100:10, 0:100:10] = .035
    det.frame_id += 1
    servo.update(obs, -62., det, 1 / 30)
    assert servo.trace[-1]["near_scattered"] and servo.trace[-1]["forward_mm_s"] > 0
    det.depth_m[105, 210:215] = .038
    det.frame_id += 1
    servo.update(obs, -62., det, 1 / 30)
    assert servo.motion_paused and servo.trace[-1]["near_peak_5x5"] == 5
    assert servo.trace[-1]["forward_mm_s"] == 0


def test_tcp_level_stops_accumulating_with_stalled_encoders() -> None:
    servo, obs, det = _inside_stroke()
    obs[6] -= 1.3
    for i in range(50):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1 / 30)
        if i == 0:
            assert servo.trace[-1].get("tcp_level")
        assert cmd["right_gripper.pos"] == -62.
        assert servo.trace[-1]["forward_mm_s"] == 0
    assert servo.motion_paused and "未跟上" in servo.reason


def test_161025_range_pause_keeps_settled_joint7_independently() -> None:
    servo, obs, det = _inside_stroke()
    # Frames 424–425: joint6 lags 1.112°, joint7 is settled under a +2° load trim.
    goals = obs.copy()
    goals[5] += 1.112
    goals[6] -= .133
    servo._q_cmd = servo.model.deg_to_q(goals)
    servo._pitch_trim_deg = 2.
    target = servo.model.q_to_deg(servo._motor_target())[6]
    det.depth_m[90:95, 150:155] = .0333
    for _ in range(5):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1 / 30)
        assert servo.motion_paused and servo.trace[-1]["range_keep_j7"] == 1
        assert servo.trace[-1]["range_keep_j6"] == 0
        assert cmd["right_joint_7.pos"] == pytest.approx(target)
        assert cmd["right_joint_6.pos"] == pytest.approx(obs[5])
        assert servo.trace[-1]["forward_mm_s"] == 0


@pytest.mark.parametrize("drop", [.00519, .007])
def test_161025_level_then_return_to_locked_line(drop: float) -> None:
    servo, obs, det = _inside_stroke()
    stroke = servo._stroke
    q = servo.model.deg_to_q(obs)
    for _ in range(30):
        rotation, _ = servo.model.fk(q)
        twist = np.r_[rotation.T @ [0., 0., -drop], 0., np.deg2rad(-4.185), 0.]
        q += servo.model.tcp_twist_to_dq(q, twist / 30)
    servo._q_cmd = q.copy()
    obs = servo.model.q_to_deg(q)
    det.depth_m.fill(0.)
    states = []
    for _ in range(400):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1 / 30)
        rec = servo.trace[-1]
        assert servo._stroke is stroke
        if drop > .006:
            assert servo.motion_paused and rec["cross_wait"]
            assert rec["forward_mm_s"] == 0 and cmd["right_gripper.pos"] == -62.
            return
        assert not servo.motion_paused, servo.reason
        if cmd["right_gripper.pos"] > -62.:
            assert abs(rec.get("remaining_mm", 0.)) < 2.
            break
        if rec.get("tcp_level") or rec.get("line_realign"):
            assert rec["forward_mm_s"] == 0
            state = "level" if rec.get("tcp_level") else "realign"
        elif rec.get("forward_mm_s"):
            assert rec["cross_mm"] <= 1.
            state = "advance"
        else:
            state = "arrive"
        if not states or states[-1] != state:
            states.append(state)
        obs = np.array([cmd[f"right_joint_{j}.pos"] for j in range(1, 8)])
    else:
        pytest.fail(str(rec))
    assert states == ["level", "realign", "advance", "arrive"]


def test_precomputed_stroke_runs_without_boxes_or_online_ik(monkeypatch) -> None:
    servo, obs, det = _tcp_fixture()
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
    assert servo.playing_stroke
    plan = servo._plan
    monkeypatch.setattr(servo.model, "tcp_twist_to_dq", lambda *args: pytest.fail("online IK"))
    monkeypatch.setattr(servo, "_stroke_box", lambda *args: pytest.fail("visual gating"))
    det.boxes = []
    det.depth_m.fill(0.)
    for tick in range(200):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det if tick % 3 == 0 else None, 1 / 30)
        assert servo._plan is plan
        if servo._reached:
            break
        assert plan.elapsed == pytest.approx(min(plan.duration, (tick + 1) / 30))
        assert cmd["right_gripper.pos"] == -62.
        obs = np.array([cmd[f"right_joint_{j}.pos"] for j in range(1, 8)])
    assert servo._reached and servo._last_err < .001
    assert not any(row.get("line_realign") or row.get("tcp_level") for row in servo.trace)


@pytest.mark.parametrize("fault", ["blocked", "stale", "missing"])
def test_precomputed_stroke_pauses_clock_and_resumes_same_plan(fault: str) -> None:
    servo, obs, det = _tcp_fixture()
    for _ in range(10):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1 / 30)
        obs = np.array([cmd[f"right_joint_{j}.pos"] for j in range(1, 8)])
    plan = servo._plan
    elapsed = plan.elapsed
    if fault == "blocked":
        det.depth_m[10:15, 10:15] = .033
    elif fault == "missing":
        det.depth_m = None
    for _ in range(5):
        det.frame_id += 1
        assert servo.update(obs, -62., det, 1 / 30, .2 if fault == "stale" else 0.) == cmd
        assert servo.motion_paused and plan.elapsed == elapsed
    det.frame_id += 1
    det.depth_m = np.full(WH[::-1], .065)
    servo.update(obs, -62., det, 1 / 30)
    assert servo._plan is plan and plan.elapsed == pytest.approx(elapsed + 1 / 30)


def test_playback_does_not_close_on_clock_alone() -> None:
    servo, obs, det = _tcp_fixture()
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
    for _ in range(150):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1 / 30)
        assert cmd["right_gripper.pos"] == -62. and not servo._reached
        if servo.trace[-1]["remaining_mm"] > 4:
            obs = np.array([cmd[f"right_joint_{j}.pos"] for j in range(1, 8)])
    assert servo._plan.elapsed == servo._plan.duration
    assert servo.trace[-1]["travel_wait"] == 1
    obs = servo.model.q_to_deg(servo._plan.joints[-1])
    for i in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
        assert servo._reached == (i == 2)


def test_playback_lag_freezes_clock_until_interrupted_pose_is_restored() -> None:
    servo, obs, det = _tcp_fixture()
    for _ in range(10):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1 / 30)
        obs = np.array([cmd[f"right_joint_{j}.pos"] for j in range(1, 8)])
    elapsed = servo._plan.elapsed
    for error in (7., 3., 0.):
        det.frame_id += 1
        feedback = obs.copy()
        feedback[0] += error
        servo.update(feedback, -62., det, 1 / 30)
        if error:
            assert servo.motion_paused and servo._plan.elapsed == elapsed
    assert not servo.motion_paused and servo._plan.elapsed > elapsed


@pytest.mark.parametrize("offset,accepted", [(-.00301, False), (-.003, True), (.00282, True), (.003, True), (.00301, False)])
def test_right_playback_close_signed_boundary(offset: float, accepted: bool) -> None:
    servo, obs, det = _tcp_fixture()
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
    servo._plan.elapsed = servo._plan.duration
    stroke = servo._stroke
    rotation, _ = servo.model.fk(servo._q_obs)
    position = stroke.start + stroke.axis * (stroke.travel - offset)
    for i in range(3):
        servo._tcp_step(det, 1. + i / 30, 1 / 30, rotation, position)
    assert servo._reached == accepted
    assert servo.cfg.tol_m == .002


def test_playback_records_signed_base_xy_during_motion_and_endpoint_wait() -> None:
    servo, obs, det = _tcp_fixture()
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
    stroke = servo._stroke
    rotation, _ = servo.model.fk(servo._q_obs)
    endpoint = stroke.start + stroke.travel * stroke.axis
    position = endpoint - np.array([.0032, -.0015, 0.])
    for elapsed in (0., servo._plan.duration):
        servo._plan.elapsed = elapsed
        servo._tcp_step(None, 1., 1 / 30, rotation, position)
        row = servo.trace[-1]
        assert row["fusion"] == "TCP PLAY"
        assert (row["ex"], row["ey"]) == (.0032, -.0015)
        assert (row["ex_mm"], row["ey_mm"]) == (3.2, -1.5)
    assert row["travel_wait"] == 1


@pytest.mark.parametrize("joint,lags,close", [
    (0, [1.145, 1.17, 1.145], True),  # 220137
    (0, [-2.5] * 3, True),
    (0, [2.501] * 3, False),
    (0, [2.01] * 3, True),
    (5, [.8, .95, .8], False),
    (0, [1.2, 1.08, 1.2], False),
    (0, [1.14, -1.14, 1.14], False),
    (5, [1.235, 1.235, 1.257], True),
    (5, [1.45, 1.25, 1.21], False),
    (5, [1.51] * 3, True),
    (5, [2.] * 3, True),
    (5, [2.01] * 3, False),
    (4, [1.25] * 3, False),
])
def test_right_playback_stable_joint_offset(joint: int, lags: list[float], close: bool) -> None:
    servo, obs, det = _tcp_fixture()
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
    servo._plan.elapsed = servo._plan.duration
    servo._q_obs = servo._plan.joints[-1].copy()
    rotation, position = servo.model.fk(servo._q_obs)
    for i, lag in enumerate(lags):
        servo._q_cmd = servo._q_obs.copy()
        servo._q_cmd[joint] += np.deg2rad(lag)
        servo._tcp_step(det, 1. + i / 30, 1 / 30, rotation, position)
        if i < 2:
            assert not servo._reached and f"WAIT JOINT{joint + 1}" in servo.status()
    assert servo._reached == close


@pytest.mark.parametrize("joint6_lags,joint7_lag,accepted", [
    ([1.373] * 6, 0., True),
    ([2.] * 6, 0., True),
    ([2.01] * 6, 0., False),
    ([1.37, 1.37, 1.37, 1.37, 1.49, 1.37], 0., False),
    ([1.373] * 6, 1.01, False),
])
def test_right_tcp_combined_j1_j6_stability(
    joint6_lags: list[float], joint7_lag: float, accepted: bool, caplog: pytest.LogCaptureFixture,
) -> None:
    servo, obs, det = _tcp_fixture()
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
    servo._plan.elapsed = servo._plan.duration
    servo._q_obs = servo._plan.joints[-1].copy()
    servo._q_cmd = servo._q_obs.copy()
    servo._q_cmd[0] += np.deg2rad(2.5)
    servo._q_cmd[6] += np.deg2rad(joint7_lag)
    rotation, _ = servo.model.fk(servo._q_obs)
    stroke = servo._stroke
    with caplog.at_level("INFO", logger="openarm_src.grasp.servo"):
        for i, error_mm in enumerate([2.82, 2.82, 3.01, 2.82, 2.82, 3.0]):
            servo._q_cmd[5] = servo._q_obs[5] + np.deg2rad(joint6_lags[i])
            position = stroke.start + stroke.axis * (stroke.travel - error_mm / 1000)
            servo._tcp_step(det, 1. + i / 30, 1 / 30, rotation, position)
            assert servo._reached == (i == 5 and accepted)
            if error_mm > 3.:
                assert servo.reason == "WAIT TCP"
    row = servo.trace[-1]
    assert row["joint1_lag_deg"] == 2.5
    assert row["joint6_lag_deg"] == joint6_lags[-1]
    assert row["joint7_lag_deg"] == joint7_lag
    if accepted:
        assert row["close_j1_settled"] == row["close_j6_settled"] == 1
        assert "閉合夾爪" in caplog.text
        assert all(f"J{i}=" in caplog.text for i in range(1, 8))
    elif joint7_lag:
        assert "WAIT JOINT7" in servo.status()


@pytest.mark.parametrize("pitch,jaw,accepted", [
    (-.487, 1.022, True),  # 193853, frame 1338
    (-2., 2., True),
    (2.001, 1., False),
    (-1., 2.0001, False),
])
def test_right_endpoint_attitude_with_stable_j6(pitch: float, jaw: float, accepted: bool) -> None:
    servo, obs, det = _tcp_fixture()
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1 / 30)
    servo._plan.elapsed = servo._plan.duration
    servo._last_err = .00246
    servo.pitch_deg = pitch
    servo._q_cmd = servo._q_obs.copy()
    servo._q_cmd[5] += np.deg2rad(1.714)
    for i in range(3):
        rec = {}
        servo._play_stroke(1. + i / 30, 1 / 30, rec, jaw)
        if i < 2:
            assert not servo._reached
    assert servo._reached == accepted
    assert bool(rec.get("wrist_wait")) != accepted


def test_200452_top_edge_does_not_trigger_until_visible() -> None:
    servo, obs, det = _tcp_fixture()
    servo = ArmGraspServo("right", servo.model, servo.target, INTR, WH,
                          ServoConfig(trigger_max_error_m=1.))
    det.depth_m.fill(.208)
    for i, bottom in enumerate([24, 26, 28, 46, 46, 46]):
        det.frame_id += 1
        det.boxes = [Box(165., 0., 229., bottom, .66)]
        servo.update(obs, -55., det, 1 / 30)
        assert servo.active == (i == 5)
    det.boxes = []
    det.frame_id += 1
    servo.reason = "joint7 調平中"
    servo.update(obs, -55., det, 1 / 30)
    assert "WAIT TRACK" in servo.status() and "joint7" not in servo.status()


@pytest.mark.parametrize("travel,done", [(.04499, False), (.045, True), (.0473, True),
                                         (.050, True), (.055, True), (.05501, False)])
def test_lift_accepts_ten_percent_error_after_command_but_never_slip(travel: float, done: bool) -> None:
    servo, obs, det = _tcp_fixture()
    servo.update(obs, -24.7, det, 1 / 30)
    servo._enter(Phase.LIFT, 0.)
    _, pos = servo.model.fk(servo._q_cmd)
    servo._lift_command_start = pos - np.array([0., 0., .050])
    servo._lift_start = pos - np.array([0., 0., travel])
    servo._observed_grip = -40.36
    servo._lift_step(pos, 1/30, 1.)
    assert servo.phase == Phase.LIFT and servo.trace[-1]["grip_slip"]
    servo._observed_grip = -24.7
    servo._lift_step(pos, 1/30, 2.)
    assert (servo.phase == Phase.DONE) == done
    assert servo._grip_cmd == servo.cfg.gripper_closed_deg


@pytest.mark.parametrize("gap", [0.076, 0.0835])
def test_tcp_wrist_settles_from_encoder_angles_despite_tilted_command(gap: float) -> None:
    """205043: a loaded wrist may be level even when its nominal FK is tilted."""
    model = ArmModel("right")
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo("right", model, target, INTR, WH, ServoConfig(tcp_finish=True))
    obs = np.array([-35., 0., 0., 100., 0., 0., 24.861])
    servo._enter(Phase.SERVO, 0, obs, -55.)
    servo._q_obs = model.deg_to_q(obs)
    servo._q_cmd[6] -= np.deg2rad(1.5)
    servo._pitch_trim_deg = 2.
    servo._leveling = True
    servo.camera_range_m = gap
    servo.pitch_deg = approach_pitch_deg(model.fk(servo._q_obs)[0])
    assert servo.pitch_deg == pytest.approx(-.139, abs=.01)
    assert abs(approach_pitch_deg(model.fk(servo._q_cmd)[0])) > 1
    before = servo._motor_target()
    assert [servo._level_wrist(1 / 30) for _ in range(3)] == [False, False, True]
    assert not servo._leveling and not servo.motion_paused
    np.testing.assert_allclose(servo._motor_target(), before)


@pytest.mark.parametrize("joint", [5, 6])
def test_tcp_wrist_excursion_resets_measured_streak(joint: int) -> None:
    servo, obs, _ = near_pitch_excursion()
    servo.cfg.tcp_finish = True
    servo.camera_range_m = .078
    servo._leveling = True
    obs[6] = 25.
    for frame, delta in enumerate([0., 0., 5., 0., 0., 0.]):
        sample = obs.copy()
        sample[joint] += delta
        servo._q_obs = servo.model.deg_to_q(sample)
        servo.pitch_deg = approach_pitch_deg(servo.model.fk(servo._q_obs)[0])
        assert servo._level_wrist(1 / 30) == (frame == 5)


def test_track_follows_current_asymmetric_mask_and_falls_back_to_box() -> None:
    servo, _, det = _tcp_fixture()
    box = det.boxes[0]
    for shift in range(10):
        mask = np.zeros(WH[::-1], bool)
        mask[:210, 182:243] = True
        mask[:42, 182:218 + shift] = False
        box.mask = mask
        y, x = np.nonzero(mask)
        np.testing.assert_allclose(servo.feature(box), [x.mean(), y.mean()])
    box.mask = None
    np.testing.assert_allclose(servo.feature(box), box.center)


def test_205756_drifting_surface_cannot_extend_tcp_past_world_estimate() -> None:
    """Frames 540–542: recent depths agree with each other but drifted 15 mm from the world reference."""
    servo, obs, det = _tcp_fixture(.092, .0629)
    servo._aligning = True
    rotation, position = servo.model.fk(servo.model.deg_to_q(obs))
    camera = (position + rotation @ servo.target.cam_p_tcp)[:2]
    direction = (servo._lock_w[:2] - camera) / .092
    servo.fusion.radius = .03145
    servo.fusion.center = camera + direction * (.0768 + servo.fusion.radius)
    servo.fusion.surfaces.extend([camera + direction * .092] * 7)
    z = det.depth_m[0, 0]
    for gap in (.0921, .0917, .092):
        det.frame_id += 1
        det.depth_m.fill(z * gap / .092)
        servo.update(obs, -62., det, 1 / 30)
        row = servo.trace[-1]
        assert row["range_limited"] == 1 and row["depth_rejected"] == 0
        assert row["fused_gap_mm"] == pytest.approx(76.8)
    assert servo.playing_stroke
    assert servo._stroke.travel == pytest.approx(.02825, abs=.0001)
    det.frame_id += 1
    det.depth_m[10:15, 270:275] = .0434
    servo.update(obs, -62., det, 1 / 30)
    assert servo.motion_paused and not servo._reached and servo._plan.elapsed == 0.


@pytest.mark.parametrize("side,sign", [("left", -1), ("right", 1)])
def test_212527_mirrored_joint7_levels_a_low_wrist(side: str, sign: int) -> None:
    model = ArmModel(side)
    target = GeometricTarget.from_camera(INTR, WH, "bottle", DESCENT, False)
    servo = ArmGraspServo(side, model, target, INTR, WH, ServoConfig(tcp_finish=True))
    obs = np.array([0., 0., 0., 90., 0., 15., -29.58 * sign])
    servo._enter(Phase.SERVO, 0., obs, -55.)
    servo.camera_range_m = .151
    for _ in range(150):
        servo._q_obs = servo._q_cmd.copy()
        rotation, _ = model.fk(servo._q_obs)
        servo.pitch_deg = approach_pitch_deg(rotation)
        if servo._level_wrist(1/30):
            break
        assert not servo.motion_paused, servo.reason
    assert abs(servo.pitch_deg) < 1
    assert gripper_vertical_axis_error_deg(rotation) < 1
    assert not servo._leveling


@pytest.mark.parametrize("fault", ["none", "stalled", "obstacle", "overshoot"])
def test_212527_right_endpoint_uses_bounded_feedback(fault: str) -> None:
    servo, obs, det = _tcp_fixture()
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1/30)
    plan = servo._plan
    plan.elapsed = plan.duration
    servo._q_cmd = plan.joints[-1].copy()
    offset = .0033 if fault == "overshoot" else -.0033
    rotation, _ = servo.model.fk(servo._q_cmd)
    measured = move_tcp(servo.model, servo._q_cmd, rotation.T @ (servo._stroke.axis * offset + [0., 0., .00085]))
    bias = measured - servo._q_cmd
    for _ in range(75):
        det.frame_id += 1
        if fault == "obstacle":
            det.depth_m[10:15, 10:15] = .035
        servo.update(servo.model.q_to_deg(measured), -62., det, 1/30)
        if servo._reached:
            break
        if fault == "none":
            measured = servo._q_cmd + bias
    if fault == "none":
        assert servo._reached and servo._last_err <= .003
        assert 0 < plan.extra_m <= .002
    else:
        assert not servo._reached
        if fault == "stalled":
            assert 0 < plan.extra_m <= .000501
        else:
            assert plan.extra_m == 0


def test_pinn_shadow_preserves_commands() -> None:
    commands = []
    for mode in ("off", "shadow", "active"):
        servo, obs, det = _tcp_fixture(.12)
        if mode != "off":
            servo.cfg.pinn_seed = 124
            servo.cfg.pinn_shadow = mode == "shadow"
            servo.pinn = Stable13(124)
        b = det.boxes[0]
        det.boxes = [Box(b.x0 + 6, 0, b.x1 + 6, 210, .99)]
        det.frame_id += 1
        commands.append(servo.update(obs, -62., det, 1 / 30))
        assert servo.trace[-1].get("pinn_mode", "off") == mode
    assert commands[0] == commands[1]
    assert commands[2] != commands[0]
    assert commands[2]["right_gripper.pos"] == commands[0]["right_gripper.pos"]


@pytest.mark.parametrize("compliance_deg_per_nm", [0., 3.])
def test_contact_grip_survives_lift_without_zero_target(compliance_deg_per_nm: float) -> None:
    from openarm_src.grasp.placement import ContactGrip

    servo, obs, det = _tcp_fixture()
    servo.contact_grip = ContactGrip(25.)
    servo._enter(Phase.CLOSE, 0.)
    servo._reached = True
    servo._grip_cmd = -55.
    contact_deg = -39.026
    for i in range(360):
        det.frame_id += 1
        # Static MIT proportional torque on a bottle that compresses as load rises.
        stiffness = np.deg2rad(1.) * 25.
        effort = max(0., stiffness * (servo._grip_cmd - contact_deg) / (1. + stiffness * compliance_deg_per_nm))
        grip = min(servo._grip_cmd, contact_deg + compliance_deg_per_nm * effort)
        previous_phase = servo.phase
        cmd = servo.update(obs, grip, det, 1/30, grip_feedback=(grip, effort))
        if previous_phase == Phase.CLOSE and servo.phase == Phase.LIFT:
            assert 1.5 <= effort <= 1.875
        assert servo._grip_cmd < -20.
        if servo.phase == Phase.DONE:
            break
        obs = np.array([cmd[f"right_joint_{j}.pos"] for j in range(1, 8)])
    assert servo.phase == Phase.DONE, servo.reason
    assert servo.cfg.lift_m == .05
    assert .045 <= servo._lift_travel <= .055
    assert servo.contact_grip.limit_nm == pytest.approx(servo.contact_grip.reference_nm * 1.25)
    if compliance_deg_per_nm:
        assert servo.contact_grip.hold_deg - servo.contact_grip.loaded_deg > 2.


def test_005246_pinn_three_consecutive_frames_then_play_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    servo, obs, det = _tcp_fixture()
    servo.cfg.pinn_seed = 124
    servo.cfg.pinn_shadow = False
    servo.pinn = Stable13(124)
    assert servo.cfg.tcp_align_tol_m == .0025 and servo.cfg.tol_m == .002
    errors = iter([.0024, .0025, .00251, .0024, .0023, .0025])

    def transverse(error: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        return np.array([0., 0., next(errors)])

    with monkeypatch.context() as patch:
        patch.setattr(servo, "_transverse", transverse)
        for streak in (1, 2, 0, 1, 2, 3):
            det.frame_id += 1
            servo.update(obs, -62., det, 1 / 30)
            assert servo.trace[-1]["align_streak"] == streak
            assert (servo._stroke is not None) == (streak == 3)
    assert servo.trace[-1]["tcp_lock"] == 1
    for _ in range(220):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1 / 30)
        if cmd["right_gripper.pos"] > -62.:
            assert servo._reached
            break
        obs = np.array([cmd[f"right_joint_{j}.pos"] for j in range(1, 8)])
    else:
        pytest.fail("TCP playback did not lead to closure")
    assert sum(row.get("tcp_lock", 0) for row in servo.trace) == 1


@pytest.mark.parametrize("case", ["loaded", "stalled", "resistance", "missing"])
def test_012447_trim_needs_motion_and_light_load(case: str) -> None:
    from openarm_src.grasp.placement import ContactGrip

    servo, obs, det = _tcp_fixture()
    for _ in range(3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1/30)
    plan, stroke, model = servo._plan, servo._stroke, servo.model
    plan.elapsed = plan.duration
    servo._q_cmd = plan.joints[-1].copy()
    rotation, _ = model.fk(servo._q_cmd)
    start = move_tcp(model, servo._q_cmd, rotation.T @ (-stroke.axis * .00344 + [0., 0., .00171]))
    servo.contact_grip = ContactGrip(25.)
    servo._grip_cmd = -55.
    grip = -55.
    progress = 0.
    for _ in range(420 if case == "loaded" else 45):
        det.frame_id += 1
        # Simulate the observed 0.13 mm movement and stiction until the
        # extra command passes 0.70 mm. Then allow the joints to catch up.
        if case != "stalled":
            target = max(0., plan.extra_m - .00037)
            if plan.extra_m < .00070:
                target = min(.00013, target)
            progress = min(target, progress + .00010)
        q = move_tcp(model, start, model.fk(start)[0].T @ (stroke.axis * progress), n=3)
        if servo.phase == Phase.LIFT:
            q = lift_q
        torque = model.pin.computeGeneralizedGravity(model.model, model.data, model._full_q(q))[model.v_idx].copy()
        if case == "resistance" and plan.extra_m >= .00025:
            torque += 3. * (stroke.axis @ model.fk(q)[0] @ model.jacobian_local(q)[:3])
        if case == "missing":
            torque[:] = np.nan
        previous = servo.phase
        effort = max(0., np.deg2rad(servo._grip_cmd - grip) * 25.)
        cmd = servo.update(model.q_to_deg(q), grip, det, 1/30, arm_torque=torque*model.signs,
                           grip_feedback=(grip, effort))
        if case != "loaded":
            assert not servo._reached and servo.phase == Phase.SERVO
            continue
        if servo.phase == Phase.CLOSE:
            assert servo._last_err <= .003
        if servo.phase == Phase.LIFT:
            if previous != Phase.LIFT:
                assert 1.5 <= effort <= 1.875
                lift_q = q
            lift_q = lift_q + (servo._q_cmd - last_command)
        if servo.phase == Phase.DONE:
            break
        last_command = servo._q_cmd.copy()
        grip = min(-39., cmd["right_gripper.pos"])
    if case == "loaded":
        assert servo.phase == Phase.DONE, (servo.reason, servo.trace[-1])
        assert .045 <= servo._lift_travel <= .055
        assert any(row.get("trim_limit_mm") == .85 for row in servo.trace)
    elif case == "missing":
        assert plan.extra_m == 0 and servo.trace[-1]["trim_status"] == "motor_feedback"
    elif case == "resistance":
        assert plan.extra_m < .00035 and servo.trace[-1]["trim_status"] == "load_rise"
    else:
        assert plan.extra_m <= .000501 and servo.trace[-1]["trim_status"] == "lead"


def test_left_clipped_contour_recenters_before_three_fresh_depth_frames() -> None:
    servo, obs, det = _tcp_fixture(side="left")
    good = det.boxes[0]
    mask = np.zeros(WH[::-1], dtype=bool)
    mask[25:200, :220] = True
    edge = Box(0, 25, 220, 200, .8, mask=mask)
    q = servo.model.deg_to_q(obs)
    world = servo._box_point_w(servo.feature(edge), .15, q)
    optical_center = np.array([INTR.cx, INTR.cy])

    def pixel_error(joints: np.ndarray) -> float:
        rot, pos = servo.model.fk(joints)
        ray = servo.target.r_tcp_cam.T @ (rot.T @ (world-pos) - servo.target.cam_p_tcp)
        return np.linalg.norm(ray[:2] / ray[2] * [INTR.fx, INTR.fy])

    det.boxes = [edge]
    good_depth = det.depth_m.copy()
    det.depth_m[mask] = 0.  # No usable bottle depth, but the surrounding range image is live.
    det.frame_id += 1
    servo.update(obs, -62., det, 1/30)
    row = servo.trace[-1]
    assert "瓶身左側裁切" in row["candidate_decisions"]
    assert row["reason"] == "EDGE RECENTER" and row["forward_mm_s"] == row["align_streak"] == 0
    assert pixel_error(servo._q_cmd) < pixel_error(q)
    assert np.linalg.norm(servo.feature(edge)-optical_center) > 50
    assert servo._stroke is None and not servo._aligned

    # A centered contour alone still cannot authorize a stroke.
    good.mask = np.zeros_like(mask)
    good.mask[:210, round(good.x0):round(good.x1)+1] = True
    det.boxes = [good]
    det.depth_m[good.mask] = 0.
    det.frame_id += 1
    servo.update(obs, -62., det, 1/30)
    assert servo.trace[-1]["track_wait"] and "深度不足" in servo.trace[-1]["candidate_decisions"]
    det.depth_m[:] = good_depth
    for expected in (1, 2, 3):
        det.frame_id += 1
        servo.update(obs, -62., det, 1/30)
        assert servo.trace[-1]["align_streak"] == expected
        assert servo.playing_stroke == (expected == 3)
    for _ in range(220):
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1/30)
        if cmd["left_gripper.pos"] > -62.:
            break
        obs = np.array([cmd[f"left_joint_{i}.pos"] for i in range(1, 8)])
    assert servo._reached and cmd["left_gripper.pos"] > -62.


def test_left_contour_recovery_brings_stationary_bottle_into_view_with_encoder_feedback() -> None:
    servo, obs, det = _tcp_fixture(side="left")
    world = servo._box_point_w(np.array([61., 45.]), .155, servo.model.deg_to_q(obs))
    servo._lock_w = world.copy()
    for frame in range(180):
        rot, pos = servo.model.fk(servo.model.deg_to_q(obs))
        ray = servo.target.r_tcp_cam.T @ (rot.T @ (world - pos) - servo.target.cam_p_tcp)
        pixel = ray[:2] / ray[2] * [INTR.fx, INTR.fy] + [INTR.cx, INTR.cy]
        x, y = np.rint(pixel).astype(int)
        x0, x1 = max(0, x-72), min(WH[0]-1, x+72)
        y0, y1 = max(0, y-75), min(WH[1]-1, y+75)
        mask = np.zeros(WH[::-1], dtype=bool)
        mask[y0:y1+1, x0:x1+1] = True
        det.boxes = [Box(x0, y0, x1, y1, .8, mask=mask), Box(300, 0, 360, 90, .01)]
        det.depth_m.fill(ray[2])
        det.frame_id += 1
        cmd = servo.update(obs, -62., det, 1/30)
        assert not servo.playing_stroke and not servo._reached
        if not servo._edge_recovering:
            assert frame > 1 and x0 > 4
            assert np.max(abs(ray[:2] / ray[2])) <= .102
            break
        assert "分數低" in servo.trace[-1]["candidate_decisions"]
        assert servo.trace[-1]["align_streak"] == 0
        obs = np.array([cmd[f"left_joint_{i}.pos"] for i in range(1, 8)])
    else:
        pytest.fail("left contour did not return to the central region")
