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
from openarm_src.grasp.servo import (  # noqa: E402
    ArmGraspServo,
    GeometricTarget,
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


def make_detection(model, q, p_world, fid):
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


def test_aborts_and_hands_back_when_bottle_lost(setup):
    model, _, p_grasp, q_start, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig(lost_timeout_s=0.0))
    q = move_tcp(model, q_start, np.array([0.0, -0.03, 0.0]))     # 瓶子偏一邊（TCP y = 左右）
    for k in range(5):
        cmd = servo.update(model.q_to_deg(q), -20.0, make_detection(model, q, p_grasp, k + 1), 1 / 30)
        if cmd is not None:
            q = model.deg_to_q([cmd[f"left_joint_{i}.pos"] for i in range(1, 8)])
    assert servo.active
    empty = Detection("wrist_left", 99, 0.0, [], None, (WH[1], WH[0]))
    # 中止後先往上抬 lift_m（夾爪維持張開），抬完才交回 ACT
    z0 = model.fk(q)[1][2]
    for k in range(300):
        cmd = servo.update(model.q_to_deg(q), -20.0, empty, 1 / 30)
        if cmd is None:
            break
        assert servo.aborting and servo.phase == Phase.LIFT
        q = model.deg_to_q([cmd[f"left_joint_{i}.pos"] for i in range(1, 8)])
    assert servo.phase == Phase.ABORTED and "跟丟" in servo.reason
    assert model.fk(q)[1][2] - z0 == pytest.approx(ServoConfig().lift_m, abs=0.004)


def test_no_trigger_when_bottle_out_of_view(setup):
    model, _, p_grasp, q_start, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
    q = move_tcp(model, q_start, np.array([-0.3, 0.0, 0.0]))     # 往下 30 cm（TCP -x），瓶子在畫面之外
    assert not make_detection(model, q, p_grasp, 1).boxes
    check_idle(servo, model, q, p_grasp)
    assert servo.phase == Phase.IDLE


def test_waits_for_arm_to_reach_before_closing(setup):
    """手臂落後命令時（重力、追蹤落後），要等追上才閉合夾爪。"""
    model, _, p_grasp, q_start, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig(reach_timeout_s=5.0))
    q, grip, fid = q_start.copy(), -20.0, 0
    lagging = True
    for k in range(2000):
        det = None
        if k % 2 == 0:
            fid += 1
            det = make_detection(model, q, p_grasp, fid)
        cmd = servo.update(model.q_to_deg(q), grip, det, 1 / 30)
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
    assert servo.phase == Phase.LIFT and not lagging


def test_gripper_opening_uses_depth_scaled_bottle_width(setup):
    model, _, _, _, target = setup
    servo = ArmGraspServo("left", model, target, INTR, WH, ServoConfig())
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
        if servo.phase in (Phase.DONE, Phase.ABORTED):
            break
    # Missing every third detection prevents three consecutive confirmations.
    assert servo.phase == Phase.ABORTED and "未收斂" in servo.reason
    assert q_desc is None
    assert any(r["locked"] for r in servo.trace)
    assert all(not r["locked"] for r in servo.trace if r["frame"] % 3 == 0)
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
