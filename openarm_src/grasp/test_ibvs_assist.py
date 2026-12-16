"""ibvs_assist 策略的小測試（不需要機器人 / 模型）：freeze_other_arm。

執行：PYTHONPATH=$HOME/lerobot pytest openarm_src/grasp/test_ibvs_assist.py
"""
from types import SimpleNamespace
from unittest.mock import Mock

from openarm_src.grasp.ibvs_assist import IbvsAssistStrategy


def _strategy(freeze: bool):
    st = IbvsAssistStrategy.__new__(IbvsAssistStrategy)
    st.config = SimpleNamespace(freeze_other_arm=freeze)
    st._servos = {"left": SimpleNamespace(active=False), "right": SimpleNamespace(active=False)}
    st._frozen = {}
    st._last_sent = {"left_joint_1.pos": 10.0, "left_gripper.pos": -40.0,
                     "right_joint_1.pos": -20.0, "right_gripper.pos": 0.0}
    st.softened = []
    st._soften_handback = st.softened.append
    return st


OBS = {"left_joint_1.pos": 9.0, "left_gripper.pos": -38.0, "right_joint_1.pos": -19.0, "right_gripper.pos": 1.0}


def test_other_arm_holds_last_command_then_resumes():
    st = _strategy(freeze=True)
    st._servos["right"].active = True                  # 右臂 IBVS 夾取中
    ov = {"right_joint_1.pos": -25.0}
    assert st._freeze_others(OBS, ov) is False
    assert ov["left_joint_1.pos"] == 10.0 and ov["left_gripper.pos"] == -40.0   # 左臂保持最後一次命令
    assert ov["right_joint_1.pos"] == -25.0                                      # 右臂照 IBVS
    st._last_sent["left_joint_1.pos"] = 99.0           # 停住期間 ACT 想動左臂：不影響保持的姿態
    ov = {}
    st._freeze_others(OBS, ov)
    assert ov["left_joint_1.pos"] == 10.0
    st._servos["right"].active = False                 # IBVS 結束：兩支交回 ACT
    ov = {}
    assert st._freeze_others(OBS, ov) is True          # 要清掉 ACT 動作佇列
    assert ov == {} and st._frozen == {} and st.softened == ["left"]


def test_no_freeze_by_default():
    st = _strategy(freeze=False)
    st._servos["right"].active = True
    ov = {}
    assert st._freeze_others(OBS, ov) is False and ov == {}


def test_grasp_hands_back_once_and_leaves_placement_to_act() -> None:
    st = _strategy(freeze=False)
    st.config.min_policy_time_s = 0
    st._detector = Mock()
    st._detector.latest.return_value = None
    st._cams = {"right": ("wrist_right", Mock())}
    st._save_snapshot = Mock()
    st._save_trace = Mock()
    servo = Mock(active=True, aborting=False)
    servo.phase.value = "lift"
    st._servos = {"right": servo}

    def finish_grasp(*args) -> None:
        servo.active = False
        servo.phase.value = "done"

    servo.update.side_effect = finish_grasp
    engine, interpolator = Mock(), Mock()
    obs = {**OBS, **{f"right_joint_{i}.pos": 0.0 for i in range(2, 8)}}
    assert st._update_servos(obs, 5, 1 / 30, engine, interpolator) == {}
    assert st._update_servos({**obs, "wrist_right": object()}, 10, 1 / 30, engine, interpolator) == {}
    engine.reset.assert_called_once()
    interpolator.reset.assert_called_once()
    servo.update.assert_called_once()
    st._detector.submit.assert_not_called()


def test_frozen_arm_that_triggers_is_released_to_ibvs():
    st = _strategy(freeze=True)
    st._servos["right"].active = True
    st._freeze_others(OBS, {})
    st._servos["left"].active = True                   # 停住的左臂自己觸發 IBVS
    ov = {}
    st._freeze_others(OBS, ov)
    assert "left" not in st._frozen and "left_joint_1.pos" not in ov


def test_default_setup_uses_both_wrists_without_teaching(monkeypatch) -> None:
    from openarm_src.grasp import ibvs_assist
    from openarm_src.grasp.servo import GeometricTarget, Intrinsics

    strategy = IbvsAssistStrategy(ibvs_assist.IbvsAssistStrategyConfig())
    monkeypatch.setattr(strategy, "_init_engine", Mock())
    monkeypatch.setattr(strategy, "_attach_log_file", Mock())
    monkeypatch.setattr(strategy, "_intrinsics", lambda cam: (Intrinsics(215, 215, 212, 120), 0.001))
    monkeypatch.setattr(ibvs_assist, "AsyncDetector", Mock())
    monkeypatch.setattr("builtins.open", Mock(side_effect=AssertionError("Unexpected file read")))
    monkeypatch.setattr("openarm_src.grasp.kinematics.ArmModel", Mock())
    robot = Mock()
    robot.cameras = {key: Mock(width=424, height=240, use_depth=False) for key in ("wrist_left", "wrist_right")}
    wrapper = Mock(inner=robot)
    strategy.setup(SimpleNamespace(hardware=SimpleNamespace(robot_wrapper=wrapper)))
    call = ibvs_assist.AsyncDetector.call_args
    assert call.kwargs["backend"] == "yoloe"
    assert call.args[2] == "~/models/yoloe/yoloe-26s-seg.pt"
    assert call.args[0] == {"wrist_left": ["bottle"], "wrist_right": ["bottle"]}
    assert set(strategy._servos) == {"left", "right"}
    for side, servo in strategy._servos.items():
        assert isinstance(servo.target, GeometricTarget)
        assert servo.target.query == "bottle"
        assert servo.target.require_mask
        assert robot.cameras[f"wrist_{side}"].config.align_depth_to_color is True


def test_idle_logs_stale_frames_without_triggering(monkeypatch, caplog) -> None:
    import logging

    import numpy as np

    from openarm_src.grasp import ibvs_assist
    from openarm_src.grasp.detector import Detection
    from openarm_src.grasp.servo import ArmGraspServo, GeometricTarget, Intrinsics, ServoConfig

    st = _strategy(freeze=False)
    st.config.min_policy_time_s = 0
    st._logged_frame, st._idle_report, st._preview = {}, {}, {}
    st._cams = {"right": ("wrist_right", Mock())}
    intr = Intrinsics(215, 215, 212, 120)
    target = GeometricTarget.from_camera(intr, (424, 240), "bottle", 0.1, True)
    servo = ArmGraspServo("right", Mock(), target, intr, (424, 240), ServoConfig())
    st._servos = {"right": servo}
    st._detector = Mock()
    monkeypatch.setattr(ibvs_assist.time, "perf_counter", lambda: 10.0)
    obs = {**OBS, **{f"right_joint_{i}.pos": 0.0 for i in range(2, 8)}}
    rgb = np.zeros((240, 424, 3), dtype=np.uint8)
    with caplog.at_level(logging.INFO):
        for frame, stamp in [(1, 9.6), (2, 9.9)]:
            st._detector.latest.return_value = Detection("wrist_right", frame, stamp, [], rgb=rgb)
            assert st._update_servos(obs, frame, 1 / 30, Mock(), Mock()) == {}
            assert servo._last_det_id == (-1 if frame == 1 else 2)
    assert "age=400ms" in caplog.text and "影格過期" in caplog.text
    assert "未偵測到瓶子" in caplog.text
    assert "right" in st._preview
