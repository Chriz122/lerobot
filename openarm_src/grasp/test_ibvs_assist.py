"""ibvs_assist 策略的小測試（不需要機器人 / 模型）：freeze_other_arm。

執行：PYTHONPATH=$HOME/lerobot pytest openarm_src/grasp/test_ibvs_assist.py
"""
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from openarm_src.grasp.ibvs_assist import IbvsAssistStrategy


def _strategy(freeze: bool):
    st = IbvsAssistStrategy.__new__(IbvsAssistStrategy)
    st.config = SimpleNamespace(freeze_other_arm=freeze, preopen=False, pinn_seed=0, pinn_shadow=False)
    st._selected_sides = None
    st._held_poses = {}
    st._preopening = set()
    st._servos = {"left": SimpleNamespace(active=False), "right": SimpleNamespace(active=False)}
    st._frozen = {}
    st._pad_centers = {}
    st._track_trails = {}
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
    servo = Mock(active=True, playing_stroke=False)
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
        assert servo.fusion is not None
        assert servo.cfg.tol_m == 0.002
        assert servo.cfg.tcp_finish and servo.cfg.tcp_precompute
        assert robot.cameras[f"wrist_{side}"].config.align_depth_to_color is True


def test_idle_logs_empty_frames_only_to_file_and_reports_stale_frames(monkeypatch, caplog, tmp_path) -> None:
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
    st._run_path = str(tmp_path)
    with caplog.at_level(logging.INFO):
        st._attach_log_file()
        try:
            for frame, stamp in [(1, 9.6), (2, 9.9), (3, 9.95)]:
                st._detector.latest.return_value = Detection("wrist_right", frame, stamp, [], rgb=rgb)
                assert st._update_servos(obs, frame, 1 / 30, Mock(), Mock()) == {}
                assert servo._last_det_id == (-1 if frame == 1 else frame)
        finally:
            logging.getLogger().removeHandler(st._log_handler)
            st._log_handler.close()
    assert "age=400ms" in caplog.text and "影格過期" in caplog.text
    assert "未偵測到瓶子" not in caplog.text
    assert (tmp_path / "ibvs.log").read_text(encoding="utf-8").count("未偵測到瓶子") == 2
    assert "right" in st._preview


def test_wrist_video_shows_pitch_and_jaw_error_together(monkeypatch) -> None:
    import cv2

    strategy = _strategy(freeze=False)
    strategy._video_detections = {}
    strategy._servos["right"] = SimpleNamespace(
        active=True, waiting_for_track=False, motion_paused=False, phase=SimpleNamespace(value="servo"), u_star=210, v_star=29,
        camera_range_m=.1395, pitch_deg=-39.126, tracked=None,
        trace=[dict(camera_range_mm=139.5, jaw_error_deg=1.081, remaining_mm=131.5)],
    )
    put_text = Mock(wraps=cv2.putText)
    monkeypatch.setattr(cv2, "putText", put_text)
    strategy._annotate_video_frames({"wrist_right": np.zeros((240, 424, 3), dtype=np.uint8)})
    labels = [call.args[1] for call in put_text.call_args_list]
    assert labels.count("Pitch -39.13 deg | Jaw err 1.08 deg") == 1
    assert any("Axial 131.5 mm" in label for label in labels)


def test_world_up_line_crosses_track_point() -> None:

    image = np.zeros((240, 424, 3), dtype=np.uint8)
    point = np.array([225., 18.])
    IbvsAssistStrategy._draw_world_up(image, point, np.array([0., -1.]))
    assert not image[:, :223].any() and not image[:, 228:].any()
    for y in (18, 60):
        # The single-pixel anti-aliased cyan stroke has a dimmer edge.
        assert image[y, 225, 0] == 0 and image[y, 225, 1] == image[y, 225, 2] > 200
        assert image[y, 224, 1] < 100 and image[y, 226, 1] < 100


def test_fusion_video_freezes_median_of_first_seven_distinct_pad_midpoints(monkeypatch) -> None:
    """Repeated, missing and late pad observations must not displace the fixed cross."""
    strategy = _strategy(freeze=False)
    frame = np.zeros((240, 424, 3), dtype=np.uint8)
    detection = SimpleNamespace(frame_id=390, rgb=frame, boxes=[])
    strategy._video_detections = {"right": detection}
    strategy._servos["right"] = SimpleNamespace(
        active=True, waiting_for_track=False, motion_paused=False, phase=SimpleNamespace(value="servo"),
        u_star=210, v_star=29, fusion=object(), tracked=None, camera_range_m=.060, pitch_deg=-.4,
        trace=[dict(frame=390, camera_range_mm=60, fusion="visual", pad_left_px=146, pad_right_px=320,
                    pad_row=146, pad_blocked=1, depth_rejected=1)],
    )
    midpoint = Mock(return_value=(233, 146))
    monkeypatch.setattr("openarm_src.grasp.ibvs_assist.pad_midpoint", midpoint)
    image = strategy._annotate_video_frames({"wrist_right": frame})["wrist_right"]
    np.testing.assert_array_equal(image[146, 233], [255, 255, 0])
    np.testing.assert_array_equal(image[146, 146], [255, 150, 50])
    np.testing.assert_array_equal(image[29, 210], [0, 0, 0])
    for _ in range(10):
        strategy._annotate_video_frames({"wrist_right": frame})
    detection.frame_id += 1
    midpoint.return_value = None
    image = strategy._annotate_video_frames({"wrist_right": frame})["wrist_right"]
    np.testing.assert_array_equal(image[146, 233], [255, 255, 0])
    np.testing.assert_array_equal(image[146, 146], [0, 0, 0])
    servo = strategy._servos["right"]
    for mid in (250, 240, 242, 245, 246, 248):
        midpoint.return_value = (mid, 146)
        detection.frame_id += 1
        servo.trace.append(dict(servo.trace[-1], frame=detection.frame_id, pad_left_px=mid - 80,
                                pad_right_px=mid + 80))
        image = strategy._annotate_video_frames({"wrist_right": frame})["wrist_right"]
    np.testing.assert_array_equal(image[146, 245], [255, 255, 0])
    midpoint.return_value = (220, 146)
    for _ in range(8):
        detection.frame_id += 1
        servo.trace.append(dict(servo.trace[-1], frame=detection.frame_id, pad_left_px=120, pad_right_px=320))
        image = strategy._annotate_video_frames({"wrist_right": frame})["wrist_right"]
        np.testing.assert_array_equal(image[146, 245], [255, 255, 0])
        np.testing.assert_array_equal(image[146, 120], [255, 150, 50])
    servo.trace.append({"frame": detection.frame_id + 1, "track_wait": 1})
    servo.camera_range_m = None
    image = strategy._annotate_video_frames({"wrist_right": frame})["wrist_right"]
    np.testing.assert_array_equal(image[146, 245], [255, 255, 0])
    assert not frame.any()


def test_interrupted_rollout_flushes_trace_before_video_close(monkeypatch, tmp_path) -> None:
    """The trace should already be on disk if teardown never runs."""
    from openarm_src.grasp import ibvs_assist

    strategy = _strategy(freeze=False)
    strategy._run_path = str(tmp_path)
    strategy.config = ibvs_assist.IbvsAssistStrategyConfig(observe_only=True)
    strategy._servos = {"right": SimpleNamespace(active=True, trace=[{"frame": 405}], status=lambda: "servo")}
    strategy._require_engine = Mock()
    strategy._require_interpolator = Mock(return_value=SimpleNamespace(multiplier=1))
    monkeypatch.setattr(ibvs_assist, "CycleTimer", Mock())
    recorder = Mock()
    monkeypatch.setattr(ibvs_assist, "RolloutVideoRecorder", Mock(return_value=recorder))
    output = tmp_path / "right_trace.csv"

    def check_trace() -> None:
        assert output.read_text().splitlines() == ["frame", "405"]

    recorder.close.side_effect = check_trace
    ctx = Mock()
    ctx.runtime.cfg.fps = 30
    ctx.runtime.shutdown_event.is_set.return_value = True
    strategy.run(ctx)
    recorder.close.assert_called_once()


def test_playback_uses_camera_depth_without_detector_result(monkeypatch) -> None:
    from openarm_src.grasp import ibvs_assist

    st = _strategy(freeze=False)
    st.config.min_policy_time_s = 0
    st._last_capture = {}
    st._depth_scale = {"right": .001}
    st._detector = Mock()
    st._detector.latest.return_value = None
    servo = Mock(active=True, playing_stroke=True)
    servo.update.return_value = {}
    st._servos = {"right": servo}
    cam = Mock()
    st._cams = {"right": ("wrist_right", cam)}
    rgb = np.zeros((240, 424, 3), dtype=np.uint8)
    cam.read_latest_rgbd.return_value = (rgb, np.full((240, 424, 1), 65), 9.97)
    monkeypatch.setattr(ibvs_assist.time, "perf_counter", lambda: 10.)
    obs = {**OBS, "wrist_right": rgb, **{f"right_joint_{i}.pos": 0. for i in range(2, 8)}}
    st._update_servos(obs, 5, 1 / 30, Mock(), Mock())
    guard = servo.update.call_args.args[2]
    assert guard.boxes == [] and np.allclose(guard.depth_m, .065)
    st._update_servos(obs, 5, 1 / 30, Mock(), Mock())
    assert servo.update.call_args.args[2] is None
    servo.at_endpoint = True
    st._robot = Mock()
    read = st._robot.right_arm.bus.sync_read_all_states
    read.return_value = {f"joint_{i}": {"position": float(i), "torque": i / 10} for i in range(1, 8)}
    st._update_servos(obs, 5, 1 / 30, Mock(), Mock())
    read.assert_called_once_with(require_fresh=True)
    np.testing.assert_allclose(servo.update.call_args.args[0], np.arange(1, 8))
    np.testing.assert_allclose(servo.update.call_args.kwargs["arm_torque"], np.arange(1, 8) / 10)
    read.side_effect = ConnectionError("stale")
    st._update_servos(obs, 5, 1 / 30, Mock(), Mock())
    assert np.isnan(servo.update.call_args.kwargs["arm_torque"]).all()


def test_both_wrist_crosses_stay_at_pad_centers_after_handback() -> None:
    st = _strategy(freeze=False)
    st._video_detections = {}
    obs = {}
    for side, mid, y in (("left", 226, 124), ("right", 230, 146)):
        frame = np.full((240, 424, 3), 220, dtype=np.uint8)
        for dy in range(-37, 38):
            gap = 74 + abs(dy) // 4
            frame[y + dy, :mid - gap + 1] = 10
            frame[y + dy, mid + gap:] = 10
        obs[f"wrist_{side}"] = frame
        st._video_detections[side] = SimpleNamespace(rgb=frame, frame_id=0, boxes=[])
        st._servos[side] = SimpleNamespace(active=False, phase=SimpleNamespace(value="idle"), tracked=None,
                                            motion_paused=False, waiting_for_track=False)
    for i in range(7):
        for det in st._video_detections.values():
            det.frame_id = i
        st._annotate_video_frames(obs)
    st._video_detections.clear()
    for servo in st._servos.values():
        servo.phase.value = "done"
    images = st._annotate_video_frames(obs)
    for side, mid, y in (("left", 226, 124), ("right", 230, 146)):
        assert len(st._pad_centers[side]) == 7
        np.testing.assert_array_equal(images[f"wrist_{side}"][y, mid], [255, 255, 0])
        np.testing.assert_array_equal(images[f"wrist_{side}"][29, 210], [220, 220, 220])


def test_ego_control_labels_follow_each_arm() -> None:
    st = _strategy(freeze=False)
    servo = st._servos["right"]
    servo.active = True
    servo.phase = SimpleNamespace(value="servo")
    servo._stroke = None
    assert st._control_label("left") == "ACT"
    assert st._control_label("right") == "IBVS / ALIGN"
    servo._stroke = object()
    assert st._control_label("right") == "IBVS / TCP"
    for phase in ("close", "lift"):
        servo.phase.value = phase
        assert st._control_label("right") == "IBVS / " + phase.upper()
    servo.active = False
    assert st._control_label("right") == "ACT"


def test_act_moves_joints_but_never_commands_either_gripper() -> None:
    st = _strategy(freeze=False)
    st._grip_targets = {}
    st._orig_send = Mock(side_effect=lambda command: command)
    st._overrides = {}
    policy = {"right_joint_1.pos": 42., "left_joint_1.pos": -1.,
              "right_gripper.pos": -65., "left_gripper.pos": 0.}
    st._retain_gripper_targets(OBS, st._overrides, 1 / 30)
    sent = st._send_controlled_action(policy)
    assert sent["left_gripper.pos"] == -38. and sent["right_gripper.pos"] == 1.
    assert sent["right_joint_1.pos"] == 42. and sent["left_joint_1.pos"] == -1.
    for target in (-55., -35., 0.):
        st._overrides = {"right_gripper.pos": target, "right_joint_1.pos": 8.}
        st._retain_gripper_targets(OBS, st._overrides, 1 / 30)
        sent = st._send_controlled_action(policy)
        assert sent["right_gripper.pos"] == target and sent["right_joint_1.pos"] == 8.
    # 194658: a loaded gripper reads -40.337° even though the close command is 0°.
    st._overrides = {}
    st._retain_gripper_targets({**OBS, "right_gripper.pos": -40.337}, st._overrides, 1 / 30)
    assert st._send_controlled_action({}) == {"right_gripper.pos": 0., "left_gripper.pos": -38.}
    sent = st._send_controlled_action(policy)
    assert sent["right_joint_1.pos"] == 42. and sent["right_gripper.pos"] == 0.
    assert policy["right_gripper.pos"] == -65.


def test_place_motor_dropout_blocks_act_and_keeps_load() -> None:
    """A failed fresh CAN read must not allow ACT to continue or open the hand."""
    from openarm_src.grasp.kinematics import ARM_JOINTS

    st = _strategy(freeze=False)
    model = Mock()
    model.deg_to_q.side_effect = lambda values: np.radians(values)
    model.q_to_deg.side_effect = np.degrees
    st._servos = {"right": SimpleNamespace(phase=SimpleNamespace(value="done"), _stroke=None,
                                           pinn=None, cfg=SimpleNamespace(pinn_shadow=True),
                                           model=model, _grip_cmd=-2., _lift_start=np.array([0., 0., .35]))}
    st._placements = {}
    st._tray = None
    st._ego = Mock()
    st._ego.read_latest_rgbd.side_effect = TimeoutError()
    st._start_tray_search()
    st._robot = Mock()
    bus = st._robot.right_arm.bus
    bus.sync_read_all_states.side_effect = ConnectionError("stale")
    obs = {f"right_{name}.pos": 0. for name in ARM_JOINTS}
    overrides = {}
    st._update_placement(obs, 1/30, overrides)
    st._tray_worker.shutdown()
    assert st._tray_info["tray_status"] == "stale_rgbd"
    bus.sync_read_all_states.assert_called_once_with(require_fresh=True)
    assert st._placements["right"].reason == "MOTOR"
    assert set(overrides) == set(obs) | {"right_gripper.pos"}
    assert overrides["right_gripper.pos"] == -2.


def test_preopen_reset_gripper_before_takeover_and_never_after() -> None:
    from openarm_src.grasp.servo import ServoConfig

    st = _strategy(freeze=False)
    st.config.preopen = True
    st.config.observe_only = False
    st._grip_targets = {}
    for servo in st._servos.values():
        servo.phase = SimpleNamespace(value="idle")
        servo.cfg = ServoConfig()
    obs = {**OBS, "right_gripper.pos": -1.759}
    for i in range(35):
        out = {}
        st._retain_gripper_targets(obs, out, 1 / 30)
        assert out["right_gripper.pos"] == max(-55., -1.759 - 2 * (i+1))
        assert out["left_gripper.pos"] == -38.
    st._servos["right"].phase.value = "done"
    st._retain_gripper_targets(obs, {"right_gripper.pos": 0.}, 1 / 30)
    out = {}
    st._retain_gripper_targets(obs, out, 1 / 30)
    assert out["right_gripper.pos"] == 0.


def test_carry_uses_act_color_and_keeps_lift_target() -> None:
    from openarm_src.grasp.placement import Placement
    from openarm_src.grasp.video_recording import draw_ego_modes

    st = _strategy(freeze=False)
    st._overrides = {}
    st._orig_send = lambda cmd: {**cmd, "right_gripper.pos": -3.}
    place = Placement("right", Mock(), .35, .03, 0., grip_target=-2.)
    place.trace.append({})
    st._placements = {"right": place}
    assert st._control_label("right") == "ACT"
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    draw_ego_modes(image, st._control_label("left"), st._control_label("right"))
    np.testing.assert_array_equal(image[5, 321], [75, 226, 198])
    np.testing.assert_array_equal(image[5, 321], image[5, 1])
    for action in ({"right_gripper.pos": -60.}, {"right_gripper.pos": 0.}, {}):
        st._send_controlled_action(action)
        assert st._last_sent["right_gripper.pos"] == -2.
        assert place.trace[-1]["grip_sent_deg"] == -3.
    place.phase = "align"
    draw_ego_modes(image, st._control_label("left"), st._control_label("right"))
    np.testing.assert_array_equal(image[5, 321], [255, 202, 85])


def test_wrist_draws_track_only_on_matching_frame() -> None:
    st = _strategy(freeze=False)
    st._video_detections = {}
    servo = SimpleNamespace(
        active=True, phase=SimpleNamespace(value="servo"), motion_paused=False, waiting_for_track=False,
        camera_range_m=.06, pitch_deg=0., trace=[], tracked=(12, object()),
        feature=lambda box: np.array([215., 112.]), projected_world_up=lambda point: np.array([0., -1.]),
    )
    st._servos["right"] = servo
    obs = {"wrist_right": np.zeros((240, 424, 3), np.uint8)}
    st._video_detections["right"] = SimpleNamespace(frame_id=12, rgb=obs["wrist_right"], boxes=[])
    image = st._annotate_video_frames(obs)["wrist_right"]
    np.testing.assert_array_equal(image[112, 215], [255, 0, 0])
    st._video_detections["right"].frame_id += 1
    image = st._annotate_video_frames(obs)["wrist_right"]
    np.testing.assert_array_equal(image[112, 215], [0, 0, 0])


def test_wrist_track_trails_keep_distinct_frames_and_break_on_track_loss() -> None:
    st = _strategy(freeze=False)
    st._video_detections = {}
    obs = {f"wrist_{side}": np.zeros((240, 424, 3), np.uint8) for side in ("left", "right")}
    for side, y in (("left", 100), ("right", 160)):
        st._servos[side] = SimpleNamespace(
            active=True, phase=SimpleNamespace(value="servo"), motion_paused=False, waiting_for_track=False,
            camera_range_m=.1, pitch_deg=0., trace=[], tracked=(1, np.array([100., y])),
            feature=lambda point: point, projected_world_up=lambda point: None,
        )
        st._video_detections[side] = SimpleNamespace(frame_id=1, rgb=obs[f"wrist_{side}"], boxes=[])
    st._annotate_video_frames(obs)
    for side, y in (("left", 100), ("right", 160)):
        st._servos[side].tracked = (2, np.array([160., y]))
        st._video_detections[side].frame_id = 2
    st._pad_centers["left"] = {1: (130., 100.)}
    st._annotate_video_frames(obs)
    images = st._annotate_video_frames(obs)
    assert len(st._track_trails["left"]) == len(st._track_trails["right"]) == 2
    np.testing.assert_array_equal(images["wrist_left"][100, 130], [255, 36, 30])
    assert images["wrist_left"][160, 130, 0] == 0
    assert images["wrist_right"][160, 130, 0] > 0
    assert not any(frame.any() for frame in obs.values())
    st._video_detections["right"].frame_id = 3
    st._annotate_video_frames(obs)
    assert "right" not in st._track_trails
    st._servos["right"].tracked = (3, np.array([220., 160.]))
    image = st._annotate_video_frames(obs)["wrist_right"]
    assert image[160, 190, 0] == 0


def test_lift_torque_handoff_ignores_act_even_when_no_action_is_available() -> None:
    from openarm_src.grasp.placement import GripHold

    st = _strategy(freeze=False)
    st.config.min_policy_time_s = 0.
    st._grip_targets = {}
    st._placements = {}
    st._grip_holds = {"right": GripHold()}
    st._robot = Mock()
    read = st._robot.right_arm.bus.sync_read_all_states
    read.return_value = {"gripper": {"position": -24.32, "torque": 3.}}
    st._orig_send = lambda command: command
    st._detector = Mock()
    st._detector.latest.return_value = None
    st._cams = {"right": ("wrist_right", Mock())}
    st._save_snapshot = Mock()
    st._save_trace = Mock()
    servo = Mock(active=True, playing_stroke=False, trace=[], _grip_cmd=0.)
    servo.phase.value = "lift"
    st._servos = {"right": servo}

    def lift(*args) -> None:
        servo.trace.append({})
        if len(servo.trace) == 7:
            servo.active = False
            servo.phase.value = "done"

    servo.update.side_effect = lift
    obs = {**OBS, **{f"right_joint_{i}.pos": 0. for i in range(2, 8)}}
    for _ in range(7):
        st._overrides = st._update_servos(obs, 5., 1/30, Mock(), Mock())
    hold = st._grip_holds["right"]
    assert hold.reference_nm == 3. and hold.loaded_deg == -24.32
    read.assert_called_with("gripper", require_fresh=True)
    for policy in ({"right_gripper.pos": -65.}, {}, {"right_gripper.pos": 0.}):
        st._overrides = {}
        st._retain_gripper_targets(obs, st._overrides, 1/30)
        assert st._send_controlled_action(policy)["right_gripper.pos"] == hold.target_deg - hold.trim_deg
    assert hold.trim_deg == 2 / 30


def test_214146_shutdown_interpolation_respects_both_gripper_limits() -> None:
    from openarm_src.rollout_home import _bound_return_grippers

    robot = SimpleNamespace(
        left_arm=SimpleNamespace(config=SimpleNamespace(joint_limits={"gripper": (-60., -1.)})),
        right_arm=SimpleNamespace(config=SimpleNamespace(joint_limits={"gripper": (-65., 0.)})),
    )
    for end in (-1.52, 0.):
        for fraction in np.linspace(0, 1, 151):
            action = {"right_gripper.pos": 1.23 * (1 - fraction) + fraction * end,
                      "left_gripper.pos": -61., "right_joint_7.pos": -8.2}
            sent = _bound_return_grippers(robot, action)
            assert -65. <= sent["right_gripper.pos"] <= 0.
            assert sent["left_gripper.pos"] == -60.
            assert sent["right_joint_7.pos"] == -8.2
            assert action["left_gripper.pos"] == -61.
    robot._grasp_return_limits = {"right_gripper.pos": -23.4}
    assert _bound_return_grippers(robot, {"right_gripper.pos": 0.})["right_gripper.pos"] == -23.4


def test_215527_left_pose_overrides_act_and_interpolation() -> None:
    st = _strategy(freeze=False)
    st._orig_send = lambda cmd: cmd
    pose = {f"left_joint_{i}.pos": float(i) for i in range(1, 8)}
    pose["left_gripper.pos"] = -3.
    st._hold_side_once("left", pose)
    st._hold_side_once("left", dict.fromkeys(pose, 11.))
    st._overrides = {"left_gripper.pos": -55.}
    assert st._control_label("left") == "FROZEN"
    assert st._send_controlled_action({}) == pose
    action = dict.fromkeys(pose, -10.) | {"right_joint_1.pos": 42.}
    assert st._send_controlled_action(action) == pose | {"right_joint_1.pos": 42.}


def test_011403_count_uses_distinct_ego_frames_then_freezes() -> None:
    from openarm_src.grasp.detector import Box, Detection

    st = _strategy(freeze=False)
    st._servos = {}
    st._placements = {}
    st._detector = Mock()
    st._count_history = deque(maxlen=7)
    st._count_stamp = st._count_frame = -1
    st._bottle_count = 0
    boxes = [Box(400, 160, 500, 350, .84), Box(100, 160, 200, 350, .82)]
    for i, count in enumerate([1, 0, 1, 2, 1, 1, 1, 2]):
        st._detector.latest.return_value = Detection("ego", i, float(i), boxes[:count])
        for _ in range(3):
            st._count_bottles(None, float(i))
        assert st._bottle_count == (1 if i >= 6 else 0)


@pytest.mark.parametrize("single_side", ["left", "right"])
def test_single_bottle_releases_only_same_side_then_pair_releases_both(single_side: str) -> None:
    from openarm_src.grasp.detector import Box, Detection

    st = _strategy(freeze=True)
    st.config.home_after_place = True
    st.config.place_once = False
    st._selected_sides = set()
    st._held_poses = {side: {f"{side}_joint_1.pos": 10.} for side in ("left", "right")}
    st._placements = {}
    st._detector = Mock()
    st._side_history, st._count_history = deque(maxlen=7), deque(maxlen=7)
    st._count_stamp = st._count_frame = -1
    st._bottle_count = 0
    for servo in st._servos.values():
        servo.phase = SimpleNamespace(value="idle")
    left = Box(20, 160, 70, 320, .8)
    right = Box(460, 160, 520, 320, .8)
    single = left if single_side == "left" else right
    other = right if single_side == "left" else left
    scenes = [[single]] * 5 + [[other]] * 5 + [[left, right]] * 5
    for i, boxes in enumerate(scenes):
        st._detector.latest.return_value = Detection("ego", i, float(i), boxes, image_hw=(480, 640))
        for _ in range(2):
            st._count_bottles(None, float(i))
        expected = set() if i < 4 else {single_side}
        if i == len(scenes) - 1:
            expected = {"left", "right"}
        assert st._selected_sides == expected
        assert set(st._held_poses) == {"left", "right"} - expected
        if i == 4:
            st._placements[single_side] = SimpleNamespace(phase="placed")
            assert st._placement_finished()
            st._placements.clear()
    assert st._bottle_count == 2
    st._servos["right"].active = True
    overrides = {}
    st._freeze_others(OBS, overrides)
    assert not overrides
    st._placements["right"] = SimpleNamespace(phase="placed")
    assert not st._placement_finished()
    st._placements["left"] = SimpleNamespace(phase="placed")
    assert st._placement_finished()


def test_wrist_has_no_top_left_status_or_fusion_caption() -> None:
    st = _strategy(freeze=False)
    st._video_detections = {}
    for servo in st._servos.values():
        servo.phase = SimpleNamespace(value="servo")
        servo.tracked = None
        servo.camera_range_m = .1
        servo.trace = [dict(fusion="visual", camera_range_mm=100, pad_blocked=1)]
    frames = {f"wrist_{side}": np.full((240, 424, 3), 42, np.uint8) for side in st._servos}
    annotated = st._annotate_video_frames(frames)
    for key in frames:
        np.testing.assert_array_equal(annotated[key][:50], frames[key][:50])


def test_place_once_stops_only_after_completed_opening() -> None:
    st = _strategy(freeze=False)
    st.config.place_once = True
    st._placements = {}
    assert not st._placement_finished()
    for phase in ("carry", "align", "lower", "release", "placed"):
        st._placements["right"] = SimpleNamespace(phase=phase)
        assert st._placement_finished() == (phase == "placed")
    st.config.place_once = False
    assert not st._placement_finished()
    st.config.home_after_place = True
    assert st._placement_finished()
    st._placements["right"].phase = "release"
    assert not st._placement_finished()


def test_home_close_waits_for_arm_feedback_and_completed_release(monkeypatch) -> None:
    from lerobot.rollout.strategies.base import BaseStrategy
    from openarm_src.grasp.kinematics import ARM_JOINTS

    strategy = _strategy(freeze=False)
    strategy._placements = {"right": SimpleNamespace(phase="placed", grip=-60.)}
    strategy._servos["right"].cfg = SimpleNamespace(gripper_closed_deg=0., gripper_speed_deg_s=60.)
    wrapper = Mock()
    wrapper.inner._grasp_returning = True
    wrapper.inner._grasp_return_limits = {"right_gripper.pos": -60.}
    home = {f"right_{joint}.pos": 0. for joint in ARM_JOINTS}
    hw = SimpleNamespace(robot_wrapper=wrapper, initial_position={**home, "right_gripper.pos": 0.})
    arrived = Mock(return_value=True)
    monkeypatch.setattr(BaseStrategy, "return_to_initial_position", staticmethod(arrived))
    monkeypatch.setattr("openarm_src.grasp.ibvs_assist.time.sleep", lambda _: None)
    commands = []
    def read(**kwargs):
        states = {joint: {"position": 0. if commands else 6.} for joint in ARM_JOINTS}
        states["gripper"] = {"position": commands[-1] if commands else -60., "torque": .1}
        return states

    wrapper.inner.right_arm.bus.sync_read_all_states.side_effect = read
    wrapper.send_action.side_effect = lambda action: commands.append(action["right_gripper.pos"])
    assert strategy.return_to_initial_position(hw)
    assert commands[0] == -60. and commands[1] > -60.
    assert all(0. < b-a <= 1.21 for a, b in zip(commands[1:], commands[2:]))
    assert commands[-1] >= -2.
    commands.clear()
    strategy._placements["right"].phase = "release"
    assert strategy.return_to_initial_position(hw) and not commands
    strategy._placements["right"].phase = "placed"
    arrived.return_value = False
    assert not strategy.return_to_initial_position(hw) and not commands
