"""Regression checks for image geometry, both PINNs and matched trial metrics."""

import io
import json
import tempfile
import unittest
from concurrent.futures import Future
from contextlib import redirect_stdout
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from .geometry import (
    GOAL_Z,
    Board,
    TagTracker,
    camera_to_tcp,
    control_translation,
    control_twist,
    interaction,
)
from .pinn import ImagePINN, image_velocity, loss_terms
from .records import RECORDING_VERSION, Settling, Trial, read_json, report, validate_setup
from .train import load_data


def tracker_for_test() -> TagTracker:
    """Create a board and a camera with its principal point off image center."""
    k = np.array([[225.0, 0, 208.0], [0, 225.0, 118.0], [0, 0, 1]])
    return TagTracker(Board(3, 3, tuple(range(9)), 0.018, 0.004), k, np.zeros(5), 424, 240)


class ExperimentTest(unittest.TestCase):
    """Check visual-servo conventions without energizing either arm."""

    @classmethod
    def setUpClass(cls) -> None:
        """Limit CPU threads for the small model and batched JVP tests."""
        torch.set_num_threads(1)

    def test_board_detection(self) -> None:
        """Detect all ordered IDs in a rendered frame and recover the metric pose."""
        tracker = tracker_for_test()
        gray = np.full((240, 424), 255, dtype=np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        for tag, square in zip(
            tracker.board.ids, tracker.raw_pixels(tracker.goal).reshape(-1, 4, 2), strict=True
        ):
            x, y = square[0].round().astype(int)
            side = int(round(square[1, 0] - square[0, 0])) + 1
            gray[y : y + side, x : x + side] = cv2.aruco.generateImageMarker(dictionary, tag, side)
        _, tags, view = tracker.detect(gray)
        self.assertCountEqual(tags, tracker.board.ids)
        self.assertIsNotNone(view)
        self.assertTrue(tracker.converged(view))
        gray[:100] = 255
        _, tags, view = tracker.detect(gray)
        self.assertGreater(len(tags), 0)
        self.assertLess(len(tags), len(tracker.board.ids))
        self.assertIsNone(view)

    def test_large_board_uses_center_tag(self) -> None:
        """Recover the goal pose from the center tag of a board too tall for the image."""
        k = tracker_for_test().k
        board = Board(3, 3, tuple(range(9)), 0.03, 0.03)
        tracker = TagTracker(board, k, np.zeros(5), 424, 240)
        self.assertEqual(tracker.servo_ids, (4,))
        self.assertEqual(tracker.goal.shape, (4, 2))
        gray = np.full((240, 424), 255, dtype=np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        for tag in (4, 5):
            tag_xyz = board.points().reshape(-1, 4, 3)[tag] + tracker.goal_translation
            pixels = tracker.raw_pixels(tag_xyz[:, :2] / tag_xyz[:, 2, None])
            x, y = pixels[0].round().astype(int)
            side = int(round(pixels[1, 0] - pixels[0, 0])) + 1
            gray[y : y + side, x : x + side] = cv2.aruco.generateImageMarker(dictionary, tag, side)
        _, tags, view = tracker.detect(gray)
        self.assertCountEqual(tags, (4, 5))
        self.assertIsNotNone(view)
        self.assertTrue(tracker.converged(view))
        gray[:, :280] = 255
        _, tags, view = tracker.detect(gray)
        self.assertEqual(tags, [5])
        self.assertIsNone(view)

    def test_explicit_servo_tags_keep_board_origin(self) -> None:
        """Retain the full board origin even when the selected tag is off-center."""
        k = tracker_for_test().k
        board = Board(3, 3, tuple(range(9)), 0.03, 0.03)
        tracker = TagTracker(board, k, np.zeros(5), 424, 240, servo_ids=(5,))
        view = tracker.pose(tracker.goal)
        self.assertIsNotNone(view)
        np.testing.assert_allclose(view.translation, tracker.goal_translation, atol=1e-9)
        self.assertTrue(tracker.converged(view))
        with self.assertRaisesRegex(ValueError, "Requested servo tags do not fit"):
            TagTracker(board, k, np.zeros(5), 424, 240, servo_ids=(0,))

    def test_single_tag_goal_depth(self) -> None:
        """Require the configured Z even when the tag is centered."""
        tracker = TagTracker(Board(1, 1, (0,), 0.03, 0), tracker_for_test().k, np.zeros(5), 424, 240)
        center_ray = np.r_[tracker.normalized(tracker.center[None])[0], 1.0]
        for distance in (GOAL_Z, GOAL_Z / 2):
            xyz = tracker.object_points + distance * center_ray
            view = tracker.pose(xyz[:, :2] / xyz[:, 2, None])
            self.assertIsNotNone(view)
            self.assertAlmostEqual(tracker.errors(view)[1][2], distance - GOAL_Z)
            self.assertEqual(tracker.converged(view), distance == GOAL_Z)

    def test_recorded_servo_tags_determine_training_shape(self) -> None:
        """Use four corners for a center-only recording and reject different tag IDs."""
        setup = {
            "board": {"ids": list(range(9))},
            "camera": {},
            "handeye": {},
            "side": "right",
            "urdf_sha256": "test",
            "servo_ids": [4],
        }
        sample = {
            "s0": [[0, 0]] * 4,
            "s1": [[0, 0]] * 4,
            "z0": [0.07] * 4,
            "z1": [0.07] * 4,
            "tcp_xyz_m": [0.1, 0.2, 0.3],
            "v_cam": [0] * 6,
            "dt_s": 0.07,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.jsonl"
            path.write_text(
                json.dumps({"version": RECORDING_VERSION, "setup": setup}) + "\n" + json.dumps(sample) + "\n"
            )
            _, data = load_data([path])
            self.assertEqual(data.tensors[0].shape, (1, 4, 2))
            np.testing.assert_allclose(data.tensors[2], [[0.1, 0.2, 0.3]])
            with self.assertRaisesRegex(ValueError, "servo tag IDs"):
                load_data([path], {**setup, "servo_ids": [5]})
            val = Path(tmp) / "header_only_val.jsonl"
            val.write_text(json.dumps({"version": 1, "setup": setup}) + "\n")
            with self.assertRaisesRegex(ValueError, r"No usable transitions in .*header_only_val\.jsonl"):
                load_data([val], setup)
            joint_recording = Path(tmp) / "legacy.jsonl"
            joint_sample = {k: v for k, v in sample.items() if k != "tcp_xyz_m"}
            joint_sample["q_rad"] = [0.0] * 7
            joint_recording.write_text(
                json.dumps({"version": 1, "setup": setup}) + "\n" + json.dumps(joint_sample) + "\n"
            )
            model = Mock()
            model.fk.return_value = (np.eye(3), np.array([0.3, 0.2, 0.1]))
            with patch(f"{load_data.__module__}.arm_for_recording", return_value=model):
                _, combined = load_data([path, joint_recording])
            np.testing.assert_allclose(combined.tensors[2], [[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]])
            np.testing.assert_array_equal(model.fk.call_args.args[0], np.zeros(7))
        legacy = {key: value for key, value in setup.items() if key != "servo_ids"}
        validate_setup(legacy, {**legacy, "servo_ids": list(range(9))})

    def test_interaction_signs(self) -> None:
        """Match the image interaction matrix to finite camera motion in all six directions."""
        tracker = tracker_for_test()
        xyz = tracker.object_points + np.array([0.008, -0.004, 0.11])
        points = xyz[:, :2] / xyz[:, 2, None]
        analytic = interaction(points, xyz[:, 2])
        for axis, twist in enumerate(np.eye(6)):
            dt = 1e-7
            moved = (xyz - dt * twist[:3]) @ cv2.Rodrigues(dt * twist[3:])[0]
            flown = ((moved[:, :2] / moved[:, 2, None] - points) / dt).ravel()
            np.testing.assert_allclose(flown, analytic[:, axis], atol=2e-5)
        tcp = camera_to_tcp(np.eye(3), np.array([1.0, 0.0, 0.0]), np.array([0, 0, 0, 0, 0, 1]))
        np.testing.assert_array_equal(tcp, [0, -1, 0, 0, 0, 1])

    def test_distorted_camera_center(self) -> None:
        """Place the board center at the center of the displayed raw image."""
        tracker = tracker_for_test()
        distorted = TagTracker(tracker.board, tracker.k, np.array([-0.14, 0.08, 0.01, 0.01, 0.0]), 424, 240)
        normalized_center = (distorted.goal_translation[:2] / distorted.goal_translation[2])[None]
        np.testing.assert_allclose(distorted.raw_pixels(normalized_center)[0], distorted.center, atol=1e-8)

    def test_camera_speed_limits_preserve_twist_direction(self) -> None:
        """Scale translation and rotation together when either reaches its speed limit."""
        error = np.array([[1.0, 0.0], [0.0, 0.0], [0.5, 0.0]])
        twist = control_twist(np.eye(6), error, 1.0)
        np.testing.assert_allclose(twist, [-0.02, 0, 0, 0, -0.01, 0], atol=1e-10)

    def test_xyz_feedback_uses_only_the_translation_columns(self) -> None:
        """Changing a PINN's angular Jacobian columns leaves the XYZ command unchanged."""
        tracker = tracker_for_test()
        rotation = cv2.Rodrigues(np.array([0.45, -0.1, 0.1]))[0]
        xyz = tracker.object_points @ rotation.T + tracker.goal_translation + [0.02, 0, 0.02]
        view = tracker.pose(xyz[:, :2] / xyz[:, 2, None])
        goal = tracker.fixed_orientation_goal(rotation)
        error = view.points - goal
        jacobian = interaction(view.points, view.depth)
        velocity = control_translation(jacobian, error, 1.0, 0.01)
        uncapped = control_translation(jacobian, error, 1.0, None)
        jacobian[:, 3:] = 2000.0
        np.testing.assert_allclose(control_translation(jacobian, error, 1.0, 0.01), velocity)
        np.testing.assert_allclose(control_translation(jacobian, error, 1.0, None), uncapped)
        self.assertAlmostEqual(float(np.linalg.norm(velocity)), 0.01)
        self.assertGreater(float(np.linalg.norm(uncapped)), 0.01)
        np.testing.assert_allclose(velocity, uncapped * (0.01 / np.linalg.norm(uncapped)))
        self.assertLess(float(error.ravel() @ jacobian[:, :3] @ velocity), 0)

    def test_xyz_trial_latches_stable_wrist_and_sends_visual_corrections(self) -> None:
        """Exercise the live path from a slipping wrist to calibrated image feedback."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        tracker = TagTracker(Board(1, 1, (0,), 0.03, 0), tracker_for_test().k, np.zeros(5), 424, 240)
        initial_center = np.array([0.008, -0.01, 0.155])
        board = tracker.object_points + initial_center

        def fk(joints):
            return cv2.Rodrigues(np.radians([0, 0, joints[6]]))[0], joints[:3] / 100

        def solve(joints, displacement):
            rotation, _ = fk(joints)
            return np.r_[100 * (rotation @ displacement[:3]), 0, 0, 0, np.degrees(displacement[5])]

        experiment = live.Experiment.__new__(live.Experiment)
        experiment.tracker = tracker
        experiment.period = 1 / 15
        experiment.rotation, experiment.position = np.eye(3), np.zeros(3)
        experiment.calibrated_xyz = True
        experiment.method = SimpleNamespace(get=lambda: "ibvs")
        experiment.controllers = {"ibvs": (None, None)}
        experiment.model = SimpleNamespace(
            fk=fk,
            clip_deg=lambda target: target,
            deg_to_q=lambda target: target,
            q_to_deg=lambda delta: delta,
            tcp_twist_to_dq=solve,
            pin=SimpleNamespace(log3=lambda rotation: cv2.Rodrigues(rotation)[0].ravel()),
        )
        experiment.follower = SimpleNamespace(send_action=Mock(side_effect=lambda action: action))
        joints = np.r_[np.zeros(7), -55.0]
        experiment.start = {
            "id": "xyz",
            "setup": {},
            "joints_deg": joints.tolist(),
            "points": (board[:, :2] / board[:, 2, None]).tolist(),
        }
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            experiment.args = SimpleNamespace(output=Path(tmp), hz=15, gain=1.0, timeout=60.0)
            experiment._start_trial(joints, 0.0)
            for index in range(1, 902):
                stamp = index / 15
                joints = experiment.last_command.copy()
                # Replay initial wrist sag until the controller latches the settled pose.
                if experiment.xyz_orientation is None:
                    joints[6] = -0.65
                q = joints[:7]
                rotation, position = fk(q)
                observed = (board - position) @ rotation
                view = tracker.pose(observed[:, :2] / observed[:, 2, None])
                with patch.object(live.time, "perf_counter", return_value=stamp):
                    experiment._trial_step(
                        stamp,
                        view,
                        1,
                        joints,
                        q,
                        position,
                        (rotation, position),
                        index > 1,
                    )
                if experiment.trial is None:
                    break
            self.assertIsNone(experiment.trial, experiment.result)
            recorded = read_json(next(Path(tmp).glob("ibvs_*/summary.json")))
        self.assertEqual(recorded["status"], "converged")
        self.assertGreater(recorded["visual_steps"], 0)
        self.assertEqual(recorded["steps"], recorded["visual_steps"])
        self.assertLess(recorded["final_px"], recorded["initial_px"])
        self.assertAlmostEqual(joints[6], -0.65, places=6)

    def test_xyz_assist_torque_is_bounded(self) -> None:
        """Limit wrist trim even if the actuators keep lagging behind a held target."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        experiment = live.Experiment.__new__(live.Experiment)
        experiment.trial = SimpleNamespace(method="ibvs", xyz_only=True, wrist_trim_nm=[0.0, 0.0])
        experiment.gravity = SimpleNamespace(torque=lambda _: np.zeros(7))
        experiment.follower = SimpleNamespace(send_action=Mock(side_effect=lambda action, **kwargs: action))
        measured = np.r_[np.zeros(7), -55.0]
        target = measured.copy()
        target[5:7] = [-1.2, 1.2]
        experiment._send(target, measured)
        self.assertEqual(experiment.trial.wrist_trim_nm, [0.0, 0.0])
        target[5:7] = [-0.8, 0.8]
        for _ in range(60):
            experiment._send(target, measured)
        limit = live.XYZ_WRIST_TRIM_LIMIT_NM
        self.assertEqual(experiment.trial.wrist_trim_nm, [-limit, limit])
        torque = experiment.follower.send_action.call_args.kwargs["feedforward_nm"]
        self.assertEqual(torque["joint_6"], -limit)
        self.assertEqual(torque["joint_7"], limit)
        self.assertTrue(
            all(value == 0 for name, value in torque.items() if name not in ("joint_6", "joint_7"))
        )
        experiment.trial = None
        experiment._send(measured, measured)
        self.assertEqual(experiment.follower.send_action.call_args.kwargs["feedforward_nm"], torque)

    def test_off_axis_feedback_direction(self) -> None:
        """Check that the six-axis command reduces image error at a fixed off-axis pose."""
        tracker = tracker_for_test()
        rotation = cv2.Rodrigues(np.array([0.18, -0.13, 0.23]))[0]
        xyz = tracker.object_points @ rotation.T + np.array([0.011, -0.013, 0.12])
        view = tracker.pose(xyz[:, :2] / xyz[:, 2, None])
        self.assertIsNotNone(view)
        error = view.points - tracker.goal
        analytic = interaction(view.points, view.depth)
        for method in ("ibvs", "mlp", "pinnsformer"):
            with self.subTest(method=method):
                jacobian = analytic
                if method != "ibvs":
                    model = ImagePINN(method, len(tracker.goal))
                    jacobian = model.camera_jacobian(view.points, view.depth, np.zeros(3), 1 / 15)
                twist = control_twist(jacobian, error, 1)
                self.assertLess(float(error.ravel() @ (analytic @ twist)), 0)

    def test_loss_and_jacobian(self) -> None:
        """Check the loss gradients, hard constraints and deployment Jacobian of both models."""
        tracker = tracker_for_test()
        s = torch.tensor(tracker.goal, dtype=torch.float32)[None].repeat(3, 1, 1)
        z = torch.full(s.shape[:2], 0.07)
        tcp_xyz = torch.zeros(3, 3)
        v = torch.tensor([[0.001, 0.002, -0.005, -0.01, 0.01, 0.03]]).repeat(3, 1)
        t = torch.full((3, 1), 1 / 15)
        s1 = s + t.unsqueeze(-1) * image_velocity(s, z, v) + 0.0001
        for kind in ("mlp", "pinnsformer"):
            with self.subTest(kind=kind):
                model = ImagePINN(kind, s.shape[1])
                np.testing.assert_allclose(
                    model.camera_jacobian(s[0].numpy(), z[0].numpy(), tcp_xyz[0].numpy(), 1 / 15),
                    interaction(s[0].numpy(), z[0].numpy()),
                    atol=3e-4,
                )
                terms, error = loss_terms(
                    model,
                    (s, z, tcp_xyz, v, t, s1, z),
                    torch.stack((t / 4, 3 * t / 4)),
                    torch.tensor([320.0, 330.0]),
                )
                self.assertGreater(terms[0].item(), 0)
                self.assertGreater(terms[1].item(), 0)
                self.assertGreater(error.item(), 0)
                self.assertEqual([part.item() for part in terms[2:]], [0.0, 0.0])
                sum(terms).backward()
                self.assertTrue(
                    all(
                        parameter.grad is not None and torch.isfinite(parameter.grad).all()
                        for parameter in model.parameters()
                    )
                )
                torch.optim.SGD(model.parameters(), lr=0.01).step()
                jacobian = model.camera_jacobian(s[0].numpy(), z[0].numpy(), tcp_xyz[0].numpy(), t[0].item())
                self.assertGreater(np.max(np.abs(jacobian - interaction(s[0].numpy(), z[0].numpy()))), 0)
                with torch.no_grad():
                    torch.testing.assert_close(
                        model(s, z, tcp_xyz, v, torch.zeros_like(t)), s, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        model(s, z, tcp_xyz, torch.zeros_like(v), t), s, rtol=0, atol=0
                    )
                    displacement = (model(s, z, tcp_xyz, v, t) - s)[0].numpy()
                np.testing.assert_allclose(
                    displacement.ravel(), t[0].item() * (jacobian @ v[0].numpy()), atol=2e-8
                )

    def test_manual_following_while_vision_is_busy(self) -> None:
        """Send absolute leader angles at the record cadence and hold on stale feedback."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        experiment = live.Experiment.__new__(live.Experiment)
        experiment.start = None
        camera = SimpleNamespace(
            frame_lock=Lock(),
            latest_color_frame=np.zeros((8, 8, 3)),
            latest_timestamp=1.0,
        )
        joints = np.full(8, 3.0)
        motors = live.MOTORS
        leader_start = dict.fromkeys(motors, 0.0)
        leader_moved = {**leader_start, "joint_1": 11.0, "joint_2": -4.0}
        experiment.leader_gc = SimpleNamespace(
            fresh_positions=Mock(
                side_effect=[leader_start, leader_moved, ConnectionError("No fresh leader feedback")]
            )
        )
        experiment.follower = SimpleNamespace(
            send_action=Mock(side_effect=lambda action: action), bus=object()
        )
        experiment.root = SimpleNamespace(update=Mock(side_effect=lambda: None))
        experiment._tick = Mock()
        experiment.period = 0.05
        experiment.pending = "clutch"
        experiment.quit = False
        experiment.trial = None

        def update() -> None:
            if experiment.root.update.call_count == 4:
                experiment.pending = "quit"

        experiment.root.update.side_effect = update
        vision = SimpleNamespace(submit=Mock(return_value=Future()))
        with (
            patch.object(live, "motor_positions", return_value=joints),
            patch.object(live.time, "perf_counter", side_effect=[1.0, 1.0, 1.03, 1.06]),
            patch.object(live, "CycleTimer") as timer,
        ):
            experiment._control_loop(camera, vision)

        timer.assert_called_once_with(30, records_data=False)
        vision.submit.assert_called_once()
        experiment._tick.assert_not_called()
        hold_at_start, engaged, moving, stale_hold, quit_hold = experiment.follower.send_action.call_args_list
        self.assertEqual(engaged.args[0], {f"{name}.pos": pos for name, pos in leader_start.items()})
        self.assertEqual(moving.args[0], {f"{name}.pos": pos for name, pos in leader_moved.items()})
        self.assertEqual(stale_hold, hold_at_start)
        self.assertEqual(quit_hold, hold_at_start)
        self.assertFalse(experiment.manual_following)

    def test_recording_counter_tracks_written_motion(self) -> None:
        """Show why capture skipped a sample and count only transitions written to disk."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        tracker = tracker_for_test()
        view = tracker.pose(tracker.goal)
        experiment = live.Experiment.__new__(live.Experiment)
        experiment.manual_following = True
        experiment.previous_sample = None
        experiment.record = io.StringIO()
        experiment.record_count = 0
        experiment.model = SimpleNamespace(
            pin=object(), deg_to_q=lambda q: q, fk=lambda q: (np.eye(3), np.zeros(3))
        )
        experiment.rotation = np.eye(3)
        experiment.position = np.zeros(3)
        joints = np.zeros(8)
        experiment._record_transition(1.0, None, joints, True)
        self.assertIn("tags in view", experiment.record_status)
        with patch.object(live, "camera_velocity", side_effect=[np.zeros(6), np.ones(6) * 0.01]):
            experiment._record_transition(1.05, view, joints, True)
            experiment._record_transition(1.10, view, joints, True)
            self.assertEqual(experiment.record_count, 0)
            self.assertIn("Move the leader", experiment.record_status)
            experiment._record_transition(1.15, view, joints, True)
        self.assertEqual(experiment.record_count, 1)
        row = json.loads(experiment.record.getvalue())
        self.assertAlmostEqual(row["dt_s"], 0.05)

    def test_return_uses_saved_joints_with_bounded_speed(self) -> None:
        """Return the follower to all eight saved angles before any trial begins."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        experiment = live.Experiment.__new__(live.Experiment)
        experiment.trial = experiment.return_motion = experiment.leader_gc = None
        target = np.array([-8.0, 13.0, 3.0, 48.0, -2.0, -4.0, 8.0, -7.0])
        joints = np.array([0.0, 0.0, 0.0, 45.0, 0.0, 0.0, 0.0, -3.0])
        experiment.start = {"joints_deg": target.tolist()}
        experiment.follower = SimpleNamespace(
            config=SimpleNamespace(joint_limits=dict.fromkeys(live.MOTORS, (-100.0, 100.0))),
            send_action=Mock(side_effect=lambda action: action),
        )
        experiment.model = SimpleNamespace(clip_deg=lambda value: value)
        experiment._begin_return(joints)
        steps = experiment.return_motion.steps
        for tick in range(steps + live.SETTLE_FRAMES):
            experiment._return_step(joints, tick / live.MANUAL_FPS)
            command = experiment.last_command
            self.assertLessEqual(
                np.max(np.abs(command - joints)), live.RETURN_SPEED_DEG_S / live.MANUAL_FPS + 1e-9
            )
            joints = command
        np.testing.assert_allclose(joints, target)
        self.assertIsNone(experiment.return_motion)
        self.assertIsNone(experiment.trial)
        self.assertIn("Returned to saved joints", experiment.result)

    def test_run_opens_gripper_before_queued_trial(self) -> None:
        """Open only the gripper at startup and accept Space while it moves."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        rig = tracker_for_test()
        saved = {"id": "a", "setup": {}, "joints_deg": [0.0] * 8, "points": rig.goal.tolist()}
        root = Mock()
        feedback = np.full(8, 8.0)
        feedback[-1] = 0.0

        def send(action):
            feedback[:] = list(action.values())
            return action

        follower = SimpleNamespace(
            bus=object(),
            config=SimpleNamespace(joint_limits={"gripper": (-65, 0)}),
            send_action=Mock(side_effect=send),
        )
        model = SimpleNamespace(
            clip_deg=lambda q: q, deg_to_q=lambda q: q, fk=lambda q: (np.eye(3), np.zeros(3))
        )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.multiple(
                live.tk, Label=Mock(), StringVar=Mock(), Frame=Mock(), OptionMenu=Mock(), Button=Mock()
            ),
        ):
            output = Path(tmp)
            args = SimpleNamespace(hz=15, gain=1.0, timeout=35.0, output=output, start=output / "start.json")
            experiment = live.Experiment(
                args,
                root,
                follower,
                None,
                model,
                rig,
                {},
                np.eye(3),
                np.zeros(3),
                saved,
                {"ibvs": (None, None)},
            )
            experiment.method.get.return_value = "ibvs"

            def clock() -> float:
                return 1 + root.update.call_count / live.MANUAL_FPS

            def update() -> None:
                if root.update.call_count == 2:
                    experiment.pending = "start"
                if experiment.trial is not None or root.update.call_count > 100:
                    experiment.pending = "quit"

            root.update.side_effect = update
            camera = Mock(frame_lock=Lock(), latest_color_frame=np.zeros((8, 8, 3)))
            type(camera).latest_timestamp = property(lambda _: clock())
            with (
                patch.object(live, "motor_positions", side_effect=lambda _: feedback.copy()),
                patch.object(live.time, "perf_counter", side_effect=clock),
                patch.object(live, "CycleTimer"),
                redirect_stdout(io.StringIO()),
            ):
                experiment._control_loop(camera, SimpleNamespace(submit=Mock(return_value=Future())))
            trial = read_json(next(output.glob("ibvs_*/summary.json")))

        self.assertEqual(saved["joints_deg"][-1], 0.0)
        self.assertEqual(trial["initial_joints_deg"][-1], -55.0)
        self.assertEqual(trial["settings"]["shared"]["gripper_target_deg"], -55.0)
        for command in follower.send_action.call_args_list:
            self.assertEqual(list(command.args[0].values())[:7], [8.0] * 7)

    def test_escape_cancels_return_without_leader(self) -> None:
        """Allow the operator to stop the saved-start motion while the vision worker is busy."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        experiment = live.Experiment.__new__(live.Experiment)
        experiment.trial = experiment.leader_gc = None
        experiment.start = {"joints_deg": [-8.0] * 8}
        experiment.model = SimpleNamespace(clip_deg=lambda value: value)
        experiment.follower = SimpleNamespace(
            bus=object(),
            config=SimpleNamespace(joint_limits=dict.fromkeys(live.MOTORS, (-100.0, 100.0))),
            send_action=Mock(side_effect=lambda action: action),
        )
        experiment.root = SimpleNamespace(update=Mock())
        experiment.period = 1 / 15
        experiment.pending = "return"
        experiment.quit = False
        camera = SimpleNamespace(
            frame_lock=Lock(),
            latest_color_frame=np.zeros((8, 8, 3)),
            latest_timestamp=1.0,
        )

        def update() -> None:
            if experiment.root.update.call_count == 3:
                experiment.pending = "stop"
            elif experiment.root.update.call_count == 5:
                experiment.pending = "quit"

        experiment.root.update.side_effect = update
        with (
            patch.object(live, "motor_positions", return_value=np.zeros(8)),
            patch.object(live.time, "perf_counter", side_effect=[1.0, 1.0, 1.03, 1.10]),
            patch.object(live, "CycleTimer"),
        ):
            experiment._control_loop(camera, SimpleNamespace(submit=Mock(return_value=Future())))
        hold, first, second, stopped, quit_hold = experiment.follower.send_action.call_args_list
        self.assertLess(second.args[0]["joint_1.pos"], first.args[0]["joint_1.pos"])
        self.assertEqual(stopped, hold)
        self.assertEqual(quit_hold, hold)
        self.assertIsNone(experiment.return_motion)
        self.assertIsNone(experiment.trial)

    def test_space_starts_from_mismatched_joints_while_tag_detection_is_pending(self) -> None:
        """Start timing on Space and hold the measured joints until valid corners arrive."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        experiment = live.Experiment.__new__(live.Experiment)
        experiment.trial = None
        experiment.quit = False
        experiment.pending = "start"
        experiment.model = SimpleNamespace(
            clip_deg=lambda value: value, deg_to_q=lambda value: value, fk=lambda q: (np.eye(3), np.zeros(3))
        )
        experiment.position = np.zeros(3)
        experiment.rotation = np.eye(3)
        experiment.tracker = tracker_for_test()
        experiment.gravity = SimpleNamespace(torque=Mock(return_value=np.array([0, 0, 0, 1.5, 0, 0, 0])))
        experiment.record = None
        experiment.last_joints = None
        experiment.stationary = Settling()
        experiment._show = Mock()
        experiment.method = SimpleNamespace(get=lambda: "ibvs")
        experiment.controllers = {"ibvs": (None, None)}
        experiment.start = {"id": "a", "setup": {}, "joints_deg": [0.0] * 8}
        experiment.period = 1 / 15
        experiment.follower = SimpleNamespace(
            bus=object(), send_action=Mock(side_effect=lambda action, **kwargs: action)
        )
        experiment.root = SimpleNamespace(update=Mock())
        camera = SimpleNamespace(
            frame_lock=Lock(), latest_color_frame=np.zeros((8, 8, 3)), latest_timestamp=10.0
        )
        current = np.full(8, 8.0)
        current[-1] = 0.0
        detection = Future()

        def update() -> None:
            if experiment.root.update.call_count == 2:
                self.assertIsNotNone(experiment.trial)
                self.assertEqual(experiment.trial.started_at, 10.0)
                self.assertIsNone(experiment.trial.first_view_s)
                detection.set_result(([], [], None))
            elif experiment.root.update.call_count == 3:
                self.assertEqual(experiment.trial.frames, 1)
                experiment.pending = "quit"

        experiment.root.update.side_effect = update
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            experiment.args = SimpleNamespace(output=output, hz=15, gain=1.0, timeout=35.0)
            with (
                patch.object(live, "motor_positions", return_value=current),
                patch.object(live.time, "perf_counter", side_effect=[10.0, 10.0, 10.03, 10.04, 10.06]),
                patch.object(live, "CycleTimer"),
                redirect_stdout(io.StringIO()),
            ):
                experiment._control_loop(camera, SimpleNamespace(submit=Mock(return_value=detection)))
            summary = read_json(next(output.glob("ibvs_*/summary.json")))
        self.assertEqual(summary["start_joint_error_deg"], 8.0)
        self.assertEqual(summary["initial_joints_deg"], current.tolist())
        self.assertEqual(summary["steps"], 0)
        self.assertIsNone(summary["initial_px"])
        self.assertFalse(summary["matched_start"])
        commands = experiment.follower.send_action.call_args_list
        self.assertGreaterEqual(len(commands), 4)
        for command in commands:
            self.assertEqual(list(command.args[0].values()), current.tolist())
            self.assertEqual(command.kwargs["feedforward_nm"]["joint_4"], 1.5)

    def test_servo_pauses_reacquires_and_times_out_on_lost_tag(self) -> None:
        """Keep the last target, require consecutive detections, and finish on timeout."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")
        tracker = tracker_for_test()
        view = tracker.pose(tracker.goal)
        experiment = live.Experiment.__new__(live.Experiment)
        joints = np.zeros(8)
        pose = (np.eye(3), np.zeros(3))
        experiment.tracker = tracker
        experiment.start = {
            "id": "a",
            "setup": {},
            "joints_deg": joints.tolist(),
            "points": tracker.goal.tolist(),
        }
        experiment.args = SimpleNamespace(timeout=35.0)
        experiment.reference = pose[1]
        experiment.last_command = joints.copy()
        experiment.follower = SimpleNamespace(send_action=Mock(side_effect=lambda action: action))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            output = Path(tmp)
            trial = Trial(output, "ibvs", experiment.start, {}, 1.0, joints)
            experiment.trial = trial
            trial.log(1.0, 9, view, tracker, joints, None)

            def step(at, observation):
                with patch.object(live.time, "perf_counter", return_value=at):
                    experiment._trial_step(
                        at,
                        observation,
                        0 if observation is None else 9,
                        joints,
                        joints[:7],
                        pose[1],
                        pose,
                        True,
                    )

            step(1.06, None)
            self.assertEqual(experiment.follower.send_action.call_count, 0)
            step(1.12, view)
            step(1.18, None)
            step(1.24, view)
            step(1.30, view)
            self.assertEqual(experiment.follower.send_action.call_count, 0)
            self.assertEqual(trial.reacquisitions, 0)
            step(1.36, view)
            self.assertEqual(trial.reacquisitions, 1)
            self.assertIsNone(trial.target_lost_at)
            step(1.42, None)
            step(2.43, view)
            summary = read_json(output / "summary.json")
            self.assertEqual(summary["status"], "lost_target")
            self.assertEqual(summary["target_reacquisitions"], 1)

    def test_servo_keeps_command_reference_and_stops_on_joint_drift(self) -> None:
        """Apply small steps to the commanded pose and log excessive follower drift."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        experiment = live.Experiment.__new__(live.Experiment)
        experiment.tracker = tracker_for_test()
        view = experiment.tracker.pose(experiment.tracker.goal + [0.02, 0])
        self.assertIsNotNone(view)
        experiment.args = SimpleNamespace(timeout=35.0, gain=1.0)
        experiment.period = 1 / 15
        experiment.controllers = {"ibvs": (None, None)}
        experiment.rotation = np.eye(3)
        experiment.position = experiment.reference = np.zeros(3)
        pose = (experiment.rotation, experiment.position)
        experiment.model = SimpleNamespace(
            tcp_twist_to_dq=lambda q, twist: np.radians([1.0, 0, 0, 0, 0, 0, 0]),
            q_to_deg=np.degrees,
            deg_to_q=np.radians,
            clip_deg=lambda target: target,
            fk=lambda q: pose,
        )
        experiment.gravity = SimpleNamespace(torque=Mock(return_value=np.array([100.0, -100, 1, 0, 0, 0, 0])))
        experiment.follower = SimpleNamespace(send_action=Mock(side_effect=lambda action, **kwargs: action))
        joints = np.array([0.0] * 7 + [-55.0])
        experiment.last_command = joints.copy()
        experiment.start = {
            "id": "a",
            "setup": {},
            "joints_deg": joints.tolist(),
            "points": view.points.tolist(),
        }
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            output = Path(tmp)
            experiment.trial = Trial(output, "ibvs", experiment.start, {}, 1.0, joints)
            joints[0] = -0.7
            with patch.object(live.time, "perf_counter", return_value=1.1):
                experiment._trial_step(1.1, view, 9, joints, np.radians(joints[:7]), pose[1], pose, True)
            sent = experiment.follower.send_action.call_args
            self.assertAlmostEqual(sent.args[0]["joint_1.pos"], 0.05)
            torque = sent.kwargs["feedforward_nm"]
            self.assertEqual(torque["joint_1"], live.TAU_LIMIT[0])
            self.assertEqual(torque["joint_2"], -live.TAU_LIMIT[1])
            self.assertNotIn("gripper", torque)
            np.testing.assert_allclose(experiment.gravity.torque.call_args.args[0], joints[:7])
            joints[0] = -1.2
            with patch.object(live.time, "perf_counter", return_value=1.2):
                experiment._trial_step(1.2, view, 9, joints, np.radians(joints[:7]), pose[1], pose, False)
            self.assertEqual(experiment.last_command[0], -1.2)
            summary = read_json(output / "summary.json")
        self.assertEqual(summary["status"], "tracking_error")
        self.assertEqual(summary["steps"], 1)
        self.assertAlmostEqual(summary["max_joint_tracking_error_deg"], 1.25)
        failure = summary["tracking_failure"]
        self.assertEqual(failure["joint"], "joint_1")
        self.assertAlmostEqual(failure["elapsed_s"], 0.2)
        self.assertAlmostEqual(failure["commanded_deg"][0], 0.05)
        self.assertAlmostEqual(failure["measured_deg"][0], -1.2)
        self.assertAlmostEqual(failure["command_minus_measured_deg"][0], 1.25)

    def test_servo_can_disable_step_cap_while_enforcing_follower_lag(self) -> None:
        """Exercise the lag wait, tracking envelope and IK fallback for a saturated joint."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        tracker = tracker_for_test()
        view = tracker.pose(tracker.goal)
        pose = (np.eye(3), np.zeros(3))
        experiment = live.Experiment.__new__(live.Experiment)
        experiment.trial = SimpleNamespace(
            method="mlp",
            xyz_only=True,
            started_at=0.0,
            tracking_wait_since=None,
            max_joint_tracking_error_deg=0.0,
            tracking_failure=None,
        )
        experiment.args = SimpleNamespace(timeout=60.0)
        experiment.start = {"joints_deg": [0.0] * 7 + [-55.0]}
        experiment.result = ""
        experiment.position = experiment.reference = pose[1]
        experiment.xyz_orientation = pose[0]
        experiment.last_command = np.array(experiment.start["joints_deg"])
        experiment.model = SimpleNamespace(
            tcp_twist_to_dq=lambda q, twist: np.radians([1.0, 0, 0, 0, 0, 0, 0]),
            q_to_deg=np.degrees,
            deg_to_q=np.radians,
            clip_deg=lambda target: target,
            fk=lambda q: pose,
        )
        experiment._send = Mock(side_effect=lambda target, measured: target)
        measured = experiment.last_command.copy()

        def step(at):
            with patch.object(live.time, "perf_counter", return_value=at):
                return experiment._send_servo_step(
                    at, view, measured, np.radians(measured[:7]), pose, np.zeros(6)
                )

        status, command = step(1.0)
        self.assertEqual(status, "")
        self.assertAlmostEqual(command[0], 0.05)
        experiment.joint_step_limit_deg = None
        status, command = step(1.1)
        self.assertEqual(status, "")
        self.assertAlmostEqual(command[0], 0.2)
        experiment.servo_speed_scale = 0.3
        faster_target = experiment._servo_joint_target(measured[:7], np.radians([1.0, 0, 0, 0, 0, 0, 0]))
        self.assertAlmostEqual(faster_target[0], 0.3)
        experiment.servo_speed_scale = live.AUTO_SPEED_SCALE
        measured[0] = -0.75
        self.assertEqual(step(1.2), ("", None))
        self.assertEqual(step(3.3), ("tracking_stalled", None))
        self.assertEqual(experiment._send.call_count, 2)

        experiment.xyz_command_lag_limit_deg = None
        status, command = step(3.4)
        self.assertEqual(status, "")
        self.assertAlmostEqual(command[0], 0.15)
        self.assertIsNone(experiment.trial.tracking_wait_since)
        measured[0] = -0.81

        def blocked_ik(q, twist, *, locked_joints=None):
            if locked_joints is not None:
                np.testing.assert_array_equal(locked_joints, [True, False, False, False, False, False, False])
                return np.zeros(7)
            return np.radians([1, 0.5, 0, 0, 0, 0, 0])

        experiment.model.tcp_twist_to_dq = blocked_ik
        status, command = step(3.5)
        self.assertEqual(status, "")
        self.assertAlmostEqual(command[0] - measured[0], live.COMMAND_LAG_LIMIT_DEG)
        self.assertAlmostEqual(command[1], command[0] / 2)
        experiment.last_command = command
        measured[0] -= 0.021856938854460384  # One feedback tick from the recorded J6 event.
        self.assertFalse(experiment._tracking_exceeded(measured, 3.6))
        status, command = step(3.6)
        self.assertEqual(status, "")
        self.assertAlmostEqual(command[0] - measured[0], live.COMMAND_LAG_LIMIT_DEG)
        experiment.last_command = command
        self.assertEqual(step(3.7), ("", None))
        self.assertEqual(step(5.8), ("tracking_stalled", None))
        measured[0] -= 0.11
        self.assertEqual(step(5.9), ("tracking_error", None))
        self.assertEqual(experiment._send.call_count, 5)

        measured[:] = experiment.start["joints_deg"]
        experiment.last_command = measured.copy()
        experiment.last_command[5] = 0.98
        experiment.joint_step_limit_deg = live.AUTO_STEP_LIMIT_DEG

        def redundant_ik(q, twist, *, locked_joints=None):
            if locked_joints is not None:
                np.testing.assert_array_equal(locked_joints, [False, False, False, False, False, True, False])
                return np.radians([0.5, 0, 0, 0, 0, 0, 0])
            return np.radians([0, 0, 0, 0, 0, 1, 0])

        experiment.model.tcp_twist_to_dq = redundant_ik
        status, command = step(6.0)
        self.assertEqual(status, "")
        self.assertIsNone(experiment.trial.tracking_wait_since)
        self.assertAlmostEqual(command[0], live.AUTO_STEP_LIMIT_DEG)
        self.assertAlmostEqual(command[5], experiment.last_command[5] - live.AUTO_STEP_LIMIT_DEG)
        self.assertLessEqual(np.max(np.abs(command[:7] - measured[:7])), live.SERVO_TRACKING_LIMIT_DEG)

    def test_six_axis_servo_resumes_after_waiting_for_joint_feedback(self) -> None:
        """Fit a six-axis step inside the tracking envelope and resume when the joint catches up."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        tracker = tracker_for_test()
        view = tracker.pose(tracker.goal)
        assert view is not None
        pose = (np.eye(3), np.zeros(3))
        experiment = live.Experiment.__new__(live.Experiment)
        experiment.args = SimpleNamespace(timeout=35.0)
        experiment.trial = SimpleNamespace(
            method="pinnsformer", xyz_only=False, started_at=0.0, tracking_wait_since=None
        )
        experiment.start = {"joints_deg": [0.0] * 7 + [-55.0]}
        experiment.position = experiment.reference = pose[1]
        experiment.result = "Active | pinnsformer"
        experiment.servo_speed_scale = 1.0
        experiment.joint_step_limit_deg = None
        joints = np.array(experiment.start["joints_deg"])
        experiment.last_command = joints.copy()
        experiment.last_command[5] = 0.85
        experiment._send = Mock(side_effect=lambda target, measured: target)
        delta = np.radians([0, 0, 0, 0, 0, 0.4, 0])
        experiment.model = SimpleNamespace(
            tcp_twist_to_dq=lambda q, twist, locked_joints=None: (
                delta if locked_joints is None else delta * ~locked_joints
            ),
            q_to_deg=np.degrees,
            deg_to_q=np.radians,
            clip_deg=lambda target: target,
            fk=lambda q: pose,
        )

        def step(at: float) -> tuple[str, np.ndarray | None]:
            with patch.object(live.time, "perf_counter", return_value=at):
                return experiment._send_servo_step(
                    at, view, joints, np.radians(joints[:7]), pose, np.array([0, 0, 0, 0, 0.01, 0])
                )

        status, command = step(1.0)
        self.assertEqual(status, "")
        self.assertAlmostEqual(command[5], 0.9)
        experiment.last_command = command
        self.assertEqual(step(1.1), ("", None))
        self.assertEqual(experiment.trial.tracking_wait_since, 1.1)
        self.assertEqual(experiment._send.call_count, 1)

        joints[5] = 0.25
        status, command = step(1.2)
        self.assertEqual(status, "")
        self.assertAlmostEqual(command[5], 1.15)
        self.assertIsNone(experiment.trial.tracking_wait_since)
        experiment.last_command = command
        self.assertEqual(step(1.3), ("", None))
        self.assertEqual(step(3.4), ("tracking_stalled", None))
        self.assertEqual(experiment._send.call_count, 2)

    def test_pixel_convergence_requires_five_timely_frames(self) -> None:
        """Finish on five frames below 2 px even while the full pose remains out of tolerance."""
        try:
            from . import live
        except ImportError:
            self.skipTest("The live experiment requires Tkinter.")

        tracker = TagTracker(Board(1, 1, (0,), 0.03, 0), tracker_for_test().k, np.zeros(5), 424, 240)
        rotation = cv2.Rodrigues(np.radians([0.0, 5.0, 0.0]))[0]
        xyz = tracker.object_points @ rotation.T + tracker.goal_translation
        view = tracker.pose(xyz[:, :2] / xyz[:, 2, None])
        assert view is not None
        self.assertLess(tracker.pixel_rmse(view.points, tracker.goal), 2.0)
        self.assertFalse(tracker.converged(view))

        experiment = live.Experiment.__new__(live.Experiment)
        experiment.tracker = tracker
        experiment.pixel_convergence = True
        experiment.args = SimpleNamespace(timeout=35.0)
        joints = np.zeros(8)
        experiment.last_command = joints.copy()
        experiment.reference = np.zeros(3)
        experiment.follower = SimpleNamespace(send_action=Mock(side_effect=lambda action: action))
        experiment.start = {"id": "a", "setup": {}, "joints_deg": joints, "points": view.points}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            output = Path(tmp)
            experiment.trial = Trial(output, "ibvs", experiment.start, {}, 1.0, joints)

            def step(at: float) -> None:
                with patch.object(live.time, "perf_counter", return_value=at):
                    experiment._trial_step(
                        at, view, 1, joints, joints[:7], np.zeros(3), (np.eye(3), np.zeros(3)), False
                    )

            for at in (1.05, 1.11, 1.17, 1.50, 1.56, 1.62, 1.68):
                step(at)
                self.assertIsNotNone(experiment.trial)
            step(1.74)
            summary = read_json(output / "summary.json")
        self.assertEqual(summary["status"], "converged")
        self.assertAlmostEqual(summary["convergence_s"], 0.74)

    def test_settling_and_report(self) -> None:
        """Count only distinct timely frames and preserve failure values in the report."""
        tracker = tracker_for_test()
        settling = Settling()
        for i in range(4):
            self.assertFalse(settling.update(True, i / 15))
        self.assertFalse(settling.update(True, 3 / 15))
        self.assertFalse(settling.update(True, 1))
        for i in range(1, 4):
            self.assertFalse(settling.update(True, 1 + i / 15))
        self.assertTrue(settling.update(True, 1 + 4 / 15))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            view = tracker.pose(tracker.goal)
            for method, status in [("ibvs", "converged"), ("mlp", "lost_target")]:
                path = root / method
                path.mkdir()
                trial = Trial(
                    path,
                    method,
                    {"id": "a", "setup": {}, "joints_deg": [0.0] * 8, "points": tracker.goal.tolist()},
                    {"shared": {"hz": 15}, "checkpoint": None},
                    1,
                    np.zeros(8),
                )
                trial.steps = 130
                trial.log(2, 0, None, tracker, np.zeros(8), None)
                self.assertIsNone(trial.first_view_s)
                trial.log(10, 9, view, tracker, np.zeros(8), None)
                trial.finish(status, 10)
            summary = read_json(root / "ibvs/summary.json")
            self.assertEqual(summary["convergence_steps"], 130)
            self.assertEqual(summary["first_view_s"], 9.0)
            self.assertTrue(summary["matched_start"])
            self.assertIsNone(read_json(root / "mlp/summary.json")["convergence_steps"])
            printed = io.StringIO()
            with redirect_stdout(printed):
                report(root, root / "comparison.csv")
            self.assertIn("mlp: 0/1 converged", printed.getvalue())
            self.assertIn("9,130", (root / "comparison.csv").read_text())


if __name__ == "__main__":
    unittest.main()
