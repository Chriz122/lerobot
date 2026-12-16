"""Check bottle correspondences and recording compatibility without a camera or robot."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np

from openarm_src.grasp.detector import Box

from .bottle import BottleTracker, mask_centroid, reference_image, save_reference
from .geometry import GOAL_Z, View
from .records import RECORDING_VERSION, Trial, validate_setup
from .train import load_data


class BottleFeaturesTest(unittest.TestCase):
    def test_mask_centroid_and_four_rigid_features_survive_translation(self) -> None:
        width, height = 424, 240
        k = np.array([[220., 0., 211.5], [0., 220., 119.5], [0., 0., 1.]])
        distortion = np.zeros(5)
        corners = np.array([[135., 60.], [255., 60.], [255., 180.], [135., 180.]])
        rng = np.random.default_rng(17)
        gray = np.full((height, width), 72, np.uint8)
        gray[61:180, 136:255] = rng.integers(0, 255, size=(119, 119), dtype=np.uint8)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        mask = np.zeros((height, width), bool)
        mask[48:199, 121:284] = True
        shift = np.array([[1., 0., 11.], [0., 1., -7.]])
        moved_image = cv2.warpAffine(rgb, shift, (width, height))
        moved_mask = cv2.warpAffine(mask.astype(np.uint8), shift, (width, height)).astype(bool)
        detector = Mock()
        detector.detect.side_effect = [
            {"wrist": [Box(121, 48, 284, 199, 0.99, mask=mask)]},
            {"wrist": [Box(132, 41, 295, 192, 0.99, mask=moved_mask)]},
        ]
        metadata = {"width": width, "height": height, "k": k.tolist()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bottle.json"
            center = save_reference(
                path, rgb, corners, (60., 60.), detector, "bottle", metadata, k, distortion, None,
            )
            saved = json.loads(path.read_text())
        np.testing.assert_allclose(center, [202., 123.])
        self.assertEqual(saved["mask_centroid_px"], center.tolist())
        np.testing.assert_array_equal(reference_image(saved), rgb)
        tracker = BottleTracker(saved, rgb, detector, k, distortion, width, height)
        try:
            self.assertIsNone(tracker.detect(moved_image)[2])
            self.assertIsNotNone(tracker.pending)
            tracker.pending[0].result(timeout=2)
            detected, _, view = tracker.detect(moved_image)
            self.assertIsNotNone(view)
            np.testing.assert_allclose(detected[0], corners + [11., -7.], atol=0.3)
            np.testing.assert_allclose(view.centroid_px, mask_centroid(moved_mask), atol=0.3)
            np.testing.assert_allclose(view.depth, 0.11, atol=0.002)
            np.testing.assert_allclose(view.translation[:2], (center + [11, -7] - k[:2, 2]) / 2000, atol=0.001)
            self.assertEqual(view.points.shape, (4, 2))
            self.assertEqual(tracker.goal_translation[2], GOAL_Z)
            tracker.confirmed = (tracker.confirmed[0], -1.0)
            self.assertIsNone(tracker.detect(moved_image)[2])
        finally:
            tracker.close()

    def test_bottle_recordings_keep_tag_dimensions_and_separate_checkpoints(self) -> None:
        shared = {"camera": {}, "side": "right", "handeye": {}, "urdf_sha256": "same"}
        bottle = {**shared, "bottle": {"reference_sha256": "mock"}}
        tag = {**shared, "board": {"ids": [0]}, "servo_ids": [0]}
        with self.assertRaisesRegex(ValueError, "bottle reference"):
            validate_setup(tag, bottle)
        with self.assertRaisesRegex(ValueError, "bottle reference"):
            validate_setup(bottle, {**shared, "bottle": {"reference_sha256": "other"}})

        pts = [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]]
        row = SimpleNamespace(s0=pts, z0=[0.12] * 4, tcp_xyz_m=[0, 0, 0],
                              v_cam=[0, 0, 0.01, 0, 0, 0.1], dt_s=0.05, s1=pts, z1=[0.1195] * 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.jsonl"
            path.write_text(
                json.dumps({"version": RECORDING_VERSION, "setup": bottle}) + "\n"
                + json.dumps(vars(row)) + "\n"
            )
            setup, data = load_data([path])
            pixels = np.array(pts)
            pose = View(pixels, np.full(4, 0.12), np.eye(3), np.array([0, 0, 0.12]), 0.0, np.array([201., 123.]))
            tracker = SimpleNamespace(
                goal=pixels, pixel_rmse=lambda a, b: 0.0, errors=lambda view: (0.0, np.zeros(3), np.zeros(3))
            )
            joints = np.zeros(8)
            trial = Trial(Path(tmp), "ibvs", {"setup": bottle, "points": pts, "joints_deg": joints}, {}, 0.0, joints)
            trial.log(0.1, 1, pose, tracker, joints, None)
            trial.file.close()
            with (Path(tmp) / "trace.csv").open() as stream:
                trace = next(csv.DictReader(stream))
            self.assertEqual(trace["mask_centroid_u_px"], "201.0")
            self.assertEqual(trace["mask_centroid_v_px"], "123.0")
        self.assertEqual(setup, bottle)
        self.assertEqual(tuple(data.tensors[0].shape), (1, 4, 2))
        self.assertEqual(tuple(data.tensors[3].shape), (1, 6))
