"""Offline wrist edge extraction and four-cue bottle geometry."""

import numpy as np
import pytest

from .fusion import BottleFusion, FingerView, finger_view

DIRECTION = np.array([1.0, 0.0])
CAMERA = np.array([0.04, 0.0])
VIEW = FingerView(146, 110, 310, 150, 270, 1 / 3)


def _reference() -> BottleFusion:
    fusion = BottleFusion()
    for x in np.linspace(-0.03, 0, 18):
        gap = 0.10 - x
        view = FingerView(146, 110, 310, 170, 250, 0.03 / (gap + 0.03))
        fusion.observe(np.array([x, 0.0]), DIRECTION, gap, 0.03, view, None)
    # A burst at the end of collection must not contaminate the seven-surface predictor.
    for _ in range(5):
        fusion.observe(np.zeros(2), DIRECTION, 0.125, 0.038, None, None)
    return fusion


def test_pad_measurement_requires_two_visible_pads_and_a_matching_mask() -> None:
    """Reject missing pads and fragmented bottle silhouettes."""
    rgb = np.full((240, 424, 3), 170, np.uint8)
    mask = np.zeros((240, 424), bool)
    mask[:, 145:281] = True
    rgb[110:, :148] = 20
    rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    args = (rotation, 215.0, 215.0, 210.0, 120.0)
    assert finger_view(rgb, mask, *args) is None
    rgb[110:, 319:] = 20
    view = finger_view(rgb, mask, *args)
    assert view and view.margins == (-2.0, 39.0)
    assert finger_view(None, mask, *args) is None
    assert finger_view(rgb, None, *args) is None
    mask[:, 175:250] = False
    assert finger_view(rgb, mask, *args) is None


def test_stable_width_and_world_reference_survive_persistent_depth_jump() -> None:
    """Compensate camera motion without learning a persistent depth spike."""
    fusion = _reference()
    for x in np.linspace(0.040, 0.048, 25):
        camera = np.array([x, 0.0])
        gap = 0.1 - x
        estimate = fusion.estimate(camera, DIRECTION, gap + 0.022, None)
        assert estimate and estimate.rejected and not estimate.visual
        assert estimate.gap == pytest.approx(gap)
        assert estimate.radius == pytest.approx(0.03)
        fusion.observe(camera, DIRECTION, gap + 0.022, 0.041, None, estimate)
    np.testing.assert_allclose(fusion.center, [0.13, 0.0])


def test_visual_range_blends_and_overlap_requires_lateral_correction() -> None:
    """Blend consistent angular size and correct a one-sided pad overlap."""
    fusion = _reference()
    measurement = FingerView(146, 152, 310, 150, 270, 0.03 / 0.094)
    estimate = fusion.estimate(CAMERA, DIRECTION, 0.06, measurement)
    assert estimate and estimate.visual and estimate.blocked
    assert estimate.lateral_m < 0
    assert estimate.gap == pytest.approx(0.062)
    aligned = fusion.estimate(CAMERA, DIRECTION, 0.06, VIEW)
    assert aligned and not aligned.blocked and aligned.lateral_m == 0
    assert aligned.gap == pytest.approx(0.06)
    occluded = fusion.estimate(CAMERA, DIRECTION, 0.06, None)
    assert occluded and not occluded.visual and occluded.lateral_m is None
    assert occluded.gap == pytest.approx(0.06)


def test_unstable_world_samples_do_not_become_a_reference() -> None:
    """Keep using live measurements if the bottle was moving during acquisition."""
    fusion = BottleFusion()
    for x in np.linspace(-0.12, 0, 25):
        fusion.observe(np.array([x, 0.0]), DIRECTION, 0.1, 0.03, VIEW, None)
    assert fusion.estimate(CAMERA, DIRECTION, 0.06, VIEW) is None
    assert fusion.center is None


def test_tcp_range_limit_does_not_increase_a_nearer_estimate() -> None:
    fusion = _reference()
    assert fusion.estimate(CAMERA, DIRECTION, .060, None, align_early=True)
    fusion.surfaces.clear()
    fusion.surfaces.extend([CAMERA + DIRECTION * .048] * 7)
    estimate = fusion.estimate(CAMERA, DIRECTION, .048, None, align_early=True)
    assert not estimate.range_limited and estimate.gap == pytest.approx(.054)
