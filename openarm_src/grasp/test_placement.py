"""Offline RGB-D, motor feedback and contact tests. No hardware."""

import os
import time
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from openarm_src.grasp.detector import Box, Detection
from openarm_src.grasp.ego_calibration import EgoCalibration, TrayRegistration
from openarm_src.grasp.ego_tip import RightTip, left_tip
from openarm_src.grasp.ibvs_assist import IbvsAssistStrategy
from openarm_src.grasp.kinematics import ArmModel
from openarm_src.grasp.pinn import Stable13
from openarm_src.grasp.placement import Contact, ContactGrip, GripHold, Placement, Tray, motor_load
from openarm_src.grasp.servo import Intrinsics


def scene() -> tuple[np.ndarray, np.ndarray, Tray]:
    """Generate an oblique view with known plane depth."""
    rgb = np.full((480, 640, 3), 240, np.uint8)
    corners = np.array([[166, 297], [358, 297], [360, 431], [120, 431]])
    cv2.fillConvexPoly(rgb, corners, (110, 65, 42))
    intr = Intrinsics(400, 400, 320, 240)
    depth = np.tile(0.52 / (0.7 + 0.714 * (np.arange(480) - 240) / 400)[:, None], (1, 640))
    tray = Tray.locate(rgb, depth, intr)
    assert tray is not None
    return rgb, depth, tray


def test_targets_and_visibility() -> None:
    """Check side assignment and reject missing surface measurements."""
    rgb, depth, tray = scene()
    assert tray.visible(rgb, depth)
    assert not tray.visible(rgb, np.zeros_like(depth))
    assert Tray.locate(rgb, np.zeros_like(depth), tray.intr) is None
    assert tray.project(tray.targets["left"])[0] < 240 < tray.project(tray.targets["right"])[0]
    for side in ("left", "right"):
        assert tray.body_error(side, rgb, depth, 0.03, 0.06) is None


def test_003804_background_search_retries_and_counts_distinct_frames() -> None:
    rgb, depth, tray = scene()
    strategy = IbvsAssistStrategy.__new__(IbvsAssistStrategy)
    strategy._ego_intr = tray.intr
    strategy._tray = None
    strategy._start_tray_search()
    try:
        def process(frame: np.ndarray, z: np.ndarray) -> None:
            stamp = time.perf_counter()
            strategy._search_tray(frame, z, stamp, "")
            strategy._tray_job.result(timeout=2)
            strategy._search_tray(frame, z, stamp, "")
            assert strategy._tray_job is None

        process(rgb, depth)
        assert strategy._tray_hits == 1
        process(rgb, np.zeros_like(depth))
        assert strategy._tray_hits == 0 and strategy._tray_info["tray_status"] == "depth_coverage"
        process(np.zeros_like(rgb), depth)
        assert strategy._tray_info["tray_status"] == "no_corners"
        # Partial occlusion must not skew the plane of the remaining tray.
        contaminated = depth.copy()
        contaminated[326:368, 210:258] -= .085
        for count in range(1, 6):
            process(rgb, contaminated)
            assert strategy._tray_hits == count
            assert (strategy._tray is not None) == (count == 5)
        np.testing.assert_allclose(strategy._tray.targets["right"], tray.targets["right"], atol=.001)
    finally:
        strategy._tray_worker.shutdown()


def body_scene(
    rgb: np.ndarray, depth: np.ndarray, tray: Tray, side: str, gap: float, error: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Render only two separated bands of a cylinder, with no base visible."""
    image, zmap = rgb.copy(), depth.copy()
    target = tray.targets[side] - tray.basis.T @ error
    angles = np.linspace(0, 2 * np.pi, 280)
    points = target + 0.03 * np.stack((np.cos(angles), np.sin(angles)), axis=1) @ tray.basis
    points = points[((points - target) @ target) < -(0.03**2)]
    heights = np.r_[0.035:0.075:0.001, 0.11:0.16:0.001]
    cloud = (points[:, None] + (gap + heights[:, None]) * tray.up).reshape(-1, 3)
    u, v = np.rint(cloud[:, :2] / cloud[:, 2:] * 400 + [320, 240]).astype(int).T
    image[v, u] = (10, 100, 180)
    np.minimum.at(zmap, (v, u), cloud[:, 2])
    return image, zmap


def test_body_fit_can_use_pinn_depth_and_reject_depth_dropout() -> None:
    rgb, depth, tray = scene()
    # Scale the scene distance, not the known bottle radius, to exercise the
    # depth network within its validated input interval.
    tray = replace(tray, distance=tray.distance * .64,
                   targets={side: point * .64 for side, point in tray.targets.items()})
    error = np.array([.012, -.014])
    image, zmap = body_scene(rgb, depth, tray, "right", .04, error)
    diagnostics = {}
    fitted = tray.body_error("right", image, zmap, .03, .04,
                             pinn=Stable13(124), diagnostics=diagnostics)
    assert diagnostics["body_depth_mode"] == "pinn"
    np.testing.assert_allclose(fitted, error, atol=.005)
    assert tray.body_error("right", image, np.zeros_like(zmap), .03, .04) is None


@pytest.mark.parametrize("case", ["contact", "torque_only", "stall_only", "stale", "short"])
def test_release_requires_stall_and_unloading_near_tray(case: str) -> None:
    """Reject partial and outdated contact cues."""
    contact = Contact()
    confirmed = False
    for i in range(60):
        z = (30 - i) * 0.008 / 30
        if case != "torque_only":
            z = max(z, 0)
        load = 4.0 if i < 30 or case == "stall_only" or (case == "short" and i > 35) else 1.0
        confirmed |= contact.update(
            i / 30 if case != "stale" else 1.0, z, load, 0.002, tray=True
        )
    assert confirmed == (case == "contact")


@pytest.mark.parametrize("distance,interrupted,accepted", [
    (.003, False, True), (.002, False, False), (.003, True, False),
])
def test_183458_remembers_travel_but_requires_fresh_continuous_support(
    distance: float, interrupted: bool, accepted: bool,
) -> None:
    contact = Contact()
    for i in range(65):
        now = i/30 + (.25 if interrupted and i >= 31 else 0.)
        z = .400 - min(i/20, 1.) * distance
        # Descent has aged out of the history before the first unloading.
        # A brief recovery of load must restart the 150 ms timer.
        load = 1. if i >= 55 and i != 58 else 4.
        confirmed = contact.update(now, z, load, .002, tray=True)
        assert confirmed == (accepted and i == 64)


@pytest.mark.parametrize("initial_drop,dip,confirmed", [
    (.8, .775, True), (.8, .77, True), (.775, .775, False), (.8, .769, False),
])
def test_152530_tray_unloading_hysteresis(initial_drop: float, dip: float, confirmed: bool) -> None:
    contact = Contact()
    for i in range(30):
        contact.update(i/30, .4 - min(i, 10)*.0003, 4., .003, tray=True)
    for i in range(6):
        drop = initial_drop if i < 5 else dip
        released = contact.update(1. + i/30, .397, 4. - drop, .003, tray=True)
        assert released == (i == 5 and confirmed)
    if not confirmed:
        assert contact.since is None


@pytest.mark.parametrize("offset,stalled,unloaded,confirmed", [
    (.032, True, True, True), (.0175, True, True, True),
    (.032, False, True, False), (.032, True, False, False), (.075, True, True, True),
])
def test_tray_support_requires_motor_evidence_at_any_height(
    offset: float, stalled: bool, unloaded: bool, confirmed: bool,
) -> None:
    contact = Contact()
    result = False
    for i in range(60):
        gap = offset + .0004 * (30-i)
        if stalled:
            gap = max(offset, gap)
        load = 16.35 if unloaded and i >= 30 else 18.4
        result |= contact.update(i/30, .354+gap, load, .00075, tray=True)
    assert result == confirmed


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
@pytest.mark.parametrize("side,use_pinn,loaded,registered", [
    ("left", False, False, False), ("right", False, False, False), ("right", True, False, False),
    ("right", True, True, False), ("right", True, True, True), ("right", True, True, "biased"),
    ("right", True, True, "occluded"),
    ("right", True, True, "tip_only"), ("right", True, True, "tip_bias"),
])
def test_place_with_urdf_and_simulated_contact(
    side: str, use_pinn: bool, loaded: bool, registered: bool | str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate the measured TCP stopping on a surface with motor unloading."""
    pytest.importorskip("pinocchio")
    rgb, depth, tray = scene()
    if use_pinn:
        depth *= .72
        tray = Tray.locate(rgb, depth, tray.intr)
        assert tray is not None
    model = ArmModel(side)
    sign = 1 if side == "right" else -1
    q = model.deg_to_q(np.array([-35 * sign, 0.0, 0.0, 100.0, 0.0, 0.0, 25 * sign]))
    r, start = model.fk(q)
    assert r[2, 0] > 0.99
    floor = start[2] - 0.06
    bias = np.zeros(7)
    if loaded:
        bias = model.deg_to_q(np.array([.915, .509, .522, 2.065, .634, .268, 4.67]))
        grip, effort = -36.88, 1.5
        hold = ContactGrip(25.)
        for _ in range(4):
            hold.close(-38.5, -40.03, .603, 1/30)
        hold.request = -33.38
        hold.begin_lift(grip)
    else:
        grip, effort = -40., 3.
        hold = GripHold()
        for _ in range(7):
            hold.sample(grip, effort)
        hold.latch(0.0)
    place = Placement(side, model, floor - tray.surface_offset, 0.03, 0.0, hold=hold,
                      pinn=Stable13(124) if use_pinn else None, pinn_shadow=False,
                      grasp_offset_tcp=r.T @ [.002, -.001, 0.] if loaded else None)
    if loaded:
        tray.plan_slots(1)
    tip_only = registered in ("tip_only", "tip_bias")
    if registered and registered != "tip_only":
        rotation = np.vstack((tray.basis, tray.up))
        target = start + np.array([.012, .008, -.06])
        place.calibration = EgoCalibration(rotation, target - rotation @ tray.targets[side], .002)
        if registered in ("tip_bias", "occluded"):
            target = start + np.array([.012, .068, -.06])
            place.calibration = EgoCalibration(rotation, target - rotation @ tray.targets[side], .002)
        elif registered == "biased":
            place.calibration = EgoCalibration(rotation, target + [.035, 0., 0.] - rotation @ tray.targets[side], .002)
        else:
            monkeypatch.setattr(Tray, "_fit_body", staticmethod(lambda *args: []))
    phases = set()
    if use_pinn:
        # ACT can move in XY while the tray worker is still searching.
        cmd = place.update(0., 1 / 30, q, grip, 4., None, None, None, -1., q + bias, grip_torque=effort)
        target = q + model.tcp_translation_to_dq(q, r.T @ [.004, 0., -.01])
        cmd.update({f"{side}_joint_{j}.pos": v for j, v in enumerate(model.q_to_deg(target), 1)})
        place.check_transport(cmd)
        assert not place.carry_blocked and place.phase == "carry"
        q = place.q_cmd - bias
        assert abs(model.fk(q)[1][2] - start[2]) < .0002
    for i in range(500):
        r, pos = model.fk(q)
        gap = pos[2] - floor
        offset = [.010, .009] if use_pinn else [.012, -.018 * sign]
        if registered == "occluded" or tip_only:
            offset = [.010, .069]
        error = np.array(offset) - (pos - start)[:2]
        image, zmap = (
            (rgb, depth) if place.phase == "lower" else body_scene(rgb, depth, tray, side, gap, error)
        )
        supported = gap <= 0.0004
        tau = model.pin.computeGeneralizedGravity(model.model, model.data, model._full_q(q))[
            model.v_idx
        ].copy()
        tau += (r @ model.jacobian_local(q)[:3])[2] * (1.0 if supported else 4.0)
        load = motor_load(model, q, tau)
        now = i / 30.0
        detection = masked_frame(image, zmap, now) if loaded else None
        if registered == "biased" and i == 6:
            detection.depth_m = np.zeros_like(zmap)
        if tip_only or (registered == "occluded" and place.phase == "align"):
            detection = None
            image, zmap = rgb.copy(), depth.copy()
            if i >= 115 and not tip_only:
                # Only a cap and a sliver of blue shoulder remain visible.
                cap = tray.slots[0] - tray.basis.T @ error + (.215+gap)*tray.up
                u, v = tray.project(cap)
                image[v-10:v+45, u-26:u+26] = 30
                image[v-4:v+12, u-12:u+12] = 240
                image[v+12:v+30, u-16:u+16] = [10, 100, 180]
                zmap[v-4:v+12, u-12:u+12] = cap[2]
        if tip_only and i != 3:
            displacement = [.046, -.053] if registered == "tip_bias" else [.058, -.060]
            tip = tray.slots[0] - tray.basis.T @ (error + displacement) + (.120+gap)*tray.up
            u, v = tray.project(tip)
            image[v-2:v+6, u-2:u+8] = 80
            zmap[v-2:v+6, u-2:u+8] = tip[2]
            monkeypatch.setattr("openarm_src.grasp.ego_tip.left_tip", lambda *args, pixel=(u, v): np.array(pixel))
        cmd = place.update(now, 1 / 30, q, grip, load, tray, image, zmap, now, q + bias,
                           grip_torque=effort, use_masks=loaded and not tip_only, use_tip=tip_only, detection=detection)
        phases.add(place.phase)
        if place.phase == "carry":
            if tip_only:
                act = q + model.tcp_translation_to_dq(q, r.T @ [0., .005, 0.])
                cmd.update({f"{side}_joint_{j}.pos": v for j, v in enumerate(model.q_to_deg(act), 1)})
            place.check_transport(cmd)
        handoff_frame = 7 if registered == "biased" else (4 if loaded and not registered else 2)
        if not tip_only and i <= handoff_frame:
            assert place.phase == ("align" if i == handoff_frame else "carry"), (place.reason, place.trace[-1])
        if not supported:
            if loaded:
                assert cmd[f"{side}_gripper.pos"] == -33.38
            else:
                assert -2 <= cmd[f"{side}_gripper.pos"] <= 0.0
            q = place.q_cmd - bias
        else:
            assert np.linalg.norm(error) < (.052 if loaded else .012)
            grip = min(grip, cmd[f"{side}_gripper.pos"])
        if place.phase == "placed":
            break
    assert phases == {"carry", "align", "lower", "release", "placed"}, (place.reason, place.trace[-1])
    align_rows = [row for row in place.trace if row["phase"] == "align"]
    assert align_rows[-1]["aligned_samples"] == (3 if len(tray.slots) == 1 else 5)
    if use_pinn:
        assert any(row.get("body_depth_mode") == "pinn" and row["phase"] == "align" for row in place.trace)
    if tip_only:
        handoff = next(row for row in place.trace if row.get("handoff"))
        assert handoff["xy_source"] == "tip+tcp" and handoff["above_samples"] == 3
        assert handoff["tip_source"] == ("estimated" if registered == "tip_only" else "registered")
        assert all("mask_frame" not in row and "cap_candidates" not in row for row in place.trace)
        if registered == "tip_bias":
            np.testing.assert_allclose([handoff["tip_dx_mm"], handoff["tip_dy_mm"]], [46., -53.], atol=4)
    if registered == "occluded":
        rows = [row for row in place.trace if row["phase"] == "align"]
        assert sum(row.get("xy_source") == "locked_tcp" for row in rows) >= 100
        assert any(row.get("aligned_samples") == 0 and row.get("slot_distance_mm", 100) <= 50
                   and row.get("encoder_only") for row in rows)
        assert all(row["xy_source"] == "white_cap+tcp" for row in rows[-3:])
        assert len({(row["slot_world_x_mm"], row["slot_world_y_mm"]) for row in rows}) == 1
    contact = next(i for i, row in enumerate(place.trace) if row.get("contact"))
    assert place.trace[contact]["phase"] == "lower"
    assert place.trace[contact + 1]["phase"] == "release"
    assert np.linalg.norm(pos[:2] - place.anchor[:2]) < .001


@pytest.mark.parametrize("tilt,accepted", [(5.1, True), (10., True), (10.01, False)])
def test_182429_six_axis_predicted_tilt(tilt: float, accepted: bool) -> None:
    # Isolate the candidate FK from the measured attitude at the start of the step.
    def fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        angle = np.deg2rad(90. - (tilt if q[0] else 4.93))
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]]), np.array([0., 0., -q[0]])

    dq = np.array([.00044, 0., 0., 0., 0., 0., 0.])
    model = SimpleNamespace(fk=fk, tcp_translation_to_dq=lambda *args: dq.copy(),
                            tcp_twist_to_dq=lambda *args, **kw: dq.copy(), q_to_deg=np.degrees,
                            clip_deg=lambda deg: deg)
    place = Placement("right", model, .35, .03, 0.)
    place.phase = "lower"
    place.measured_q = np.zeros(7)
    place.q_cmd = np.zeros(7)
    place.q_cmd[6] = np.deg2rad(4.9)
    place.trace.append({"phase": "lower"})
    place._move(np.array([0., 0., -.00044]), 1/30)
    assert place.trace[-1]["predicted_tilt_deg"] == tilt
    assert f"TCP 預測傾角 {tilt:.3f}°" in place.status()
    assert place.q_cmd[0] == (dq[0] if accepted else 0.)
    assert (place.reason == "J7 PATH") == (not accepted)


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
@pytest.mark.parametrize("encoder_recovers,delayed", [(True, False), (False, False), (True, True)])
def test_six_axis_lower_and_contact_release(encoder_recovers: bool, delayed: bool) -> None:
    pytest.importorskip("pinocchio")
    rgb, depth, tray = scene()
    model = ArmModel("right")
    # Representative pose near the recorded TCP (226, -70, 394 mm).
    q = model.deg_to_q(np.array([10.84, -3.85, -20.14, 54.34, -5.32, 13.63, 30. if delayed else 21.58]))
    _, start = model.fk(q)
    floor = start[2] - .040
    hold = ContactGrip(25.)
    for _ in range(4):
        hold.close(-38.5, -40.03, .603, 1/30)
    hold.request = -33.38
    grip = -36.88
    hold.begin_lift(grip)
    place = Placement("right", model, floor - tray.surface_offset, .03, 0., hold=hold)
    bias = model.deg_to_q(np.array([2.37, -.85, .01, 1.39, .14, -1.17, 5.02]))
    place.q_cmd = q + bias
    held_j7 = place.q_cmd[6]
    place.lift_bias = bias.copy()
    place.phase = "lower"
    place.anchor = start.copy()
    place.command_z = start[2]
    if delayed:
        tilted = q.copy()
        tilted[6] += np.deg2rad(6.)
        place.update(0., 1/30, tilted, grip, 4., tray, rgb, depth, 0., tilted + bias, grip_torque=1.5)
        assert place.trace[-1]["tcp_tilt_deg"] > 10.
        assert place.phase == "lower" and place.reason == "POSE TILT"
        np.testing.assert_array_equal(place.q_cmd, q + bias)
    for i in range(450):
        supported = model.fk(q)[1][2] <= floor + .0004
        now = (21. if delayed else 0.) + i / 30
        cmd = place.update(now, 1/30, q, grip, 1. if supported else 4., tray,
                           rgb, depth, now, place.q_cmd.copy(), grip_torque=1.5)
        if delayed and i == 0:
            assert 5.29 < place.trace[-1]["tcp_tilt_deg"] < 5.31
        if i < 8:
            assert place.q_cmd[6] == held_j7
            assert place.trace[-1].get("j7_redistributed")
            assert place.trace[-1]["six_axis_dz_mm"] < 0.
        elif i == 8 and encoder_recovers:
            # Encoder catches up after six-axis progress in the loaded pose.
            bias[6] = np.deg2rad(4.5)
        if place.trace[-1]["phase"] == "lower":
            assert cmd["right_gripper.pos"] == pytest.approx(-33.38)
        if not supported:
            assert place.phase == "lower"
            q = place.q_cmd - bias
        else:
            grip = min(grip, cmd["right_gripper.pos"])
        if not encoder_recovers and place.reason in ("J7 PATH", "DRIFT"):
            assert place.q_cmd[6] == held_j7
            assert place.phase == "lower" and not any(row.get("contact") for row in place.trace)
            return
        if place.phase == "placed":
            break
    assert encoder_recovers and place.phase == "placed", (place.reason, place.trace[-1])
    assert any(row.get("j7_redistributed") for row in place.trace)
    contact = next(i for i, row in enumerate(place.trace) if row.get("contact"))
    assert place.trace[contact+1]["phase"] == "release"
    assert np.linalg.norm(model.fk(q)[1][:2] - start[:2]) < .002


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
@pytest.mark.parametrize("initial_j7_lag", [4.493, 4.9])
@pytest.mark.parametrize("side", ["right", "left"])
def test_153016_lower_reallocates_at_commanded_j2_limit(initial_j7_lag: float, side: str) -> None:
    pytest.importorskip("pinocchio")
    rgb, depth, tray = scene()
    model = ArmModel(side)
    mirror = np.ones(7) if side == "right" else np.array([-1, -1, -1, 1, -1, -1, -1])
    # First rejected target in 153016, with J2 held at its valid command boundary.
    command = model.deg_to_q(mirror * np.array([14.7451, -8., -16.5662, 49.9297, -2.2053, -6.0423, 26.3258]))
    bias = model.deg_to_q(mirror * np.array([2.295, -.796, -.109, 1.103, -.021, -1.44, initial_j7_lag]))
    q = command - bias
    _, start = model.fk(q)
    floor = start[2] - .02671
    grip = -36.49
    hold = ContactGrip(25.)
    for _ in range(4):
        hold.close(-38.5, -40.03, .603, 1/30)
    hold.request = -32.75
    hold.begin_lift(grip)
    place = Placement(side, model, floor - tray.surface_offset, .03, 0., hold=hold)
    place.q_cmd = command.copy()
    place.lift_bias = bias.copy()
    place.phase = "lower"
    place.anchor = start.copy()
    place.command_z = start[2]
    for i in range(350):
        supported = model.fk(q)[1][2] <= floor + .0004
        cmd = place.update(i/30, 1/30, q, grip, 1. if supported else 4., tray, rgb, depth,
                           i/30, place.q_cmd.copy(), grip_torque=1.5)
        assert cmd[f"{side}_joint_2.pos"] * mirror[1] >= -8.
        if i == 0:
            row = place.trace[-1]
            assert row["lower_locked_axes"] == ("J2,J7" if initial_j7_lag >= 4.8 else "J2")
            assert row["lower_step_z_mm"] < 0. and place.q_cmd[1] == command[1]
            if initial_j7_lag >= 4.8:
                assert place.q_cmd[6] == command[6]
        if i == 7:
            bias[6] = np.deg2rad(4.493 * mirror[6])
        if not supported:
            assert place.phase == "lower" and cmd[f"{side}_gripper.pos"] == pytest.approx(-32.75)
            q = place.q_cmd - bias
        else:
            grip = min(grip, cmd[f"{side}_gripper.pos"])
        if place.phase == "placed":
            break
    assert place.phase == "placed" and grip < -53.
    confirmed = next(i for i, row in enumerate(place.trace) if row.get("contact"))
    assert place.trace[confirmed+1]["phase"] == "release"


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_003804_unlocked_tray_allows_only_horizontal_transport() -> None:
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    q = model.deg_to_q(np.array([-35.0, 0.0, 0.0, 100.0, 0.0, 0.0, 25.0]))
    r, pos = model.fk(q)
    place = Placement("right", model, pos[2] - 0.10, 0.03, 0.0)
    place.q_cmd = q.copy()
    cmd = {"right_joint_7.pos": 5.0, "right_gripper.pos": 0.0}
    place.check_transport(cmd)
    assert place.phase == "carry" and cmd["right_joint_7.pos"] == pytest.approx(25.0)
    for i in range(20):
        cmd = place.update(.2 + i/30, 1/30, q, -40., 3., None, None, None, -1., q)
        assert place.phase == "carry" and not place.carry_blocked
        target = q + model.tcp_translation_to_dq(q, r.T @ [0., .008, -.01])
        cmd.update({f"right_joint_{j}.pos": v for j, v in enumerate(model.q_to_deg(target), 1)})
        cmd["right_gripper.pos"] = -60.
        place.check_transport(cmd)
        assert place.reason == "TRAY SEARCH" and cmd["right_gripper.pos"] == 0.
        q = place.q_cmd.copy()
        assert abs(model.fk(q)[1][2] - pos[2]) < .0002
    assert model.fk(q)[1][1] > pos[1] + .004
    place.phase = "align"
    place.update(1., 1/30, q, -40., 3., None, None, None, -1., q)
    assert place.reason == "TRAY UNLOCKED" and place.carry_blocked


def test_tilt_recovery_lifts_vertically_before_leveling_near_tray() -> None:
    class Model:
        def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            c, s = np.cos(q[0]), np.sin(q[0])
            rotation = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
            return rotation, np.array([0., 0., q[1]])

        def q_to_deg(self, q: np.ndarray) -> np.ndarray:
            return np.degrees(q)

        def clip_deg(self, degrees: np.ndarray) -> np.ndarray:
            return degrees

        def tcp_translation_to_dq(self, q: np.ndarray, delta: np.ndarray) -> np.ndarray:
            dq = np.zeros_like(q)
            dq[1] = (self.fk(q)[0] @ delta)[2]
            return dq

    model = Model()
    tilt = np.deg2rad(7.41)
    q = np.zeros(7)
    q[0] = -np.pi / 2 - tilt
    q[1] = 0.225
    tray = SimpleNamespace(
        surface_offset=0.,
        visible=lambda rgb, depth, diagnostics: True,
        body_error=lambda *args, **kwargs: None,
    )
    place = Placement("right", model, 0.2, 0.03, 0.)
    dt = 1 / 30

    command = place.update(
        1., dt, q, -40., 3., tray, np.zeros((1, 1, 3)), np.ones((1, 1)), 1., q
    )

    assert place.reason == "POSE LEVEL"
    assert model.fk(place.q_cmd)[1][2] == pytest.approx(0.225 + 0.010 * dt)
    assert model.fk(place.q_cmd)[0][2, 0] == pytest.approx(np.cos(tilt))
    assert command["right_joint_1.pos"] == pytest.approx(np.degrees(q[0]))


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_act_transport_hands_off_above_tray_without_descent_command() -> None:
    """The tray footprint, rather than the ACT descent command, triggers the handoff."""
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    q = model.deg_to_q(np.array([-35.0, 0.0, 0.0, 100.0, 0.0, 0.0, 25.0]))
    r, pos = model.fk(q)
    place = Placement("right", model, pos[2] - 0.10, 0.03, 0.0)
    rgb, depth, tray = scene()
    for i in range(110):
        error = np.array([0.027, 0.121]) - (model.fk(q)[1] - pos)[:2]
        image, zmap = body_scene(rgb, depth, tray, "right", 0.1, error)
        if i == 4:
            image, zmap = rgb, depth
        now = 5.0 + i / 30
        cmd = place.update(now, 1 / 30, q, -40.0, 5.0, tray, image, zmap, now, q)
        if place.phase == "align":
            assert i > 5
            assert place.trace[-1]["handoff"] == "above_tray"
            assert "act_dz_mm" not in place.trace[-1]
            break
        assert place.phase == "carry"
        dz = -0.01 if i < 5 else 0.
        target_q = q + model.tcp_translation_to_dq(q, r.T @ [0.0, 0.005, dz])
        cmd.update({f"right_joint_{j}.pos": v for j, v in enumerate(model.q_to_deg(target_q), 1)})
        place.check_transport(cmd)
        assert not place.carry_blocked, place.reason
        q = place.q_cmd.copy()
        assert cmd["right_gripper.pos"] == 0.0
        assert abs(model.fk(q)[1][2] - pos[2]) < 0.0002
    else:
        pytest.fail(f"No tray handoff: {place.trace[-1]}")
    assert model.fk(q)[1][1] > pos[1] + 0.004


def test_lift_torque_reference_is_fixed_and_trim_is_bounded() -> None:
    hold = GripHold()
    for torque in [9.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]:
        hold.sample(-24.32, torque)
    hold.latch(0.0)
    assert hold.reference_nm == 3.0
    assert hold.command(-24.32, 3.0, 1 / 30) == 0.0
    for _ in range(60):
        target = hold.command(-24.32, 4.0, 1 / 30)
        assert -2.0 <= target <= 0.0
    assert target == -2.0
    assert hold.command(-24.32, 2.0, 1 / 30) == 0.0
    assert hold.command(-24.32, np.nan, 1 / 30) == 0.0
    assert hold.reference_nm == 3.0


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_210814_widening_stops_transport_and_preserves_grip_until_release() -> None:
    pytest.importorskip("pinocchio")
    hold = GripHold()
    for _ in range(7):
        hold.sample(-24.316, 3.0)
    hold.latch(0.0)
    model = ArmModel("right")
    q = model.deg_to_q(np.array([-35.0, 0.0, 0.0, 100.0, 0.0, 0.0, 25.0]))
    place = Placement("right", model, 0.35, 0.03, 0.0, hold=hold)
    cmd = place.update(1.0, 1 / 30, q, -40.38, 5.7, None, None, None, 1.0, q, grip_torque=0.0)
    assert place.reason == "GRIP SLIP" and place.trace[-1]["grip_slip"] == 1
    cmd.update({"right_joint_7.pos": 8.0, "right_gripper.pos": -60.0})
    place.check_transport(cmd)
    assert cmd["right_joint_7.pos"] == pytest.approx(25.0)
    assert cmd["right_gripper.pos"] == 0.0
    place.phase = "release"
    cmd = place.update(2.0, 1 / 30, q, -40.38, 5.7, None, None, None, 2.0, q, grip_torque=0.0)
    assert cmd["right_gripper.pos"] == pytest.approx(-40 / 30)


def test_212727_lift_torque_is_relaxed_and_opening_restores_grip() -> None:
    hold = GripHold()
    for _ in range(7):
        hold.sample(-24.08, 7.74)
    hold.latch(0.0)
    for _ in range(18):
        cmd = hold.command(-24.08, 7.74, 1 / 30)
    assert -2 < cmd < 0
    assert hold.command(-24.08, 7.1, 1 / 30) == cmd
    assert hold.command(-25.2, 7.74, 1 / 30) == 0.0
    assert not hold.slipping


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_torque_loss_cannot_confirm_contact() -> None:
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    q = model.deg_to_q(np.array([-35.0, 0.0, 0.0, 100.0, 0.0, 0.0, 25.0]))
    hold = GripHold()
    for _ in range(7):
        hold.sample(-24.0, 7.74)
    hold.latch(0.0)
    place = Placement("right", model, 0.35, 0.03, 0.0, hold=hold)
    place.q_cmd = q.copy()
    place.phase = "lower"
    place.contact.since = 0.0
    cmd = place.update(1.0, 1 / 30, q, -24.0, 0.0, None, None, None, 1.0, q, grip_torque=1.09)
    assert place.reason == "GRIP TORQUE" and place.phase == "lower"
    assert place.contact.since is None and cmd["right_gripper.pos"] == 0.0


def test_contact_cap_never_rebases_or_closes_on_lost_feedback() -> None:
    hold = ContactGrip(25.0)
    cmd = -36.75
    for _ in range(4):
        cmd = hold.close(cmd, -38.33, 0.662, 1 / 30)
    assert not hold.ready and hold.contact_nm == 0.662
    assert hold.reference_nm == 1.5 and hold.limit_nm == 1.875
    assert hold.reason == "GRIP RAMP"
    for _ in range(50):
        cmd = hold.command(-38.33, 0.662, 1 / 30)
    assert cmd == pytest.approx(-38.33 + np.degrees(1.875 / 25.0))
    assert not hold.ready
    assert hold.command(-38.33, 1.5, 1 / 30) == cmd and hold.ready
    assert hold.command(-38.33, 1.875, 1 / 30) == cmd and hold.ready
    assert hold.command(-38.33, 1.88, 1 / 30) < cmd
    assert hold.reason == "GRIP HIGH" and not hold.ready
    before = hold.request
    assert hold.command(np.nan, np.nan, 1 / 30) == before
    assert hold.command(-41.0, 0.01, 1 / 30) <= before
    assert hold.slipping and hold.limit_nm == 1.875


def test_empty_grip_does_not_lift_or_drive_to_zero() -> None:
    hold = ContactGrip(25.0)
    cmd = -55.0
    for _ in range(200):
        cmd = hold.close(cmd, cmd, 0.02, 1 / 30)
        assert not hold.ready
    assert cmd == -8.0 and hold.reason == "NO CONTACT"


def test_221412_grip_ramp_stops_at_compression_limit() -> None:
    hold = ContactGrip(25.)
    cmd = -37.8
    for _ in range(4):
        cmd = hold.close(cmd, -39.026, .523, 1 / 30)
    for _ in range(180):
        cmd = hold.command(-34.026, 1.11, 1 / 30)
    assert cmd == pytest.approx(hold.target_deg)
    assert not hold.ready and hold.reason == "GRIP TRAVEL"
    assert hold.command(-41.1, .15, 1 / 30) <= cmd
    assert hold.slipping


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_225902_pose_recovers_before_tray_handoff() -> None:
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    rgb, depth, tray = scene()
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 25.]))
    _, pos = model.fk(q)
    place = Placement("right", model, pos[2] - .06 - tray.surface_offset, .03, 0.)
    last = q.copy()
    last[0] += np.deg2rad(6.)
    image, zmap = body_scene(rgb, depth, tray, "right", .06, np.zeros(2))
    place.update(0., 1/30, q, -36., 4., tray, image, zmap, 0., last)
    assert place.reason == "POSE FOLLOW" and place.trace[-1]["pose_follow_trim"] == 1
    assert abs(place.trace[-1]["joint1_lag_deg"]) == 6.
    assert "TCP 傾角" in place.status() and all(f"J{i}=" in place.status() for i in range(1, 8))
    np.testing.assert_allclose(place.q_cmd[1:], last[1:])
    assert np.degrees(last[0] - place.q_cmd[0]) == pytest.approx(.2)
    for i in range(1, 4):
        place.update(i/30, 1/30, q, -36., 4., tray, image, zmap, i/30, q)
    assert place.phase == "align"


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_225902_tilt_corrected_without_act_transport() -> None:
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    rgb, depth, tray = scene()
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 33.]))
    _, pos = model.fk(q)
    place = Placement("right", model, pos[2] - .06 - tray.surface_offset, .03, 0.)
    for i in range(50):
        place.update(i/30, 1/30, q, -36., 4., tray, rgb, depth, i/30, q)
        if i == 0:
            assert place.reason == "POSE LEVEL" and place.carry_blocked
        q = place.q_cmd.copy()
        if not place.carry_blocked:
            break
    assert place.trace[-1]["tcp_tilt_deg"] <= 5.
    assert place.phase == "carry" and not place.above_samples


def test_225902_partial_cylinder_with_background_depth() -> None:
    rgb, depth, tray = scene()
    error = np.array([.008, -.012])
    image, zmap = body_scene(rgb, depth, tray, "right", .04, error)
    # Blue label seen through a gripper, with foreground depth on only a minority of pixels.
    y, x = np.where(image[:, :, 2] == 180)
    rng = np.random.default_rng(225902)
    bad = rng.random(len(x)) < .62
    zmap[y[bad], x[bad]] -= rng.uniform(.06, .13, bad.sum())
    diag = {}
    result = tray.body_error("right", image, zmap, .03, .04, diagnostics=diag)
    assert result is not None, diag
    assert diag["body_method"] == "circle_pairs"
    np.testing.assert_allclose(result, error, atol=.005)


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_004706_low_clearance_high_tilt_recovers_before_transport() -> None:
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    rgb, depth, tray = scene()
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 36.2]))
    r, start = model.fk(q)
    floor = start[2] - .02783
    place = Placement("right", model, floor - tray.surface_offset, .03, 0.)
    # A stale high target must not keep the vertical retreat at zero.
    place.q_cmd = q + model.tcp_translation_to_dq(q, r.T @ [0., 0., .011])
    for i in range(150):
        now = i / 30
        cmd = place.update(now, 1/30, q, -36.84, 4., tray, rgb, depth, now, q)
        row = place.trace[-1]
        if not place.carry_blocked:
            break
        cmd["right_joint_1.pos"] = 0.
        place.check_transport(cmd)
        q = place.q_cmd.copy()
        rot, pos = model.fk(q)
        assert np.linalg.norm((pos - start)[:2]) < .001
        if row.get("pose_recovery") == "raise":
            assert pos[2] > floor + row["gap_mm"] / 1000 - .00001
            np.testing.assert_allclose(rot, r, atol=.001)
        else:
            assert row["pose_recovery"] == "level" and row["gap_mm"] >= 35.
    assert place.trace[0]["tcp_tilt_deg"] > 10.
    assert place.trace[0]["pose_recovery"] == "raise"
    assert any(x.get("pose_recovery") == "level" for x in place.trace)
    assert not place.carry_blocked and place.phase == "carry"
    assert row["tcp_tilt_deg"] <= 5. and row["gap_mm"] >= 35.
    assert place.carry_z >= floor + .037


def test_004706_recover_loaded_aperture_but_never_chase_lost_contact() -> None:
    hold = ContactGrip(25.)
    for _ in range(4):
        hold.close(-38., -39.68, .7, 1/30)
    hold.request = -33.324
    hold.begin_lift(-36.84)
    for pos, torque, step in [(-36.42, 1.331, .20), (-36.23, 1.267, .20), (-35.92, 1.121, .31)]:
        previous = hold.request
        cmd = hold.command(pos, torque, 1/30)
        assert not hold.ready and hold.reason == "GRIP RECOVER"
        assert cmd - previous == pytest.approx(step)
        assert cmd <= min(hold.target_deg, pos + np.degrees(1.875 / hold.kp))
        assert cmd <= hold.target_deg
    assert hold.command(-35.92, 1.51, 1/30) == cmd and hold.ready
    assert hold.command(-35., .70, 1/30) == cmd and not hold.ready
    assert hold.command(-33.45, .085, 1/30) == cmd and hold.slipping


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
@pytest.mark.parametrize("tilt", [-5.19, 5.19, -14.38])
def test_005754_loaded_handoff_levels_without_dropping_j7_support(tilt: float) -> None:
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    rgb, depth, tray = scene()
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 25. + tilt]))
    bias = model.deg_to_q(np.array([.915, .509, .522, 2.065, .634, .268, 4.67]))
    last = q + bias
    floor = model.fk(q)[1][2] - .03969
    place = Placement("right", model, floor - tray.surface_offset, .03, 0.)
    for i in range(180):
        now = i / 30
        place.update(now, 1/30, q, -36.88, 4., tray, rgb, depth, now, last)
        row = place.trace[-1]
        assert np.max(abs(np.degrees(place.q_cmd - last))) <= .40001
        if not place.carry_blocked:
            break
        assert row["pose_recovery"] == "level", row
        assert row["predicted_tilt_deg"] < row["tcp_tilt_deg"]
        last = place.q_cmd.copy()
        q = last - bias
    assert place.trace[0]["handoff_j7_bias_deg"] == 4.67
    assert not place.carry_blocked and row["tcp_tilt_deg"] <= 5.
    assert row["gap_mm"] >= 35.
    if tilt < 0:
        assert any(r.get("j7_limited") for r in place.trace)


def test_005754_grip_compensates_compression_only_with_contact() -> None:
    hold = ContactGrip(25.)
    for _ in range(4):
        hold.close(-38.5, -40.03, .603, 1/30)
    hold.request = -33.205
    hold.begin_lift(-36.88)
    first = hold.command(-36.64, 1.419, 1/30)
    second = hold.command(-36.14, 1.179, 1/30)
    assert .3 < second - first <= .50001
    assert not hold.ready and hold.reason == "GRIP RECOVER"
    assert second <= -36.14 + np.degrees(1.875/25.)
    assert hold.command(-36.14, 1.50, 1/30) == second and hold.ready
    trimmed = hold.command(-36.14, 1.65, 1/30)
    assert trimmed < second
    assert hold.command(-33.82, .354, 1/30) == trimmed and not hold.ready


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
@pytest.mark.parametrize("stalled", [False, True])
def test_010547_clearance_recovers_once_with_stale_height_bias(stalled: bool) -> None:
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    rgb, depth, tray = scene()
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 25.]))
    r, pos = model.fk(q)
    floor = pos[2] - .03486
    place = Placement("right", model, floor - tray.surface_offset, .03, 0.)
    place.carry_z = floor + .03929
    bias = model.tcp_translation_to_dq(q, r.T @ [0., 0., .007])
    last = q + bias
    for i in range(48):
        place.update(i/30, 1/30, q, -36., 4., tray, rgb, depth, i/30, last)
        if not place.carry_blocked:
            break
        last = place.q_cmd.copy()
        if not stalled:
            q = last - bias
    assert place.trace[0]["z_lead_mm"] > 5.
    assert place.trace[0]["raise_mm"] > .30
    assert sum(row.get("raise_referenced", 0) for row in place.trace) == 1
    if stalled:
        assert place.carry_blocked
        assert place.trace[-1]["z_lead_mm"] <= 5.01
        assert place.trace[-1]["raise_mm"] == 0.
    else:
        assert place.trace[-1]["gap_mm"] >= 37.
        assert not place.carry_blocked


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_010547_no_arc_registration_and_fresh_label_required(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    rgb, depth, tray = scene()
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 25.]))
    r, pos = model.fk(q)
    offset = np.array([.002, -.001, 0.])
    place = Placement("right", model, pos[2] - tray.surface_offset - .04, .03, 0.,
                      grasp_offset_tcp=r.T @ offset)
    monkeypatch.setattr(tray, "_fit_body", lambda *args: [])
    image, zmap = body_scene(rgb, depth, tray, "right", .04, np.zeros(2))
    for i in range(3):
        place.update(i/30, 1/30, q, -36., 4., tray, image, zmap, i/30, q)
        assert place.trace[-1]["body_method"] == "label_width", place.trace[-1]
    np.testing.assert_allclose(place.target_world, (pos + offset)[:2], atol=.005)
    place.update(.1, 1/30, q, -36., 4., tray, rgb, depth, .1, q)
    assert place.phase == "carry" and place.above_samples == 0
    for i in range(4, 7):
        place.update(i/30, 1/30, q, -36., 4., tray, image, zmap, i/30, q)
        assert place.trace[-1]["xy_source"] == "tcp+label"
    assert place.phase == "align"


def test_011403_tray_registration_without_bottle() -> None:
    reg = TrayRegistration()
    intr = Intrinsics(400., 400., 212., 120.)
    mask = np.zeros((240, 424), dtype=np.uint8)
    mask[40:201, 92:333] = 255
    depth = np.full(mask.shape, .4)
    corners = np.array([[-.12, -.08, .60], [.12, -.08, .60], [-.12, .08, .60], [.12, .08, .60]])
    basis = np.array([[0., -1., 0.], [-1., 0., 0.]])
    yaw = np.deg2rad(7.)
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    camera_r = np.vstack((rot @ basis, [0., 0., -1.]))
    camera_p = np.array([.24, -.08, .52])

    def sample(t: float, z: np.ndarray, p: np.ndarray) -> None:
        reg.observe(t, mask, z, intr, camera_r, p, corners, basis, np.array([0., 0., -1.]))

    sample(0., depth * 0, camera_p)
    assert reg.status == "wrist_depth"
    sample(.1, depth, camera_p + [.025, 0, 0])
    for i in range(2, 6):
        sample(i/10, depth, camera_p)
        sample(i/10, depth, camera_p)
    assert reg.result is None and reg.status == "unstable"
    sample(.6, depth, camera_p)
    assert reg.result is not None
    for corner in corners:
        expected = camera_p + camera_r @ (corner - [0., 0., .20])
        np.testing.assert_allclose(reg.result.world(corner), expected, atol=.0001)


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_011403_j7_at_limit_allows_six_axis_carry() -> None:
    model = ArmModel("right")
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 25.]))
    r, start = model.fk(q)
    bias = model.deg_to_q(np.array([0., 0., 0., 0., 0., 0., 5.]))
    place = Placement("right", model, start[2] - .04, .03, 0.)
    delta = np.array([.005, .003, 0.])
    if model.tcp_translation_to_dq(q, r.T @ delta)[6] * bias[6] < 0:
        delta *= -1
    for i in range(12):
        r, pos = model.fk(q)
        cmd = place.update(i/30, 1/30, q, -36., 4., None, None, None, -1., q+bias)
        target = q + model.tcp_translation_to_dq(q, r.T @ delta)
        cmd.update({f"right_joint_{j}.pos": v for j, v in enumerate(model.q_to_deg(target), 1)})
        place.check_transport(cmd)
        assert place.trace[-1].get("j7_redistributed") == 1, place.trace[-1]
        assert not place.carry_blocked, place.reason
        assert place.q_cmd[6] == pytest.approx(q[6]+bias[6])
        q = place.q_cmd - bias
    moved = model.fk(q)[1] - start
    assert moved @ delta > .004 * np.linalg.norm(delta)
    assert abs(moved[2]) < .001


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_011403_calibrated_no_arc_needs_current_bottle(monkeypatch: pytest.MonkeyPatch) -> None:
    model = ArmModel("right")
    rgb, depth, tray = scene()
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 25.]))
    r, pos = model.fk(q)
    rot = np.vstack((tray.basis, tray.up))
    offset = np.array([.0018, -.0009, 0.])
    calibration = EgoCalibration(rot, pos + offset - rot @ tray.targets["right"], .002)
    place = Placement("right", model, pos[2] - tray.surface_offset - .04, .03, 0.,
                      grasp_offset_tcp=r.T @ offset, calibration=calibration)
    monkeypatch.setattr(Tray, "_fit_body", staticmethod(lambda *args: []))
    image, zmap = body_scene(rgb, depth, tray, "right", .04, np.zeros(2))
    for i in range(6):
        current = (rgb, depth) if i == 2 else (image, zmap)
        place.update(i/30, 1/30, q, -36., 4., tray, *current, i/30, q)
        row = place.trace[-1]
        assert row["world_source"] == "tray_calibration"
        assert row["above_samples"] == [1, 2, 0, 1, 2, 3][i]
        if i != 2:
            assert row["xy_source"] == "tcp+label"
        assert place.phase == ("align" if i == 5 else "carry")


def test_ego_count_assigns_one_center_or_equal_cells() -> None:
    rgb, depth, tray = scene()
    halves = tray.targets.copy()
    tray.plan_slots(1)
    assert len(tray.slots) == 1
    for side in ("left", "right"):
        np.testing.assert_allclose(tray.targets[side], (halves["left"] + halves["right"]) / 2)
        image, zmap = body_scene(rgb, depth, tray, side, .04, np.zeros(2))
        np.testing.assert_allclose(tray.body_error(side, image, zmap, .03, .04), [0., 0.], atol=.004)
    tray.plan_slots(2)
    for side in halves:
        np.testing.assert_allclose(tray.targets[side], halves[side])
    tray.plan_slots(3)
    assert len(tray.slots) == 3
    np.testing.assert_allclose(tray.slots[1], (halves["left"] + halves["right"]) / 2)
    tray.plan_slots(40)
    assert not tray.slot_fits("right", .03)


def test_012447_reports_calibration_failures_before_lift(caplog: pytest.LogCaptureFixture) -> None:
    st = IbvsAssistStrategy.__new__(IbvsAssistStrategy)
    st._tray_info = {"tray_status": "searching"}
    st._tray = None
    reg = TrayRegistration()
    rgb, depth, tray = scene()
    with caplog.at_level("INFO", logger="openarm_src.grasp.ibvs_assist"):
        st._calibrate_ego("right", None, {}, reg, rgb, depth, time.perf_counter())
        st._tray = tray
        for _ in range(2):
            st._calibrate_ego("right", None, {}, reg, rgb, depth, time.perf_counter() - .2)
    assert "waiting_tray" in caplog.text and "searching" in caplog.text
    assert caplog.text.count("stale") == 1 and "80 ms" in caplog.text


def masked_frame(rgb: np.ndarray, depth: np.ndarray, stamp: float) -> Detection:
    mask = rgb[..., 2] == 180
    box = Box(0, 0, 640, 480, .35, mask=mask)
    return Detection("ego", round(stamp*1000), stamp, [box], depth, depth.shape, rgb)


@pytest.mark.parametrize("hits,status", [(19, "partial"), (20, "visible")])
def test_tray_visibility_threshold(hits: int, status: str) -> None:
    rgb, depth, tray = scene()
    a, b, c, d = tray.corners
    sampled = np.zeros_like(depth)
    points = [(1-y)*((1-x)*a+x*b) + y*((1-x)*c+x*d)
              for y in np.linspace(.1, .9, 5) for x in np.linspace(.1, .9, 7)]
    for u, v in np.rint(points[:hits]).astype(int):
        sampled[v, u] = depth[v, u]
    info = {}
    assert tray.visible(rgb, sampled, info)
    assert info == {"tray_hits_grid": hits, "tray_visibility": status}


def test_012828_partial_tray_keeps_slot_but_rejects_motion() -> None:
    rgb, depth, tray = scene()
    tray.plan_slots(1)
    slot = tray.slots[0].copy()
    info = {}
    assert not tray.visible(np.roll(rgb, 23, axis=1), depth, info)
    assert info["tray_visibility"] == "moved"
    for corner in tray.corners:
        u, v = np.rint(.8*corner + .2*tray.corners.mean(axis=0)).astype(int)
        cv2.circle(rgb, (u, v), 28, (0, 0, 0), -1)
    assert tray.visible(rgb, depth, info)
    assert info["tray_hits_grid"] >= 20 and info["tray_visibility"] == "visible"
    np.testing.assert_array_equal(tray.slots[0], slot)
    assert not tray.visible(np.zeros_like(rgb), depth-.08, info)
    assert info["tray_visibility"] == "occluded"


def test_012828_cap_without_arc_ignores_blue_background() -> None:
    rgb, depth, tray = scene()
    tray.plan_slots(1)
    rgb[:] = [10, 100, 179]
    cap = tray.slots[0] + .24*tray.up
    u, v = tray.project(cap)
    rgb[v+12:v+90, u-27:u+28] = [10, 100, 180]
    rgb[v-4:v+12, u-12:u+12] = 240
    depth[v-4:v+12, u-12:u+12] = cap[2]
    depth[v+12:v+90, u-27:u+28] = 0.
    result = masked_frame(rgb, depth, .01)
    result.boxes[0].mask[v-4:v+12, u-12:u+12] = True
    info = {}
    error = tray.mask_error("right", result, .03, .04, None, None, info)
    assert info["body_method"] == "mask_cap", info
    assert np.linalg.norm(error) < .003
    depth[v-4:v+12, u-12:u+12] = 0.
    assert tray.mask_error("right", result, .03, .04, None, np.zeros(2), {}) is None


def test_012828_near_slot_requires_distinct_frames_and_full_support_to_lower() -> None:
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 25.]))
    _, pos = model.fk(q)
    rgb, depth, tray = scene()
    tray.plan_slots(1)
    # Shorten the tray along the approach direction to put the footprint over its edge.
    tray.corners = np.array([tray.project(tray.slots[0]+tray.basis.T @ [x, y])
                             for x in (.075, -.075) for y in (.1, -.1)])
    place = Placement("right", model, pos[2]-.06, .03, 0.)
    err = np.array([.052, 0.])
    place.target_world = pos[:2]+err
    image, zmap = body_scene(rgb, depth, tray, "right", .06, err)

    def tick(now: float, t: float) -> None:
        place.update(now, 1/30, q, -40., 4., tray, image, zmap, now, q,
                     use_masks=True, detection=masked_frame(image, zmap, t))

    for i in range(4):
        tick(.01+i*.02, .01)
    assert place.above_samples == 1, place.trace[-1]
    tick(.2, .01)
    assert place.above_samples == 0
    for i in range(4):
        tick(.3+i*.03, .3+i*.03)
    assert place.phase == "align", place.trace[-1]
    assert place.trace[-1]["near_slot_one"] and not place.trace[-1]["footprint_inside"]
    assert not place.reason
    assert place.aligned == 0


def test_014246_bias_depth_gap_and_early_handoff() -> None:
    """A bad TCP translation must not filter out the cloud needed to measure it."""
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 25.]))
    _, pos = model.fk(q)
    rgb, depth, tray = scene()
    tray.plan_slots(1)
    tray.corners = np.array([tray.project(tray.slots[0]+tray.basis.T @ [x, y])
                             for x in (.075, -.075) for y in (.11, -.11)])
    place = Placement("right", model, pos[2]-.06, .03, 0.)
    error = np.array([0., .088])
    place.target_world = pos[:2]+error+[.035, 0.]
    image, zmap = body_scene(rgb, depth, tray, "right", .06, error)

    def tick(i: int, missing: bool = False) -> dict:
        now = i/30
        result = masked_frame(image, np.zeros_like(zmap) if missing else zmap, now)
        place.update(now, 1/30, q, -36., 4., tray, image, zmap, now, q,
                     use_masks=True, detection=result)
        return place.trace[-1]

    for i in range(4):
        assert tick(i)["body_fit_status"] == "tcp_mismatch"
        assert place.above_samples == 0
    for i in (4, 5):
        row = tick(i)
        assert row["center_inside"] and not row["footprint_inside"] and not row["near_slot_one"]
    np.testing.assert_allclose(place.tcp_bias, [-.035, 0.], atol=.003)
    assert place.above_samples == 2
    for i in (6, 7):
        assert tick(i, True)["above_samples"] == 2
        assert place.phase == "carry"
    assert tick(8)["handoff"] == "center_inside"
    assert place.phase == "align"
    place.aligned = 4
    before = place.q_cmd.copy()
    tick(9, True)
    assert place.phase == "align" and not place.aligned
    assert place.trace[-1]["xy_source"] == "locked_tcp"
    step = model.fk(place.q_cmd)[1] - model.fk(before)[1]
    assert step[:2] @ error > 0 and abs(step[2]) < .0001
    tick(14, True)
    assert not place.reason and place.phase == "align"


def test_014246_cap_translation_requires_paired_body() -> None:
    place = Placement("right", None, .3, .03, 0.)
    rec = dict(ego_masks=1, body_x_mm=10., body_y_mm=5., cap_x_mm=45., cap_y_mm=7.)
    for i in range(5):
        place._observe_cap(i/30, rec)
    np.testing.assert_array_equal(place.cap_bias, np.zeros(2))
    for i in range(5, 10):
        place._observe_cap(i/30, dict(rec, independent_body=1))
    np.testing.assert_allclose(place.cap_bias, [-.035, -.002])
    for i in range(10, 16):
        place._correct_prediction(i/30, np.zeros(2), np.array([.035, 0.]), rec)
    np.testing.assert_array_equal(place.tcp_bias, np.zeros(2))


def test_014246_foreground_and_42_remaining_label_points() -> None:
    rgb, depth, tray = scene()
    tray.plan_slots(1)
    image, zmap = body_scene(rgb, depth, tray, "right", .06, np.zeros(2))
    result = masked_frame(image, zmap, .1)
    mask = result.boxes[0].mask
    assert tray.foreground_fraction("right", np.zeros(2), .06, .03, depth) == 0.
    v, u = np.where(cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)))
    z = zmap[v, u]
    points = np.column_stack(((u-320)*z/400, (v-240)*z/400, z))
    center = tray.basis @ tray.slots[0]
    near = (center-points @ tray.basis.T) @ center > .023*np.linalg.norm(center)
    idx = np.flatnonzero(near)
    selected = idx[np.linspace(0, len(idx)-1, 42).astype(int)]
    result.depth_m = np.full_like(zmap, .2)
    result.depth_m[v[selected], u[selected]] = z[selected]
    info = {}
    error = tray.mask_error("right", result, .03, .06, None, np.zeros(2), info)
    assert info["body_local_points"] == 42 and info["foreground_fraction"] >= .3
    assert info.get("sparse_label") and np.linalg.norm(error) < .003, info
    result.depth_m.fill(.2)
    assert tray.mask_error("right", result, .03, .06, None, np.zeros(2), {}) is None


def test_015549_bias_window_rejects_outlier_and_expires() -> None:
    place = Placement("right", None, .3, .03, 0.)
    raw = np.zeros(2)
    rec = {"independent_body": 1}
    for i, x in enumerate([.032, .033, -.020, .031, .032, .034]):
        place._correct_prediction(i*.08, raw, np.array([x, 0.]), rec)
    np.testing.assert_allclose(place.tcp_bias, [.032, 0.])
    place._correct_prediction(1., raw, np.array([-.02, 0.]), rec)
    assert len(place.bias_samples) == 1
    np.testing.assert_allclose(place.tcp_bias, [.032, 0.])


def test_015549_tip_rejects_blank_and_background(monkeypatch: pytest.MonkeyPatch) -> None:
    rgb, depth, tray = scene()
    assert left_tip(np.zeros_like(rgb), None, {}) is None
    tray.plan_slots(1)
    pixel = np.array(tray.project(tray.slots[0]))
    monkeypatch.setattr("openarm_src.grasp.ego_tip.left_tip", lambda *args: pixel)
    tip = RightTip()
    for t in range(7):
        rec = {}
        assert tip.observe(tray, rgb, depth, .04, t/30, np.eye(3), .03, None, None, rec) is None
        assert rec["body_fit_status"] == "tip_depth"
    assert tip.offset is None


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
@pytest.mark.parametrize("stop", ["endpoint", "contact", "stalled"])
def test_fixed_place_ego_left_then_down(stop: str) -> None:
    """Simulate loaded encoders, with contact, no contact or a stall without unloading."""
    model = ArmModel("right")
    q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 25.]))
    bias = model.deg_to_q(np.array([.68, .54, .51, 2., .81, -1.12, 4.61]))
    start = model.fk(q)[1]
    place = Placement("right", model, start[2]-.05, .0315, 0., grip_target=-33., fixed_place=True)
    grip = -36.
    sent = q+bias
    for i in range(850):
        pos = model.fk(q)[1]
        stopped = stop != "endpoint" and start[2]-pos[2] >= .020
        load = 1. if stopped and stop == "contact" else 4.
        command = place.update(i/30, 1/30, q, grip, load, None, None, None, -1., sent, grip_torque=1.5)
        assert len(command) == 8
        if place.phase == "transfer":
            assert abs(pos[2]-start[2]) < .0005
            assert grip <= -33.
        elif place.phase == "lower":
            assert pos[1]-start[1] == pytest.approx(.220, abs=.0005)
        if place.phase == "placed":
            break
        sent = place.q_cmd.copy()
        if not stopped:
            q = sent-bias
        grip = min(grip, place.grip)
    triggers = [a["release_trigger"] for a in place.trace if "release_trigger" in a]
    if stop == "stalled":
        assert not triggers and place.phase == "lower" and place.grip == -33.
    else:
        assert place.phase == "placed", (place.reason, place.trace[-1])
        assert triggers == ["motor_contact" if stop == "contact" else "encoder_35mm"]
        assert start[2]-pos[2] == pytest.approx(.020 if stop == "contact" else .035, abs=.0006)
        assert grip < -53.
