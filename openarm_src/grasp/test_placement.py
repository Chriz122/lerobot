"""Offline RGB-D, motor feedback and contact tests. No hardware."""

import os
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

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


@pytest.mark.parametrize("case", ["contact", "torque_only", "stall_only", "high", "stale", "short"])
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
            i / 30 if case != "stale" else 1.0, z, load, z if case != "high" else 0.05, 0.002
        )
    assert confirmed == (case == "contact")


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
@pytest.mark.parametrize("side", ["left", "right"])
def test_place_with_urdf_and_simulated_contact(side: str) -> None:
    """Simulate the measured TCP stopping on a surface with motor unloading."""
    pytest.importorskip("pinocchio")
    rgb, depth, tray = scene()
    model = ArmModel(side)
    sign = 1 if side == "right" else -1
    q = model.deg_to_q(np.array([-35 * sign, 0.0, 0.0, 100.0, 0.0, 0.0, 25 * sign]))
    r, start = model.fk(q)
    assert r[2, 0] > 0.99
    floor = start[2] - 0.06
    grip = -40.0
    hold = GripHold()
    for _ in range(7):
        hold.sample(grip, 3.0)
    hold.latch(0.0)
    place = Placement(side, model, floor - tray.surface_offset, 0.03, 0.0, hold=hold)
    phases = set()
    for i in range(500):
        r, pos = model.fk(q)
        gap = pos[2] - floor
        error = np.array([0.012, -0.018 * sign]) - (pos - start)[:2]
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
        cmd = place.update(now, 1 / 30, q, grip, load, tray, image, zmap, now, q, grip_torque=3.0)
        phases.add(place.phase)
        if place.phase == "carry":
            place.check_transport(cmd)
        if i < 3:
            assert place.phase == ("align" if i == 2 else "carry"), (place.reason, place.trace[-1])
        if not supported:
            assert -2 <= cmd[f"{side}_gripper.pos"] <= 0.0
            q = place.q_cmd.copy()
        else:
            assert np.linalg.norm(error) < 0.012
            grip = min(grip, cmd[f"{side}_gripper.pos"])
        if place.phase == "placed":
            break
    assert phases == {"carry", "align", "lower", "release", "placed"}, (place.reason, place.trace[-1])


@pytest.mark.skipif(not os.environ.get("OPENARM_URDF"), reason="requires arm model")
def test_transport_cannot_tip_or_release_and_missing_depth_stops_motion() -> None:
    """Excessive tilt or stale vision must not transfer control to placement."""
    pytest.importorskip("pinocchio")
    model = ArmModel("right")
    q = model.deg_to_q(np.array([-35.0, 0.0, 0.0, 100.0, 0.0, 0.0, 25.0]))
    _, pos = model.fk(q)
    place = Placement("right", model, pos[2] - 0.10, 0.03, 0.0)
    place.q_cmd = q.copy()
    cmd = {"right_joint_7.pos": 5.0, "right_gripper.pos": 0.0}
    place.check_transport(cmd)
    assert place.phase == "carry" and cmd["right_joint_7.pos"] == pytest.approx(25.0)
    assert place.update(0.2, 1 / 30, q, -40.0, 3.0, None, None, None, 0.2, q) == cmd
    assert place.reason == "EGO" and cmd["right_gripper.pos"] == 0.0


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
        visible=lambda rgb, depth: True,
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
