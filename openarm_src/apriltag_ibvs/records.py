"""Experiment files, settling criteria and aggregation."""

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openarm_src.grasp.kinematics import ArmModel

from .geometry import PointTracker, View

SETTLE_FRAMES = 5
START_JOINT_TOL = 1.0
START_PIXEL_TOL = 5.0
STATIONARY_DEG = 0.4
RECORDING_VERSION = 2


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON experiment record."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Create a new JSON record without overwriting an earlier experiment."""
    with path.open("x", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def servo_tag_ids(setup: dict[str, Any]) -> tuple[int, ...]:
    """Read the fixed servo tag IDs, using all board tags for older recordings."""
    ids = setup.get("servo_ids")
    return tuple(setup["board"]["ids"] if ids is None else ids)


def servo_point_count(setup: dict[str, Any]) -> int:
    """Count points for a bottle reference or an AprilTag recording."""
    return 4 if setup.get("bottle") is not None else 4 * len(servo_tag_ids(setup))


def validate_setup(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    """Require matching geometry, calibration and robot across recordings and trials."""
    for key in ("camera", "side", "urdf_sha256", "handeye"):
        if key not in expected or key not in actual:
            raise ValueError(f"Missing experiment setup field: {key}.")
        if expected[key] != actual[key]:
            raise ValueError(f"Saved and current experiment setups differ in {key}.")
    bottle = expected.get("bottle")
    if bottle != actual.get("bottle"):
        raise ValueError("Saved and current experiment setups differ in bottle reference.")
    if bottle is not None:
        return
    if expected["board"] != actual["board"]:
        raise ValueError("Saved and current experiment setups differ in board.")
    if servo_tag_ids(expected) != servo_tag_ids(actual):
        raise ValueError("Saved and current experiment setups differ in servo tag IDs.")


def arm_for_recording(setup: dict[str, Any], urdf_path: Path | None = None) -> ArmModel:
    """Open the same arm model used to record the setup."""
    urdf = Path(urdf_path or os.environ.get("OPENARM_URDF", "")).expanduser()
    if not urdf.is_file():
        raise ValueError("Set OPENARM_URDF or pass --urdf to compute TCP coordinates.")
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != setup["urdf_sha256"]:
        raise ValueError("The URDF must match the recorded setup to compute TCP coordinates.")
    return ArmModel(setup["side"], str(urdf))


def start_errors(
    start: dict[str, Any], tracker: PointTracker, view: View, joints: np.ndarray
) -> tuple[float, float]:
    """Measure maximum joint mismatch and corner RMSE relative to the taught start."""
    return (
        float(np.max(np.abs(joints - np.array(start["joints_deg"])))),
        tracker.pixel_rmse(view.points, np.asarray(start["points"])),
    )


@dataclass
class Settling:
    """Count consecutive qualifying observations on distinct, timely frames."""

    consecutive: int = 0
    previous_at: float | None = None

    def update(self, qualified: bool, captured_at: float, required: int = SETTLE_FRAMES) -> bool:
        """Update the qualifying streak and report whether the dwell is complete."""
        if self.previous_at is not None and captured_at <= self.previous_at:
            return False
        if self.previous_at is not None and captured_at - self.previous_at > 0.15:
            self.consecutive = 0
        self.previous_at = captured_at
        self.consecutive = self.consecutive + 1 if qualified else 0
        return self.consecutive >= required


TRACE_COLUMNS = (
    "elapsed_s",
    "frame",
    "steps",
    "visible_tags",
    "pixel_rmse",
    "reprojection_px",
    "x_error_mm",
    "y_error_mm",
    "z_error_mm",
    "roll_error_deg",
    "pitch_error_deg",
    "yaw_error_deg",
    "camera_z_mm",
    "plane_distance_mm",
    "q_deg",
    "command_deg",
    "phase",
)


class Trial:
    """Stream the trace and save the outcome of one servo trial."""

    def __init__(
        self,
        path: Path,
        method: str,
        start: dict[str, Any],
        settings: dict[str, Any],
        started_at: float,
        initial_joints: np.ndarray,
    ):
        """Open the trace and retain the settings and the observed initial state."""
        self.path = path
        self.method = method
        self.xyz_only = settings.get("shared", {}).get("servo_axes") == "xyz"
        self.start = start
        self.settings = settings
        self.started_at = started_at
        self.initial_joints_deg = initial_joints.tolist()
        self.joint_error = float(np.max(np.abs(initial_joints - np.asarray(start["joints_deg"]))))
        self.initial_px: float | None = None
        self.initial_points: np.ndarray | None = None
        self.start_pixel_error: float | None = None
        self.first_view_s: float | None = None
        self.last_px: float | None = None
        self.final_errors: dict[str, Any] = {}
        self.max_joint_tracking_error_deg = 0.0
        self.tracking_failure: dict[str, Any] | None = None
        self.steps = 0
        self.goal_points: np.ndarray | None = None
        self.frames = 0
        self.settling = Settling()
        self.target_lost_at: float | None = None
        self.reacquire = Settling()
        self.reacquisitions = 0
        self.xyz_start = Settling()
        self.tracking_wait_since: float | None = None
        self.wrist_trim_nm = [0.0, 0.0]
        self.file = (path / "trace.csv").open("x", newline="", encoding="utf-8", buffering=1)
        self.trace = csv.writer(self.file)
        self.log_centroid = start["setup"].get("bottle") is not None
        columns = (*TRACE_COLUMNS, "mask_centroid_u_px", "mask_centroid_v_px")
        self.trace.writerow(columns if self.log_centroid else TRACE_COLUMNS)

    def log(
        self,
        now: float,
        visible: int,
        view: View | None,
        tracker: PointTracker,
        joints: np.ndarray,
        command: np.ndarray | None,
        *,
        phase: str | None = None,
    ) -> None:
        """Record one control observation and any position command."""
        self.frames += 1
        errors: list[float | None] = [None] * 10
        centroid: list[float | None] = [None, None] if self.log_centroid else []
        if view is not None:
            _, xyz, rpy = tracker.errors(view)
            goal = self.goal_points if self.xyz_only else tracker.goal
            if self.first_view_s is None:
                self.first_view_s = max(0.0, now - self.started_at)
                self.initial_points = view.points.copy()
                self.start_pixel_error = tracker.pixel_rmse(view.points, np.asarray(self.start["points"]))
            px = tracker.pixel_rmse(view.points, goal) if goal is not None else None
            if self.initial_px is None and goal is not None:
                self.initial_px = tracker.pixel_rmse(self.initial_points, goal)
            self.last_px = px
            self.final_errors = {
                "xyz_mm": (xyz * 1000).tolist(),
                "rpy_deg": rpy.tolist(),
                "camera_z_mm": float(view.translation[2] * 1000),
            }
            if self.log_centroid and view.centroid_px is not None:
                centroid = view.centroid_px.tolist()
                self.final_errors["mask_centroid_px"] = centroid
            errors = [
                px,
                view.reprojection_px,
                *(xyz * 1000),
                *rpy,
                view.translation[2] * 1000,
                view.plane_distance * 1000,
            ]
        self.trace.writerow(
            [
                max(0.0, now - self.started_at),
                self.frames,
                self.steps,
                visible,
                *errors,
                json.dumps(joints.tolist()),
                json.dumps(command.tolist()) if command is not None else "",
                phase,
                *centroid,
            ]
        )

    def finish(self, status: str, now: float) -> str:
        """Close the trace and record the final metrics and status."""
        self.file.close()
        elapsed = max(0.0, now - self.started_at)
        success = status == "converged"
        summary = {
            "method": self.method,
            "start_id": self.start["id"],
            "setup": self.start["setup"],
            "settings": self.settings,
            "status": status,
            "elapsed_s": elapsed,
            "steps": self.steps,
            "visual_steps": self.steps,
            "frames": self.frames,
            "convergence_s": elapsed if success else None,
            "convergence_steps": self.steps if success else None,
            "initial_px": self.initial_px,
            "initial_joints_deg": self.initial_joints_deg,
            "first_view_s": self.first_view_s,
            "max_joint_tracking_error_deg": self.max_joint_tracking_error_deg,
            "target_reacquisitions": self.reacquisitions,
            "start_joint_error_deg": self.joint_error,
            "start_pixel_error_px": self.start_pixel_error,
            "matched_start": self.joint_error <= START_JOINT_TOL
            and self.start_pixel_error is not None
            and self.start_pixel_error <= START_PIXEL_TOL,
            "final_px": self.last_px,
            "last_valid_pose_error": self.final_errors,
        }
        if self.xyz_only:
            summary["j6_trim_nm"], summary["j7_trim_nm"] = self.wrist_trim_nm
        if self.tracking_failure is not None:
            summary["tracking_failure"] = self.tracking_failure
        write_json(self.path / "summary.json", summary)
        time_value = f"{elapsed:.2f} s / {self.steps} steps"
        pixel_value = f"{self.last_px:.2f} px" if self.last_px is not None else "—"
        result = f"{self.method} | {status} | {time_value} | {pixel_value}"
        return result


REPORT_COLUMNS = (
    "run",
    "start_id",
    "method",
    "status",
    "goal_z_mm",
    "servo_axes",
    "convergence_s",
    "convergence_steps",
    "initial_px",
    "final_px",
    "elapsed_s",
    "steps",
    "probe_steps",
    "visual_steps",
    "first_view_s",
    "max_joint_tracking_error_deg",
    "start_joint_error_deg",
    "start_pixel_error_px",
    "matched_start",
)


def report(root: Path, output: Path | None) -> None:
    """List trials and aggregate comparable runs by start, settings and method."""
    runs = []
    for path in sorted(root.rglob("summary.json")):
        if not (path.parent / "trace.csv").is_file():
            continue
        run = read_json(path)
        # Trials before the goal was recorded used 70 mm.
        shared = run["settings"]["shared"]
        goal_z_mm = shared.get("goal_z_mm", 70)
        servo_axes = shared.get("servo_axes", "xyz" if run["method"] == "uncalibrated" else "xyz_rpy")
        run.setdefault("visual_steps", run["steps"] - run.get("probe_steps", 0))
        runs.append(
            {
                "run": str(path.parent.relative_to(root)),
                **run,
                "goal_z_mm": goal_z_mm,
                "servo_axes": servo_axes,
            }
        )
    if not runs:
        raise ValueError(f"No completed trials in {root}")
    if output is not None:
        with output.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, REPORT_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(runs)
    print(" | ".join(REPORT_COLUMNS))
    for run in runs:
        print(" | ".join(str(run.get(key)) if run.get(key) is not None else "—" for key in REPORT_COLUMNS))

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        # Match the saved start and all shared controller/termination settings.
        if run.get("matched_start", True):
            key = (run["start_id"], json.dumps(run["settings"]["shared"], sort_keys=True))
            groups.setdefault(key, []).append(run)
    for (start_id, settings), group in groups.items():
        methods = {run["method"] for run in group}
        print(f"\nStart {start_id} | {settings}")
        if methods != {"uncalibrated"} and ("ibvs" not in methods or len(methods) < 2):
            print("Awaiting a matched IBVS and PINN trial.")
        for method in sorted(methods):
            checkpoints = sorted(
                {run["settings"]["checkpoint"] or "" for run in group if run["method"] == method}
            )
            for checkpoint in checkpoints:
                trials = [
                    run
                    for run in group
                    if run["method"] == method and (run["settings"]["checkpoint"] or "") == checkpoint
                ]
                good = [run for run in trials if run["status"] == "converged"]
                suffix = f" [{checkpoint[:12]}]" if checkpoint else ""
                line = f"{method}{suffix}: {len(good)}/{len(trials)} converged"
                if good:
                    means = [
                        np.mean([run[key] for run in good])
                        for key in ("convergence_s", "convergence_steps", "final_px")
                    ]
                    line += f", mean {means[0]:.2f} s / {means[1]:.1f} steps / {means[2]:.2f} px"
                print(line)
