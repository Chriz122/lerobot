"""Run with python -m openarm_src.apriltag_ibvs."""

import argparse
import math
import os
from pathlib import Path

from openarm_src.utils import config

from .geometry import GOAL_Z
from .records import report


def positive(value: str) -> float:
    """Parse a positive real-valued argument."""
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def positive_int(value: str) -> int:
    """Parse a positive integer argument."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser_for_experiment() -> argparse.ArgumentParser:
    """Build the teach, run, train and report commands."""
    parser = argparse.ArgumentParser(
        description=f"Compare OpenArm IBVS controllers at {GOAL_Z * 100:g} cm."
    )
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, description in [
        ("teach", "Follow the leader, save an initial pose, or record training data."),
        ("run", "Restore a taught pose and run calibrated IBVS."),
    ]:
        live = modes.add_parser(mode, help=description)
        live.add_argument("--start", type=Path, required=mode == "run", help="Start pose .json file")
        live.add_argument("--side", choices=("left", "right"), default="right")
        live.add_argument("--follower-port")
        live.add_argument("--follower-id", default=config.DEFAULT_FOLLOWER_ID)
        live.add_argument("--serial", required=True, help="Wrist D405 serial number")
        live.add_argument(
            "--handeye", type=Path, required=True, help="Camera-to-TCP JSON for calibrated runs"
        )
        live.add_argument("--urdf", type=Path, default=os.getenv("OPENARM_URDF"))
        live.add_argument("--width", type=positive_int, default=424)
        live.add_argument("--height", type=positive_int, default=240)
        live.add_argument("--camera-fps", type=positive_int, default=30)
        live.add_argument("--hz", type=positive, default=15, help="Vision and automatic servo update rate")
        live.add_argument("--rows", type=positive_int, default=3)
        live.add_argument("--cols", type=positive_int, default=3)
        live.add_argument("--ids", nargs="+", type=int, help="AprilTag 36h11 IDs in row-major order")
        live.add_argument(
            "--servo-ids",
            nargs="+",
            type=int,
            help="Fixed subset for pose and servo. Teach uses all tags if the board fits, or the fitting tag "
            "nearest the center. Run uses the saved selection by default.",
        )
        live.add_argument("--tag-size-mm", type=positive, help="Measured black square side for AprilTag trials")
        live.add_argument("--gap-mm", type=float, default=4, help="Black-edge-to-edge gap in mm")
        live.add_argument("--bottle-reference", type=Path, help="Use a SAM 3.1 bottle reference instead of a tag")
        live.add_argument("--sam31-model", help="SAM 3.1 checkpoint path for bottle tracking")
        if mode == "teach":
            live.add_argument("--leader-port")
            live.add_argument("--leader-id", default=config.DEFAULT_LEADER_ID)
            live.add_argument("--record", type=Path, help="Optional measured-transition JSONL file")
        else:
            live.add_argument(
                "--calibrated",
                action="store_true",
                help=argparse.SUPPRESS,  # Accepted for existing calibrated commands.
            )
            live.add_argument(
                "--xyz-only", action="store_true", help="Keep the wrist attitude in calibrated runs"
            )
            live.add_argument(
                "--pixel-convergence", action="store_true",
                help="Finish calibrated six-axis trials after five consecutive frames below 2 px RMSE",
            )
            live.add_argument(
                "--no-xyz-speed-limit",
                action="store_true",
                help="Disable the 0.01 m/s camera translation cap in calibrated XYZ runs",
            )
            live.add_argument(
                "--no-joint-step-limit",
                action="store_true",
                help="Disable the 0.05 deg per-joint correction cap for visual servo steps",
            )
            live.add_argument(
                "--servo-speed-scale",
                type=positive,
                help="Fraction of the IK joint increment to command per step, up to 1 (default: 0.2)",
            )
            live.add_argument(
                "--no-joint-lag-wait",
                action="store_true",
                help="Replan XYZ steps at 0.9 deg command lag with the 1 deg feedback stop limit",
            )
            live.add_argument(
                "--checkpoint", type=Path, action="append", help="Add one PINN backbone"
            )
            live.add_argument("--output", type=Path, default=Path("openarm_src/apriltag_ibvs/runs"))
            live.add_argument("--gain", type=positive, default=1.0)
            live.add_argument(
                "--timeout", type=positive, help="Trial timeout in seconds (XYZ 60, six-axis 35)"
            )

    reference = modes.add_parser("bottle-reference", help="Measure the bottle mask centroid and mark its label.")
    reference.add_argument("--serial", required=True, help="Wrist D405 serial number")
    reference.add_argument("--output", type=Path, required=True)
    reference.add_argument("--query", default="bottle")
    reference.add_argument("--sam31-model")
    reference.add_argument("--label-width-mm", type=positive, required=True)
    reference.add_argument("--label-height-mm", type=positive, required=True)
    reference.add_argument("--width", type=positive_int, default=424)
    reference.add_argument("--height", type=positive_int, default=240)
    reference.add_argument("--camera-fps", type=positive_int, default=30)
    reference.add_argument("--image", type=Path, help="Use a captured wrist image at the active resolution")
    reference.add_argument("--corners", type=float, nargs=8, help="Raw pixel x y for TL, TR, BR, BL")

    training = modes.add_parser("train", help="Train an MLP or PINNsFormer-style image dynamics model.")
    training.add_argument("--model", choices=("mlp", "pinnsformer"), required=True)
    training.add_argument("--data", type=Path, nargs="+", required=True)
    training.add_argument("--validation", type=Path, nargs="*", default=[])
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--epochs", type=positive_int, default=100)
    training.add_argument("--batch-size", type=positive_int, default=64)
    training.add_argument("--lr", type=positive, default=0.001)
    training.add_argument(
        "--weights",
        type=float,
        nargs=3,
        metavar=("DATA", "PHYSICS", "INITIAL"),
        help="Loss weights (default: 1, 0.1, 1). The architecture enforces zero initial loss.",
    )
    training.add_argument(
        "--jacobian-weight", type=float, help="Weight for staying near the analytic Jacobian (default: 0.05)"
    )
    training.add_argument("--seed", type=int, default=7)
    training.add_argument("--device", default="cpu")
    training.add_argument("--urdf", type=Path, help="Recorded URDF for converting legacy joint angles")

    reporting = modes.add_parser("report", help="Summarize measured trials and export comparison CSV.")
    reporting.add_argument("runs", type=Path)
    reporting.add_argument("--csv", type=Path)
    return parser


def main() -> None:
    """Dispatch the selected experiment command."""
    parser = parser_for_experiment()
    args = parser.parse_args()
    try:
        if args.mode == "report":
            report(args.runs, args.csv)
        elif args.mode == "train":
            from .train import DEFAULT_JACOBIAN_WEIGHT, DEFAULT_WEIGHTS, train

            train(
                args.model,
                args.data,
                args.validation,
                args.output,
                args.epochs,
                args.batch_size,
                args.lr,
                tuple(args.weights) if args.weights is not None else DEFAULT_WEIGHTS,
                args.seed,
                args.device,
                args.urdf,
                jacobian_weight=DEFAULT_JACOBIAN_WEIGHT
                if args.jacobian_weight is None
                else args.jacobian_weight,
            )
        elif args.mode == "bottle-reference":
            from .live import capture_bottle_reference

            capture_bottle_reference(args)
        else:
            from .live import run_live

            if args.bottle_reference is None and args.tag_size_mm is None:
                raise ValueError("Supply --tag-size-mm for AprilTag or --bottle-reference for a bottle.")
            if args.start is not None and args.start.suffix != ".json":
                raise ValueError("--start must have a .json suffix.")
            if args.mode == "teach" and args.start is None and args.record is None:
                raise ValueError("Provide --start, --record, or both.")
            if args.mode == "run":
                if args.servo_speed_scale is not None and args.servo_speed_scale > 1.0:
                    raise ValueError("--servo-speed-scale must be greater than 0 and at most 1.")
                if args.no_xyz_speed_limit and not args.xyz_only:
                    raise ValueError("--no-xyz-speed-limit requires --xyz-only.")
                if args.pixel_convergence and args.xyz_only:
                    raise ValueError("--pixel-convergence requires calibrated six-axis control.")
                if args.timeout is None:
                    args.timeout = 35.0 if not args.xyz_only else 60.0
            if not 10 <= args.hz <= min(args.camera_fps, 30):
                raise ValueError("--hz must be between 10 and the lower of --camera-fps and 30.")
            follower = (
                config.DEFAULT_FOLLOWER_RIGHT_PORT
                if args.side == "right"
                else config.DEFAULT_FOLLOWER_LEFT_PORT
            )
            args.follower_port = args.follower_port or follower
            if args.mode == "teach":
                leader = (
                    config.DEFAULT_LEADER_RIGHT_PORT
                    if args.side == "right"
                    else config.DEFAULT_LEADER_LEFT_PORT
                )
                args.leader_port = args.leader_port or leader
                if args.follower_port == args.leader_port:
                    raise ValueError("Leader and follower require different CAN ports.")
            run_live(args)
    except (ValueError, OSError, ModuleNotFoundError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
