"""Plot measured AprilTag tracking error and compare controller performance."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

METHOD_STYLES = {
    "ibvs": ("IBVS", "#0072B2", "-"),
    "mlp": ("PINN-IBVS (MLP)", "#D55E00", "--"),
    "pinnsformer": ("PINN-IBVS (Transformer)", "#008C66", "-."),
}


@dataclass(frozen=True)
class Curve:
    """One trial's metadata and latest valid measurement at each command count."""

    summary: dict[str, Any]
    samples: dict[int, float]


def load_curves(root: Path) -> list[list[Curve]]:
    """Read measured runs and group them by recorded start and shared settings."""
    groups: dict[tuple[str, str], list[Curve]] = defaultdict(list)
    for path in sorted(root.rglob("summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        trace = path.with_name("trace.csv")
        if summary["method"] not in METHOD_STYLES or not trace.is_file():
            continue
        samples = {}
        visual_steps = previous_steps = 0
        with trace.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                # Detection precedes the command written on the same trace row.
                if row["pixel_rmse"]:
                    error = float(row["pixel_rmse"])
                    if math.isfinite(error):
                        samples[visual_steps] = error
                steps = int(row["steps"])
                if row.get("phase") != "probing":
                    visual_steps += steps - previous_steps
                previous_steps = steps
        if samples:
            settings = json.dumps(summary["settings"]["shared"], sort_keys=True)
            groups[summary["start_id"], settings].append(Curve(summary, samples))
    if not groups:
        raise ValueError(f"No IBVS or PINN trials with valid pixel errors in {root}")
    return sorted(
        groups.values(),
        key=lambda group: (len({curve.summary["method"] for curve in group}), len(group)),
        reverse=True,
    )


def plot_trials(
    root: Path,
    outputs: list[Path],
    *,
    histogram: bool = False,
    mean_error: bool = False,
    mean_error_bars: bool = False,
    mean_error_histogram: bool = False,
) -> None:
    """Plot error trajectories, mean error summaries, or trial-level distributions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    groups = load_curves(root)
    # load_curves orders by method coverage and then by number of trials.
    curves = groups[0]
    if {curve.summary["method"] for curve in curves} != set(METHOD_STYLES):
        raise ValueError(
            "A comparison requires all three methods under the same recorded start and settings."
        )
    shared_steps = []
    if not mean_error_bars:
        shared_steps = sorted(set.intersection(*(set(curve.samples) for curve in curves)))
        if not shared_steps:
            raise ValueError("No observed step is shared by all selected trials.")
        if not histogram and len(shared_steps) < 2:
            raise ValueError(
                "The comparison needs at least two observed steps shared by all selected trials."
            )
    by_method = {
        method: [curve for curve in curves if curve.summary["method"] == method] for method in METHOD_STYLES
    }
    distribution = histogram or mean_error_histogram
    mean_comparison = mean_error or mean_error_bars
    trial_errors = []
    if mean_error_bars:
        for method, group in by_method.items():
            values = np.array(
                [curve.summary.get("final_px") for curve in group if curve.summary["status"] == "converged"],
                dtype=float,
            )
            values = values[np.isfinite(values) & (values >= 0)]
            if not values.size:
                raise ValueError(
                    f"No converged trial with a valid final error for {METHOD_STYLES[method][0]}."
                )
            trial_errors.append(values)
    elif mean_error or mean_error_histogram:
        trial_errors = [
            np.array([np.mean([curve.samples[step] for step in shared_steps]) for curve in group])
            for group in by_method.values()
        ]

    style = {
        "font.family": "Liberation Sans",
        "font.size": 8,
        "axes.linewidth": 0.7,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        if mean_error:
            fig, (ax, detail) = plt.subplots(2, 1, sharex=True, figsize=(3.5, 3.85), layout="constrained")
        else:
            figsize = (4.65, 2.8) if mean_error_histogram else (3.5, 2.35)
            fig, ax = plt.subplots(figsize=figsize, layout="constrained")
        if mean_comparison:
            means = np.array([values.mean() for values in trial_errors])
            std = np.array([values.std(ddof=1) if len(values) > 1 else 0.0 for values in trial_errors])
            positions = np.arange(len(means))
            colors = [color for _, color, _ in METHOD_STYLES.values()]
            names = [name.replace(" (", "\n(") for name, _, _ in METHOD_STYLES.values()]
            bars = ax.bar(
                positions,
                means,
                yerr=std,
                width=0.62,
                color=colors,
                alpha=0.72,
                error_kw={"ecolor": "#222222", "capsize": 3, "elinewidth": 0.8, "capthick": 0.8},
            )
            ax.bar_label(bars, fmt="%.2f", padding=4)
            ax.set_ylim(0, max(1.0, 1.18 * float(np.max(means + std))))
            if mean_error_bars:
                ax.set_xticks(positions, names)
                ax.set_xlim(-0.55, len(positions) - 0.45)
                ax.set_ylabel("Mean RMSE at convergence (px)")

        if mean_error:
            for position, values, mean, spread, color in zip(
                positions, trial_errors, means, std, colors, strict=True
            ):
                offsets = np.linspace(0.10, 0.29, len(values))
                detail.scatter(position + offsets, values, s=10, color=color, alpha=0.55, linewidths=0)
                detail.errorbar(
                    position,
                    mean,
                    yerr=spread,
                    fmt="D",
                    markersize=4,
                    color=color,
                    ecolor="#222222",
                    capsize=3,
                    elinewidth=0.8,
                    capthick=0.8,
                    zorder=3,
                )
            lower = min(float(np.min(means - std)), min(float(values.min()) for values in trial_errors))
            upper = max(float(np.max(means + std)), max(float(values.max()) for values in trial_errors))
            margin = max(0.1, 0.10 * (upper - lower))
            detail.set_xticks(positions, names)
            detail.set_xlim(-0.55, len(positions) - 0.45)
            detail.set_ylim(lower - margin, upper + margin)
            detail.yaxis.set_major_locator(MaxNLocator(nbins=5))
            detail.set_title("(b) Expanded scale", loc="left", fontsize=8)
            ax.tick_params(axis="x", bottom=False)
            ax.set_title("(a) Full scale", loc="left", fontsize=8)
            fig.supylabel("Mean corner RMSE (px)", fontsize=8)
        elif distribution:
            step = shared_steps[-1]
            if mean_error_histogram:
                values = trial_errors
                bin_width = 0.25
                ax.set_xlabel("Mean corner RMSE per trial (px)")
                ax.set_title(
                    f"Shared steps {shared_steps[0]}–{step} · {bin_width:g} px bins", loc="left", fontsize=8
                )
            else:
                values = [[curve.samples[step] for curve in group] for group in by_method.values()]
                bin_width = 1.0
                ax.set_xlabel(f"Corner RMSE at step {step} (px)")

            # Use common bins and give each trial one count.
            lower = math.floor(min(map(min, values)) / bin_width)
            upper = math.floor(max(map(max, values)) / bin_width) + 1
            edges = np.arange(lower, upper + 1) * bin_width
            counts, _, _ = ax.hist(
                values,
                bins=edges,
                color=[color for _, color, _ in METHOD_STYLES.values()],
                label=[f"{name} (n = {len(by_method[key])})" for key, (name, _, _) in METHOD_STYLES.items()],
                rwidth=0.90,
                edgecolor="white",
                linewidth=0.3,
            )
            ax.set_ylabel("Trial count")
            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylim(bottom=0)
            if mean_error_histogram:
                tick_stride = max(1, math.ceil((len(edges) - 1) / 8))
                ax.set_xticks(edges[::tick_stride])
                ax.set_ylim(top=float(np.max(counts)) * 1.55)
        elif not mean_comparison:
            for method, (name, color, line_style) in METHOD_STYLES.items():
                points = [[curve.samples[step] for step in shared_steps] for curve in by_method[method]]
                low, median, high = np.percentile(points, [25, 50, 75], axis=0)
                ax.fill_between(shared_steps, low, high, color=color, alpha=0.16, linewidth=0)
                ax.plot(
                    shared_steps,
                    median,
                    color=color,
                    linestyle=line_style,
                    lw=1.3,
                    label=f"{name} (n = {len(points)})",
                )
            ax.set_xlabel("Visual servo step")
            ax.set_ylabel("Corner RMSE (px)")
            ax.set_xlim(shared_steps[0], shared_steps[-1])
        if not mean_comparison and not mean_error_histogram:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=8 if histogram else 6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=distribution))
        for panel in fig.axes:
            panel.spines[["top", "right"]].set_visible(False)
        if not mean_comparison:
            ax.legend(loc="upper right", frameon=False, fontsize=7, handlelength=2.5)
        for output in outputs:
            fig.savefig(output, dpi=600, facecolor="white")
        plt.close(fig)
    if mean_error_bars:
        print(f"{sum(map(len, trial_errors))} converged trials compared at their final observation")
    else:
        compared_steps = str(shared_steps[-1]) if histogram else f"{shared_steps[0]}–{shared_steps[-1]}"
        print(f"{len(curves)} trials compared at visual servo step(s) {compared_steps}")


def main() -> None:
    """Parse input and output paths for standalone plotting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Directory containing trial summaries and traces")
    plot_kind = parser.add_mutually_exclusive_group()
    plot_kind.add_argument(
        "--histogram",
        action="store_true",
        help="Plot errors at the last visual servo step shared by all trials",
    )
    plot_kind.add_argument(
        "--mean-error",
        action="store_true",
        help="Plot mean errors over shared steps, with trial-level SD and an expanded view",
    )
    plot_kind.add_argument(
        "--mean-error-bars",
        action="store_true",
        help="Plot mean final error at convergence as a single panel, with trial-level SD",
    )
    plot_kind.add_argument(
        "--mean-error-histogram",
        action="store_true",
        help="Plot the distribution of per-trial mean errors over shared steps",
    )
    parser.add_argument("--output", type=Path, help="Output figure path. Defaults to PDF and PNG in runs.")
    args = parser.parse_args()
    stem = "paper_error_vs_steps"
    if args.histogram:
        stem = "paper_error_histogram"
    elif args.mean_error or args.mean_error_bars:
        stem = "paper_mean_error"
    elif args.mean_error_histogram:
        stem = "paper_mean_error_histogram"
    outputs = [args.output] if args.output else [args.runs / f"{stem}.{ext}" for ext in ("pdf", "png")]
    plot_trials(
        args.runs,
        outputs,
        histogram=args.histogram,
        mean_error=args.mean_error,
        mean_error_bars=args.mean_error_bars,
        mean_error_histogram=args.mean_error_histogram,
    )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
