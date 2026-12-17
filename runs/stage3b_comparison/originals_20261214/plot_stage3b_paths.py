"""Plot controlled Gazebo photo trials without treating simulated roles as perception."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def load(folder):
    folder = Path(folder)
    with (folder / "path_trace.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with (folder / "path_result.json").open(encoding="utf-8") as f:
        result = json.load(f)
    if not rows:
        raise ValueError("empty trajectory")
    start = float(rows[0]["mono"])
    return result, {key: [float(row[key]) for row in rows] for key in ("x", "y", "mono", "odom_v")}, start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pure", required=True)
    parser.add_argument("--slow", required=True)
    parser.add_argument("--photo", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    trials = [(args.pure, "DWA (watchdog only)", "#486c9c"),
              (args.slow, "DWA + speed cap", "#df9230"),
              (args.photo, "DWA + photo zone (oracle)", "#18845b")]
    fig, (ax, speed) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [1.25, 1]})
    for folder, label, color in trials:
        result, data, start = load(folder)
        status = result["outcome"].replace("_", " ")
        ax.plot(data["x"], data["y"], color=color, lw=2, label=f"{label}: {status}")
        speed.plot([t-start for t in data["mono"]], data["odom_v"], color=color, lw=1, label=label)
    for x, y, label in ((1.5, -.5, "Photographer"), (1.5, .2, "Subject")):
        ax.add_patch(Circle((x, y), .20, color="#60435f", alpha=.8))
        ax.annotate(label, (x, y), xytext=(8, 8), textcoords="offset points", fontsize=9)
    ax.plot([1.5, 1.5], [-.5, .2], color="#bb3c38", lw=4, alpha=.65, label="Photo line (oracle roles)")
    ax.axhline(1.75, color="#555", lw=2)
    ax.axhline(-1.75, color="#555", lw=2)
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Controlled Gazebo trials — same photo scene; roles supplied as ground truth")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=.2)
    ax.legend(loc="upper right", fontsize=8)
    speed.set(xlabel="Elapsed wall time (s)", ylabel="Measured linear speed (m/s)")
    speed.grid(alpha=.25)
    speed.legend(fontsize=8)
    fig.text(.5, .01, "Separate runs; no real A1/VLM role inference. DWA-only bypasses the arbiter; all use the watchdog.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, 1))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    fig.savefig(output, dpi=170)


if __name__ == "__main__":
    main()
