"""对比同场景纯 DWA 与手动 STOP/SLOW；输出静态科研检查图。"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

parser = argparse.ArgumentParser()
parser.add_argument("--pure", default="runs/stage1_pure_dwa/pure_trace.csv")
parser.add_argument("--manual", default="runs/stage1_final/trace.csv")
parser.add_argument("--output", default="runs/stage1_final/pure_vs_manual.png")
args = parser.parse_args()
pure = list(csv.DictReader(Path(args.pure).open(encoding="utf-8")))
manual = [r for r in csv.DictReader(Path(args.manual).open(encoding="utf-8"))
          if r["phase"] == "manual" and r["x"] and r["y"]]
if not pure or not manual:
    raise SystemExit("missing pure or manual data")
if Path(args.output).exists():
    raise SystemExit("refusing to overwrite existing figure")

fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
ax_map, ax_pure, ax_manual, ax_turn = axes.flat
ax_map.add_patch(Rectangle((1.775, .025), .45, .45, color="gray", label="Static box"))
ax_map.add_patch(Circle((1.50, -.25), .20, color="#e9a134", alpha=.7, label="Person collision"))
for data, title, color in ((pure, "Pure DWA", "#206bad"), (manual, "Manual STOP/SLOW", "#cc5635")):
    ax_map.plot([float(r["x"]) for r in data], [float(r["y"]) for r in data], label=title, color=color)
ax_map.axhline(1.2, color="black", linewidth=.7)
ax_map.axhline(-1.2, color="black", linewidth=.7)
ax_map.set_aspect("equal", adjustable="box")
ax_map.set(xlabel="Odometry x (m)", ylabel="Odometry y (m)", title="Simulated trajectories")
ax_map.legend(fontsize=8)

pure_t = [float(r["elapsed_wall_s"]) for r in pure]
manual_start = float(manual[0]["wall_monotonic"])
manual_t = [float(r["wall_monotonic"]) - manual_start for r in manual]
for ax, rows, times, title in ((ax_pure, pure, pure_t, "Pure DWA"), (ax_manual, manual, manual_t, "Manual STOP/SLOW")):
    for key, label, line in (("nav_v", "DWA suggestion", ":"), ("cmd_v", "Final command", "-"), ("odom_v", "Odometry", "--")):
        ax.plot(times, [float(r[key]) if r[key] else float("nan") for r in rows], line, linewidth=1, label=label)
    ax.set(xlabel="Elapsed wall time (s)", ylabel="Linear velocity (m/s)", title=title)
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
for key, label, line in (("nav_w", "DWA suggestion", ":"), ("cmd_w", "Final command", "-"), ("odom_w", "Odometry", "--")):
    ax_turn.plot(manual_t, [float(r[key]) if r[key] else float("nan") for r in manual], line, linewidth=1, label=label)
ax_turn.set(xlabel="Elapsed wall time (s)", ylabel="Angular velocity (rad/s)", title="Manual: angular velocity")
ax_turn.legend(fontsize=8)
ax_turn.grid(alpha=.2)
for ax in (ax_manual, ax_turn):
    for substate, color in (("STOP", "#eac0c0"), ("HOLD_STOP", "#eac0c0"), ("SLOW_DOWN", "#fff1b2")):
        spans = [t for t, r in zip(manual_t, manual) if r["substate"] == substate]
        if spans:
            ax.axvspan(min(spans), max(spans), color=color, alpha=.4)
fig.suptitle("Static-person simulation; ideal map/odom alignment; pure DWA has no independent safety arbiter", fontsize=10)
fig.savefig(args.output, dpi=160)
print(args.output)
