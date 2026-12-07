"""Compare saved Gazebo braking experiments and visualize wheel/body divergence."""
import argparse
import collections
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--baseline", required=True)
parser.add_argument("--candidate", required=True)
parser.add_argument("--friction", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
sources = {"Original, mu=0.1": Path(args.baseline), "Candidate plugin, mu=0.1": Path(args.candidate),
           "Original, mu=0.8": Path(args.friction)}
summary, records = {}, {}
for label, path in sources.items():
    data = json.loads((path / "braking_cases.json").read_text(encoding="utf-8"))["cases"]
    records[label] = data
    groups = collections.defaultdict(list)
    for row in data:
        groups[row["case"].rsplit("_", 1)[0]].append(row["stable_odom_start_s"])
    summary[label] = {}
    for name, values in groups.items():
        measured = [v for v in values if v is not None]
        summary[label][name] = {"n": len(values), "not_stopped": len(values) - len(measured),
                                "over_0_5s": sum(v > .5 for v in measured),
                                "median_s": statistics.median(measured) if measured else None,
                                "max_s": max(measured) if measured else None}

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
for group_index, group in enumerate(("straight", "curve_right", "curve_left")):
    for index, (label, data) in enumerate(records.items()):
        values = [x["stable_odom_start_s"] for x in data if x["case"].startswith(group + "_")]
        axes[0].scatter([group_index + (index - 1) * .23] * len(values), values, s=24, color=colors[index],
                        alpha=.7, label=label if group_index == 0 else None)
axes[0].axhline(.5, color="red", linestyle="--", label="0.5 s target")
axes[0].set_xticks(range(3), ["Straight", "Right turn", "Left turn"])
axes[0].set_ylabel("Start of sustained stop window (s)")
axes[0].set_title("Repeated watchdog input cut")
axes[0].grid(alpha=.2)
axes[0].legend(fontsize=8)

baseline = sources["Original, mu=0.1"]
worst = max(records["Original, mu=0.1"], key=lambda x: x["stable_odom_start_s"] or -1)
cut = worst["input_cut_mono"]
with (baseline / "braking_trace.csv").open(encoding="utf-8", newline="") as stream:
    rows = [r for r in csv.DictReader(stream) if r["case"] == worst["case"] and 0 <= float(r["mono"]) - cut <= 1.2]
odom = [r for r in rows if r["source"] == "odom"]
cmd = [r for r in rows if r["source"] == "cmd"]
joints = [r for r in rows if r["source"] == "joint" and r["left"] and r["right"] and r["stamp"]]
axes[1].plot([float(r["mono"]) - cut for r in odom], [float(r["w"]) for r in odom], label="Body yaw rate from world odometry")
axes[1].plot([float(r["mono"]) - cut for r in cmd], [float(r["w"]) for r in cmd], label="Final angular command", alpha=.8)
wheel_t, wheel_w = [], []
for a, b in zip(joints, joints[1:]):
    dt = float(b["stamp"]) - float(a["stamp"])
    if 0 < dt < .2:
        left = (float(b["left"]) - float(a["left"])) * .033 / dt
        right = (float(b["right"]) - float(a["right"])) * .033 / dt
        wheel_t.append(float(b["mono"]) - cut)
        wheel_w.append((right - left) / .16)
axes[1].plot(wheel_t, wheel_w, label="Yaw implied by wheel rotation", alpha=.8)
axes[1].axhline(0, color="black", linewidth=.5)
axes[1].set_xlabel("Time since arbiter input stopped (s)")
axes[1].set_ylabel("Angular speed (rad/s)")
axes[1].set_title("Original worst case: " + worst["case"])
axes[1].grid(alpha=.2)
axes[1].legend(fontsize=8)
fig.suptitle("Gazebo-only exploratory measurements; friction is not calibrated to hardware")
fig.tight_layout()
out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "braking_comparison.png", dpi=160)
(out / "braking_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False))
