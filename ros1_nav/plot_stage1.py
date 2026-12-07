"""将阶段 1 验收轨迹及速度曲线保存为静态图，不修改原始日志。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

root = Path(__file__).resolve().parents[1] / "runs" / "stage1_validation"
rows = list(csv.DictReader((root / "trace.csv").open(encoding="utf-8")))
selected = {phase: [r for r in rows if r["phase"] == phase and r["x"] and r["y"]]
            for phase in ("baseline", "manual")}
if any(not values for values in selected.values()):
    raise SystemExit("missing baseline or manual samples")

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
axes[0].add_patch(Rectangle((1.775, 0.025), .45, .45, color="gray", label="Static box"))
axes[0].add_patch(Circle((1.50, -.25), .20, color="#e9a134", alpha=.7, label="Person collision body"))
for phase, color, title in (("baseline", "#2070b4", "DWA baseline"), ("manual", "#d35b34", "STOP + SLOW")):
    data = selected[phase]
    x = [float(r["x"]) for r in data]
    y = [float(r["y"]) for r in data]
    axes[0].plot(x, y, color=color, label=title)
    ax = axes[1] if phase == "baseline" else axes[2]
    start = float(data[0]["wall_monotonic"])
    times = [float(r["wall_monotonic"]) - start for r in data]
    for key, label, ls in (("nav_v", "DWA suggestion", ":"), ("cmd_v", "Arbitrated command", "-"), ("odom_v", "Measured odometry", "--")):
        vals = [float(r[key]) if r[key] else float("nan") for r in data]
        ax.plot(times, vals, linestyle=ls, linewidth=1.0, label=label)
    ax.set_title(title)
    ax.set_xlabel("Wall time since goal (s)")
    ax.set_ylabel("Linear velocity (m/s)")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
axes[0].axhline(1.2, color="black", linewidth=.7)
axes[0].axhline(-1.2, color="black", linewidth=.7)
axes[0].set_aspect("equal", adjustable="box")
axes[0].set_title("Simulated trajectories")
axes[0].set_xlabel("Odometry x (m)")
axes[0].set_ylabel("Odometry y (m)")
axes[0].legend(fontsize=7, loc="lower right")
fig.suptitle("Stage 1: static-person simulation; map/odom ideal alignment", fontsize=11)
target = root / "trajectory_velocity.png"
if target.exists():
    raise SystemExit("Refusing to overwrite existing figure")
fig.savefig(target, dpi=160)
print(target)
