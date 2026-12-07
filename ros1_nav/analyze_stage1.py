"""分析近目标转向反复和仿真障碍间距，不将几何代理当作碰撞传感器。"""
import argparse
import csv
import json
import math
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--pure", default="runs/stage1_pure_dwa/pure_trace.csv")
parser.add_argument("--manual", default="runs/stage1_final/trace.csv")
parser.add_argument("--output")
args = parser.parse_args()
pure = list(csv.DictReader(Path(args.pure).open(encoding="utf-8")))
manual = [r for r in csv.DictReader(Path(args.manual).open(encoding="utf-8"))
          if r["phase"] == "manual" and r["x"]]
if not pure or not manual:
    raise SystemExit("missing pure or manual data")
result = {}
for name, rows in (("pure", pure), ("manual", manual)):
    signs = []
    peak = 0.0
    human_dist, box_dist, wall_dist = [], [], []
    for row in rows:
        x, y, value = float(row["x"]), float(row["y"]), float(row["cmd_w"])
        human_dist.append(math.hypot(x - 1.5, y + 0.25))
        box_dist.append(math.hypot(max(abs(x - 2.0) - 0.225, 0.0), max(abs(y - 0.25) - 0.225, 0.0)))
        wall_dist.append(min(x + 1.0, 5.0 - x, 1.2 - abs(y)))
        if x <= 3.8:
            continue
        peak = max(peak, abs(value))
        if abs(value) <= 0.2:
            continue
        sign = 1 if value > 0 else -1
        if not signs or sign != signs[-1]:
            signs.append(sign)
    result[name] = {"near_goal_cmd_angular_peak_rad_s": peak,
                    "near_goal_turn_reversals_above_0_2_rad_s": max(0, len(signs) - 1),
                    "turn_sign_sequence": signs,
                    "minimum_odom_center_to_person_center_m": min(human_dist),
                    "minimum_odom_center_to_box_m": min(box_dist),
                    "minimum_odom_center_to_wall_m": min(wall_dist)}
result["note"] = "Odometry geometry proxy only, not contact detection or a safety guarantee; sign-change metric is exploratory."
encoded = json.dumps(result, indent=2)
if args.output:
    target = Path(args.output)
    if target.exists():
        raise SystemExit("refusing to overwrite analysis")
    target.write_text(encoded, encoding="utf-8")
print(encoded)
