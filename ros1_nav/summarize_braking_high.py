"""Summarize the higher-speed simulation runs without treating missing stops as passes."""
import argparse
import collections
import csv
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--original", required=True)
parser.add_argument("--friction", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
summary = {}
for label, path in (("original_mu_0_1", args.original), ("experimental_mu_0_8", args.friction)):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    by_group = collections.defaultdict(list)
    for item in data["cases"]:
        by_group[item["case"].rsplit("_", 1)[0]].append(item)
    report = {}
    for group, items in by_group.items():
        values = [item["stable_odom_start_s"] for item in items]
        measured = [x for x in values if x is not None]
        report[group] = {"count": len(values), "over_0_5s_or_not_stopped": sum(x is None or x > .5 for x in values),
                         "not_stopped_in_2_2s": sum(x is None for x in values),
                         "max_measured_s": max(measured) if measured else None}
    summary[label] = {"profile": data["profile"], "target_v": data["target_v"],
                      "target_turn_w": data["target_turn_w"], "groups": report}
    # The sample not settled within 2.2 s is right-censored, not a zero or a pass.
    worst = next((item for item in data["cases"] if item["stable_odom_start_s"] is None), None)
    if worst:
        trace_path = Path(path).with_name("braking_trace.csv")
        cut = worst["input_cut_mono"]
        with trace_path.open(encoding="utf-8", newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["case"] == worst["case"]
                    and row["source"] == "odom" and cut <= float(row["mono"]) <= cut + 2.2]
        travel = sum((abs(float(a["v"])) + abs(float(b["v"]))) * .5 *
                     (float(b["mono"]) - float(a["mono"])) for a, b in zip(rows, rows[1:]))
        speed = data["target_v"]
        predicted = speed * .30 + speed * speed / (2 * .35)
        summary[label]["censored_example"] = {"case": worst["case"], "observed_abs_travel_lower_bound_m": travel,
            "configured_dynamic_allowance_m": predicted,
            "note": "Odometry integration only for first 2.2 s; allowance excludes fixed radius/margin and uses target speed, reaction=0.30 s, deceleration=0.35 m/s^2."}
Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
