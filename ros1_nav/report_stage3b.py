"""Rebuild the December static-scene acceptance evidence from the original run directories."""
import csv
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1] / "runs"
OUT = ROOT / "stage3b_comparison"


def run(name):
    return ROOT / ("stage3b_" + name)


def read(name, file="stage2b_result.json"):
    return json.loads((run(name)/file).read_text(encoding="utf-8"))


def log(name, file="client.jsonl"):
    with (run(name)/file).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def correlate(name, service, wall=False):
    records = log(name)
    end = next(r for r in records if r["event"] == ("photo_blocked" if wall else "static_passage_complete"))
    start = next(r for r in records if r["event"] == "projection_request" and
                 (r["request_seq"] == end["request_seq"] if wall else r["decision_seq"] == end["decision_seq"]))
    key = dict(episode_id=start["episode_id"], epoch_id=start["epoch_id"], request_seq=start["decision_seq"])
    def matches(r):
        return all(r.get(k) == v for k,v in key.items())
    host = [r for r in log(service, "service.jsonl") if matches(r)]
    decision = next(r for r in host if r["event"] == "decision")
    execution = next((r for r in records if r["event"] == "exec_window_close" and matches(r)), {})
    feedback = next((r for r in host if r["event"] == "feedback"), {})
    result = read(name)
    return dict(run=name, service=service, **key, outcome=result["outcome"], elapsed_s=result["elapsed_s"],
                control_p95_ms=result["control_p95_ms"], min_center_m=result["min_center_to_person_m"],
                source=decision["source"], model=decision["model"], decision_s=decision["server_elapsed_s"],
                action=decision["direction"], projection=start["direction"], role_index=decision["photographer_index"],
                gate=decision["cache_gate"], reason=decision["reason"], cache=decision["cache_entry_id"],
                lesson=decision["l2_rule_id"], adopted_lesson=decision["l2_trial_applied"],
                trial=feedback.get("l2_trial"), anomaly=execution.get("anomaly_type"),
                attributable=execution.get("attributable"), completed=execution.get("completed"),
                physical_ok=execution.get("physical_ok"), social=execution.get("social_compliance"),
                min_front_laser_m=execution.get("min_front_laser_m"), wall_clearance_m=end.get("clearance_m"))


def main():
    OUT.mkdir(exist_ok=True)
    cases = [correlate("lesson02a","lesson02"), correlate("lesson03b","lesson03"),
             correlate("lesson03c","lesson03"), correlate("photo_auto05","photo_live02"),
             correlate("photo_auto_wall02","photo_live02",True)]
    a,b,c,p,w = cases
    before = read("lesson02","after_a.json")
    after = read("lesson03","after_b.json")
    def status(snapshot):
        return next(x["status"] for x in snapshot["l2_lessons"] if x["rule_id"] == b["lesson"])
    checks = {
        "alignment_stress_mock": read("goal_alignment03","goal_alignment_result.json")["passed"],
        "alignment_live": read("goal_real05")["passed"] and read("goal_real05")["static_alignment_turns"] > 0,
        "original_corridor_arrival_and_distance_only": read("static_scan02")["passed"],
        "delayed_refresh_mock": read("tracking_mock02","tracking_result.json")["passed"],
        "simulation_runs": all(read(t["run"])["passed"] for t in cases),
        "baseline_arrivals": all(read(n,"path_result.json")["outcome"] == "goal_reached"
                                 for n in ("photo_camera_pure01","photo_camera_slow01")),
        "candidate_created": a["anomaly"] == "Obstacle_Too_Close" and a["attributable"] and
                             status(before) == "CANDIDATE" and a["episode_id"] != b["episode_id"],
        "trial_verified": b["adopted_lesson"] and b["trial"] == "promoted" and status(after) == "VERIFIED",
        "cache_reused": c["source"] == "cache" and any(e["entry_id"] == c["cache"] and
                          e["action"]["direction"] == b["action"] == c["action"] for e in after["cache"]["entries"]),
        "crossings": all(t["completed"] and t["attributable"] and t["physical_ok"] and
                         t["social"] == "compliant" and t["min_center_m"] >= .65 for t in (b,c,p)),
        "role_and_hold": all(t["model"] == "qwen3-vl-plus" and t["projection"] == "PHOTO_BYPASS"
                             and read(t["run"])["roles_match_world"] for t in (p,w))
                         and w["outcome"] == "social_hold" and 0 < w["wall_clearance_m"] < .85,
    }
    with (OUT/"stage3b_trace.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(a))
        writer.writeheader()
        writer.writerows(cases)
    # Keep unsuccessful trials visible even when a later implementation passes.
    diagnostics = {}
    for name in ("real_refresh02","static_scan01","static_scan02","lesson02b","photo_auto01",
                 "photo_auto02","photo_auto04","photo_auto_wall01","goal_real01","goal_real02",
                 "goal_real03","goal_real04","goal_real05"):
        r = read(name)
        diagnostics[name] = {key:r[key] for key in ("outcome","elapsed_s","control_p95_ms",
                             "min_center_to_person_m","static_alignment_turns","skip_reasons",
                             "drop_reasons","laser_requests_at_static_turn","passed") if key in r}
    report = dict(scope="selected static Gazebo fixtures only", checks=checks, cases=cases,
                  historical_runs=diagnostics)
    (OUT/"stage3b_evidence.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(checks)
    if not all(checks.values()):
        raise SystemExit(1)
    if __package__:
        from .stage3b_figures import render_report
    else:
        from stage3b_figures import render_report
    render_report(OUT)


if __name__ == "__main__":
    main()
