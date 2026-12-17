"""Reconstruct action timing from raw Gazebo traces without overwriting run logs."""
import argparse
import csv
import json
from pathlib import Path
import statistics
from .agent_evaluation import evaluate
from .report_stage3c import write_csv,readlog


def audit(base,host=None):
    pilot=host is not None
    service=readlog(host or base/"service.jsonl")
    rows=[]
    with (base/("metrics.csv" if pilot else "episodes.csv")).open(encoding="utf-8-sig") as f:
        trials=list(csv.DictReader(f))
    for item in trials:
        folder=base/(item["run"] if pilot else item["folder"])
        scene=item["scenario"] if pilot else item["scene"]
        if not (folder/"stage2b_result.json").is_file():
            raise ValueError("missing result for "+str(folder))
        a=evaluate(folder,scene)
        events=readlog(folder/"client.jsonl")
        identity=next(e for e in events if e["event"]=="control")
        host_events=[e for e in service if e.get("episode_id")==identity["episode_id"]
                     and e.get("epoch_id")==identity["epoch_id"]]
        decisions=[e for e in host_events if e["event"]=="decision"]
        calls=[e for e in host_events if e["event"] in ("decision","error")]
        logs=[e["drop_reason"] for e in events if e["event"]=="drop"]
        lead=a.get("adoption_minus_last_inside_s")
        gap=a.get("exit_sampling_gap_s")
        policy_requested=a.get("proposed_action",a.get("maneuver"))
        env=json.loads((folder/"config.json").read_text(encoding="utf-8"))
        row=dict(item,**a)
        row.update(scene=scene,episode_id=identity["episode_id"],sim_seed_applied=env.get("STAGE3C_SEED"),
                   policy_adopted=bool(policy_requested),returned_actions="|".join(e.get("maneuver") or "" for e in decisions),
                   returned_margins="|".join(str(e.get("clip_margin")) for e in decisions),
                   dropped="|".join(logs),vlm_calls=sum(e.get("vlm_attempts",0) for e in calls),
                   cache_hits=sum(e["source"]=="cache" for e in decisions),
                   avg_decision_ms=statistics.mean(e["server_elapsed_s"]*1000 for e in decisions) if decisions else None,
                   exit_lag_midpoint_s=lead-.5*gap if lead is not None else None,
                   avg_clip_margin=statistics.mean(e["clip_margin"] for e in decisions) if decisions else None)
        if len({e["request_seq"] for e in calls})!=len(calls):
            raise ValueError("duplicate decision identity in "+str(folder))
        if policy_requested and not any(e["request_seq"]==a["request_seq"] and
                                        e.get("maneuver")==policy_requested for e in decisions):
            raise ValueError("unmatched adopted action in "+str(folder))
        rows.append(row)
    if len(set(r["episode_id"] for r in rows))!=len(rows):
        raise ValueError("duplicate episode")
    write_csv(base/"source_data.csv",rows)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--host",type=Path)
    opts=parser.parse_args()
    rows=audit(opts.folder,opts.host)
    print(len(rows),"episodes",sum(r["success"] for r in rows),"arrivals")
