"""Compare matched full-system runs. Never count a recovery as an A2 decision."""
import argparse
import json
from pathlib import Path

from .agent_contract import MANEUVERS
from .audit_door_conflict import review
from .door_policy import WAIT,resolve
from .report_stage3c import readlog,write_csv


def collect(base,masked):
    service=readlog(base/"service.jsonl")
    previous=set()
    results=[]
    for i,r in enumerate(review(base),1):
        if (r["variant"]!="full" or int(r["ep_idx"])!=i or r["pre_mask"]!=str(masked)
                or r["memory_mode"]!=("reset" if i==1 else "retained")
                or r["miss_window_probe"]!="False"):
            raise ValueError("unexpected schedule or memory boundary")
        folder=base/r["folder"]
        events=readlog(folder/"client.jsonl")
        host=[e for e in service if e.get("episode_id")==r["episode_id"]]
        decisions=[e for e in host if e["event"]=="decision"]
        errors=[e for e in host if e["event"]=="error"]
        accepted=[e for e in events if e["event"]=="adopted"]
        for d in decisions:
            if d["door_pre_mask"]!=masked or d["track"]["allowed_actions"]!=[WAIT,"HOLD"]:
                raise ValueError("front/back gate mismatch")
            if d["source"]=="cache":
                if d["cache_entry_id"] not in previous or d["prompt_actions"] is not None:
                    raise ValueError("unverified cache provenance")
            elif (d["source"]!="qwen_vl" or d["model"]!="qwen3-vl-plus" or
                  d["prompt_actions"]!=([WAIT,"HOLD"] if masked else list(MANEUVERS))):
                raise ValueError("unexpected upstream model or action set")
        for a in accepted:
            if resolve(a["proposed_action"],a["track"]["allowed_actions"])!=(
                    a["executed_action"],a["override_reason"]):
                raise ValueError("post-check failed")
        state=json.loads((folder/"memory_after.json").read_text(encoding="utf-8"))
        previous={e["entry_id"] for e in state["cache"]["entries"]}
        if len(previous)!=int(r["cache_size"]) or len(state["l2_lessons"])!=int(r["lessons_after"]):
            raise ValueError("memory snapshot mismatch")
        r.update(group="masked" if masked else "unmasked",run=base.name,
                 model_calls_completed=sum(e["source"]=="qwen_vl" for e in decisions),
                 returned_outside_mask=sum(e["source"]=="qwen_vl" and
                                           e["maneuver"] not in e["track"]["allowed_actions"]
                                           for e in decisions),
                 prompt_sets="|".join(",".join(e["prompt_actions"]) for e in decisions
                                      if e["prompt_actions"]),
                 adopted_model_proposals=sum(e["response"]["source"]=="qwen_vl" for e in accepted),
                 api_errors="|".join(e.get("cause_class") or e["exception_class"] for e in errors),
                 gesture_frames=sum(e.get("clip_top1")=="行人举手停止" for e in host if e["event"]=="observation"),
                 proposed_infeasible=sum(e.get("override_reason")=="infeasible_proposal" for e in accepted),
                 candidate_count=sum(e["status"]=="CANDIDATE" for e in state["l2_lessons"]),
                 verified_count=sum(e["status"]=="VERIFIED" for e in state["l2_lessons"]))
        results.append(r)
    return results


def compare(normal,experiment,out):
    groups=collect(normal,True),collect(experiment,False)
    seeds=[[r["sim_seed_applied"] for r in rows] for rows in groups]
    if (seeds[0]!=seeds[1] or len(seeds[0])!=6 or len(set(seeds[0]))!=6
            or len({r["episode_id"] for rows in groups for r in rows})!=12):
        raise ValueError("expected six matching seeds with unique episodes")
    write_csv(out/"comparison.csv",groups[0]+groups[1])
    return groups


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("natural","unmasked","out"):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    compare(args.natural,args.unmasked,args.out)
