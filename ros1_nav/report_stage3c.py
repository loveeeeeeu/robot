"""Aggregate the Gazebo pilots without scoring rule-only trials as LLM/cache successes."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .judge_oncoming import score
else:
    from judge_oncoming import score


def readlog(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def goal_tail(path):
    """Trace span after first entry within 10 cm of the common (4,0) goal.

    Includes the final cancellation samples. This is not time spent at the door.
    """
    if not path.exists():
        return None
    first=last=None
    with path.open(encoding="utf-8") as stream:
        for p in csv.DictReader(stream):
            last=float(p["mono"])
            if first is None and (float(p["x"])-4.)**2+float(p["y"])**2<=.1**2:
                first=last
    return last-first if first is not None else None


def summarize(folder, mode, host):
    r = json.loads((folder/"stage2b_result.json").read_text(encoding="utf-8"))
    logs = readlog(folder/"client.jsonl")
    controls = [e for e in logs if e["event"]=="control"][:r["client_event_counts"]["control"]]
    ids = {(e["episode_id"],e["epoch_id"]) for e in controls}
    if len(ids)!=1:
        raise ValueError("one episode/epoch required for these pilot metrics")
    service = [e for e in host if (e.get("episode_id"),e.get("epoch_id")) in ids]
    decisions = [e for e in service if e["event"]=="decision"]
    observations = [e for e in service if e["event"]=="observation"]
    sampled = [e for e in logs if e["mono"]<=controls[-1]["mono"]]
    launched = {e["request_seq"]:e["sent_mono_ts"] for e in sampled if e["event"]=="request"}
    accepted_ms = [(e["mono"]-launched[e["request_seq"]])*1000 for e in sampled
                   if e["event"]=="adopted" and e["request_seq"] in launched]
    dynamic_frames = [e for e in sampled if e["event"]=="pilot_rgbd"]
    projection_errors = [e for e in sampled if e["event"]=="projection_rejected"]
    cache_hits = sum(e.get("source")=="cache" for e in decisions)
    local = mode in ("oncoming","crossing","door")
    metrics = score(folder,r,logs,mode) if local else {}
    if local and not r.get("maneuvers") and (metrics["passed"] and not r["failures"])!=r["passed"]:
        raise ValueError("inconsistent dynamic verdict: "+str(folder))
    nearest = metrics.get("min_dist_m",r.get("min_center_to_person_m"))
    if metrics.get("min_actor_m") is not None and nearest is not None:
        nearest = min(nearest,metrics["min_actor_m"])
    outcome = r["outcome"]
    success = outcome=={"photo_wall":"social_hold","gesture":"gesture_hold"}.get(mode,"goal_reached")
    compliance = "unknown"
    if mode.startswith("photo_"):
        photo = r.get("photo_evaluation",{})
        nearest = photo.get("min_person_center_m")
        compliance = photo.get("social_compliance","unknown")
        if mode=="photo_wall" and r["passed"] and success:
            compliance = "compliant"
    if (local or mode=="gesture") and r["passed"]:
        compliance = "compliant"
    if ((nearest is not None and nearest<.65) or metrics.get("cut_in") or
            metrics.get("door_overlap") or metrics.get("freeze_s",0)>=3):
        compliance = "violation"
    ts = np.array([c["mono"] for c in controls])
    v = np.array([c["v"] for c in controls])
    braking = np.diff(v)/np.maximum(np.diff(ts),.001)<-.8
    brakes = int(np.sum(braking & ~np.r_[False,braking[:-1]])) if len(braking) else 0
    def mean_ms(events,key):
        return round(float(np.mean([e[key] for e in events]))*(1000 if key=="server_elapsed_s" else 1),3) if events else None
    row = dict(batch=folder.parent.name,folder=folder.parent.name+"/"+folder.name,episode_id=controls[0]["episode_id"],
               scenario=mode,policy=("A1_KF_A2" if "maneuvers" in r else
                                     "A1_KF_rule" if local else "read_only_A1_A2"),
               outcome=outcome,task_success=success,passed=r["passed"],social_compliance=compliance,
               elapsed_s=r["elapsed_s"],control_p95_ms=r.get("control_p95_ms"),
               trace_after_first_goal_10cm_s=goal_tail(folder/"world_trace.csv"),
               min_person_m=nearest,distance_ok=nearest>=.65 if nearest is not None else None,
               command_deceleration_events=brakes,door_freeze_s=metrics.get("freeze_s"),
               photo_reason=r.get("photo_evaluation",{}).get("reason"),
               photo_clearance_m=next((e["clearance_m"] for e in logs if e["event"]=="photo_blocked"
                                       and "clearance_m" in e),None),
               roles_matched=r.get("roles_match_world"),gesture_evidence=r.get("gesture_evidence"),
               requests=r["client_event_counts"].get("request",0),
               mean_accepted_rtt_ms=round(float(np.mean(accepted_ms)),3) if accepted_ms else None,
               first_accepted_rtt_ms=round(accepted_ms[0],3) if accepted_ms else None,
               late_geometry=sum(e.get("reason")=="frame_stale" for e in projection_errors),
               pilot_rgbd_localized=sum(e.get("xy") is not None for e in dynamic_frames),
               pilot_multiple_boxes=sum(e.get("count",0)>1 for e in dynamic_frames),
               pilot_mixed_depth=sum(e["event"]=="pilot_observation_error" and
                                     e.get("reason")=="mixed depth patch" for e in sampled),
               pilot_ambiguous_frames=sum(e["event"]=="pilot_ambiguity" for e in sampled),
               service_busy=r["drop_reasons"].get("server_busy",0),
               service_errors=sum(e["event"]=="error" for e in service),
               adopted_decisions=r["client_event_counts"].get("adopted",0),
               projection_stale_ticks=sum(c["substate"]=="social_projection_stale" for c in controls),
               crawl_ticks=sum(c["substate"]=="REFRESH_PROBE" for c in controls),
               control_ticks=len(controls),observation_frames=len(observations),
               mean_observe_ms=mean_ms(observations,"perception_ms"),decision_records=len(decisions),
               mean_server_ms=mean_ms(decisions,"server_elapsed_s"),
               mean_a2_ms=mean_ms(decisions,"a2_ms"),
               completed_vlm_decisions=sum(e.get("source")=="qwen_vl" for e in decisions),
               cache_hits=cache_hits,cache_rate=cache_hits/len(decisions) if decisions else None,
               promotions=None,feedback_enabled=False)
    row.update({k:v for k,v in metrics.items() if k!="passed"})
    return row


def group_results(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["batch"],row["scenario"]].append(row)
    for (batch,scenario),runs in groups.items():
        n = len(runs)
        def values(key):
            return [r[key] for r in runs if r.get(key) is not None]
        distances = values("min_person_m")
        elapsed = [r["elapsed_s"] for r in runs if r["task_success"] and r.get("elapsed_s") is not None]
        count = sum(values("decision_records"))
        judged = sum(r["social_compliance"] in ("compliant","violation") for r in runs)
        compliant = sum(r["social_compliance"]=="compliant" for r in runs)
        yield dict(batch=batch,scenario=scenario,n=n,accepted=sum(values("passed")),
                   SR=sum(values("task_success"))/n,SCR_all=compliant/n,
                   SCR_judged=compliant/judged if judged else None,unjudged=n-judged,
                   distance_count=len(distances),distance_pass_rate_all=sum(values("distance_ok"))/n,
                   mean_min_m=np.mean(distances) if distances else None,
                   worst_min_m=min(distances,default=None),
                   mean_success_s=np.mean(elapsed) if elapsed else None,
                   mean_elapsed_s=np.mean(values("elapsed_s")) if values("elapsed_s") else None,
                   command_deceleration_events=sum(values("command_deceleration_events")),
                   freeze_episodes=sum(t>=3 for t in values("door_freeze_s")) if values("door_freeze_s") else None,
                   completed_vlm_decisions=sum(values("completed_vlm_decisions")),
                   decision_records=count,cache_rate=sum(values("cache_hits"))/count if count else None,
                   mean_server_ms=sum(r["mean_server_ms"]*r["decision_records"] for r in runs
                                      if r.get("decision_records"))/count if count else None)


def write_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host",type=Path,required=True,action="append")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--summary",type=Path)
    parser.add_argument("batches",type=Path,nargs="+")
    args = parser.parse_args()
    host = [e for path in dict.fromkeys(p.resolve() for p in args.host) for e in readlog(path)]
    rows = []
    for batch in args.batches:
        with (batch/"metrics.csv").open(encoding="utf-8-sig") as f:
            for item in csv.DictReader(f):
                folder = batch/item["run"]
                if item["outcome"]=="not_started":
                    print("Excluded unstarted case:",batch,item["scenario"],item.get("reason"))
                    continue
                if not (folder/"stage2b_result.json").exists():
                    rows.append(dict(batch=batch.name,folder=str(folder),scenario=item["scenario"],outcome="harness_error",
                                     passed=False,task_success=False,social_compliance="unknown"))
                    continue
                row = summarize(folder,item["scenario"],host)
                row["passed"] = row["passed"] and item["passed"]=="True"
                row["speed_m_s"]=item["speed_m_s"]
                rows.append(row)
    ids = [r["episode_id"] for r in rows if "episode_id" in r]
    if len(set(ids))!=len(ids):
        raise ValueError("same episode counted more than once")
    write_csv(args.out,rows)
    if args.summary:
        write_csv(args.summary,list(group_results(rows)))
    print("Episodes:",len(rows),"passed:",sum(r["passed"] for r in rows))


if __name__=="__main__":
    main()
