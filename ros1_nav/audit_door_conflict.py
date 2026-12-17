"""Audit an isolated progress-triggered study from immutable episode evidence."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from .audit_agent_study import audit
from .report_stage3c import readlog,write_csv
from .door_policy import NOMINAL, HALF_ZONE, WAIT, trusted


def readcsv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def audit_timing(folder):
    world=readcsv(folder/"world_trace.csv")
    actor=readcsv(folder/"actor_trace.csv")
    events=readlog(folder/"client.jsonl")
    if not world or len(world)!=len(actor):
        raise ValueError("unmatched world evidence")
    controls=[e for e in events if e["event"]=="control"]
    robot=[(float(w["mono"]),float(w["x"])) for w in world]
    requests=[e for e in events if e["event"]=="request"]
    adopted=[e for e in events if e["event"]=="adopted"]
    if len(adopted)>1:
        raise ValueError("expected a single encounter")
    inside=[i for i,r in enumerate(world) if abs(float(r["person_x"])-1.95)<HALF_ZONE]
    dt=[1000*(b["mono"]-a["mono"]) for a,b in zip(controls,controls[1:])]
    ambiguity=[e for e in events if e["event"]=="pilot_ambiguity" and e.get("action")=="abort"]
    result=dict(trigger_x_m=robot[0][1],actor_start_x_m=float(actor[0]["actor_x"]),
                ambiguous_frame=ambiguity[0]["frame_id"] if ambiguity else None,
                requests_sent=len(requests),n_adopted=len(adopted),
                control_max_ms=max(dt) if dt else None,
                ticks_over_60ms=sum(t>60 for t in dt))
    reviews=[e for e in events if e["event"]=="door_edge_review"]
    releases=[e for e in events if e["event"]=="pilot_passed" and e.get("release_reason")]
    result.update(edge_pairs=sum(e["raw_count"]==2 for e in reviews),
                  weak_stop_rechecks=sum(e["event"]=="door_weak_stop_recheck" for e in events),
                  edge_depth_conflicts=sum(e["evidence"]=="depth_conflict" for e in reviews),
                  duplicate_frames=sum(e["evidence"]=="duplicate" for e in reviews),
                  edge_resolved=sum(e["guard"]=="normal" for e in reviews))
    if releases:
        e=releases[0]
        if (len(releases)!=1 or adopted or e["last_scan"]-e["first_scan"]<.5
                or e["first_frame"]>=e["frame_sim_ts"]):
            raise ValueError("unproven missed-window recovery")
        scans=[s for s in events if s["event"]=="door_scan" and e["first_scan"]<=s["sim"]<=e["last_scan"]]
        frames=[v for v in events if v["event"]=="pilot_rgbd" and
                e["first_frame"]<=v["frame_sim_ts"]<=e["frame_sim_ts"]]
        if (not scans or scans[0]["sim"]!=e["first_scan"] or scans[-1]["sim"]!=e["last_scan"]
                or any(b["sim"]-a["sim"]>.35 for a,b in zip(scans,scans[1:]))
                or any(not (s["unique"] and s["lane_clear"]) for s in scans)
                or len(frames)<2 or frames[0]["frame_sim_ts"]!=e["first_frame"]
                or frames[-1]["frame_sim_ts"]!=e["frame_sim_ts"]
                or any(v["count"] or not v["empty_depth_ok"] for v in frames)):
            raise ValueError("missing sensor evidence for release")
        result.update(clear_images=len(frames),clear_scans=len(scans))
        result.update(release_reason=e["release_reason"],clear_scan_s=e["last_scan"]-e["first_scan"])
    if not requests:
        return result
    first=requests[0]
    t=first["mono"]
    tr=first["track"]
    ri,hi=tr["robot_interval_s"],tr["human_interval_s"]
    dt_overlap=min(ri[1],hi[1])-max(ri[0],hi[0])
    ends=[e for e in events if e["event"] in ("drop","adopted")
          and e["request_seq"]==first["request_seq"]]
    if len(ends)!=1:
        raise ValueError("missing or repeated request outcome")
    stop=ends[0]["mono"]
    def at(ts):
        return min(robot,key=lambda x:abs(x[0]-ts))
    t0,x0=at(t)
    t1,x1=at(stop)
    if max(abs(t0-t),abs(t1-stop))>.15:
        raise ValueError("missing request pose")
    tick=min(controls,key=lambda c:abs(c["mono"]-t))
    result.update(first_request_x_m=x0,first_response_x_m=x1,
                  distance_during_first_request_m=x1-x0,request_speed_m_s=tick["v"],
                  projection_pending=tick["substate"]=="PROJECTION_PENDING",
                  first_request_ms=(stop-t)*1000,robot_eta_s=tr["robot_eta_s"],
                  predicted_overlap_s=dt_overlap,visual_hits=tr["visual_hits"],
                  scan_hits=tr["scan_hits"],verified_track=trusted(tr))
    if not inside or not 0<inside[0]<=inside[-1]<len(world)-1:
        return result
    i,j=inside[0],inside[-1]
    enter=(robot[i-1][0]+robot[i][0])/2
    leave=(robot[j+1][0]+robot[j][0])/2
    # Counterfactual only: no robot is sent into the door to create a collision.
    # Compare nominal uninterrupted arrival with measured actor occupancy in sim time.
    sim=[float(p["sim"]) for p in actor]
    sim0=sim[min(range(len(robot)),key=lambda k:abs(robot[k][0]-t))]
    start=sim0+(1.95-HALF_ZONE-x0)/NOMINAL
    end=sim0+(1.95+HALF_ZONE-x0)/NOMINAL
    result.update(request_before_entry_s=enter-t,request_before_exit_s=leave-t,
                  nominal_overlap_s=min(end,(sim[j]+sim[j+1])/2)-max(start,(sim[i]+sim[i-1])/2))
    if not adopted:
        return result
    a=adopted[0]
    res=a["response"]
    result.update(lead_to_entry_s=enter-a["mono"],lead_to_exit_s=leave-a["mono"],
                  entry_lead_lower_s=robot[i-1][0]-a["mono"],
                  revalidated_after=a.get("revalidated_after"),
                  raw_clip_gate=res.get("raw_clip_gate"),memory_key=res["descriptor"],
                  accepted_cache_hit=res["source"]=="cache",
                  independent_wait=(a["proposed_action"]==a["executed_action"]==WAIT
                                    and not a.get("override_reason") and res["source"]=="qwen_vl"))
    if a.get("revalidated_after"):
        if not (a["proposed_action"]==WAIT and res["intent"]=="STOP"
                and a["frame_sim_ts"]<a["visual_stamp"]<=a["adopt_sim"]
                and a["adopt_sim"]-a["visual_stamp"]<.85
                and a["adopt_sim"]-a["scan_stamp"]<=.32
                and a["adopt_sim"]-a["frame_sim_ts"]<=5.5
                and a["mono"]-a["sent_mono_ts"]<=5.5
                and math.dist(a["adopt_pose"][:2],a["pose"][:2])<=.5):
            raise ValueError("revalidation evidence missing")
    return result


def review(root):
    rows=audit(root)
    observations={(e["episode_id"],str(e["frame_id"])):e for e in readlog(root/"service.jsonl")
                  if e["event"]=="observation"}
    for r in rows:
        folder=root/r["folder"]
        config=json.loads((folder/"config.json").read_text(encoding="utf-8"))
        if config.get("STAGE3C_DOOR_CONFLICT")!="true" or str(r["paired_seed"])!=r["sim_seed_applied"]:
            raise ValueError("unexpected fixture or seed")
        logs=[f for d in (folder/"ros_logs").iterdir() if d.name!="latest" and d.is_dir()
              for f in d.glob("roslaunch-*.log")]
        seed="'--seed', '"+r["sim_seed_applied"]+"'"
        if not any("gzserver" in line and seed in line for f in logs
                   for line in f.read_text(encoding="utf-8",errors="replace").splitlines()):
            raise ValueError("seed not confirmed in gzserver arguments")
        r["gzserver_seed_confirmed"]=True
        r.update(audit_timing(folder))
        if r["ambiguous_frame"]:
            obs=observations[(r["episode_id"],str(r["ambiguous_frame"]))]
            r.update(ambiguous_person_count=obs["person_count"],
                     ambiguous_confidences="|".join(str(p["confidence"]) for p in obs["persons"]))
        before=folder/"pre_trigger.csv"
        if before.exists():
            first=readcsv(before)
            r["start_x_m"]=float(first[0]["x"])
            r["pre_trigger_min_m"]=min(math.hypot(float(p["x"])-float(p["person_x"]),
                                        float(p["y"])-float(p["person_y"])) for p in first)
            if r["pre_trigger_min_m"]<r["min_human_dist"]:
                raise ValueError("unexpected minimum before actor activation")
        if r.get("accepted_cache_hit") and (r["vlm_calls"] or not r["geometry_verified"]
                                              or int(r["ep_idx"])==1):
            raise ValueError("inconsistent cache provenance")
        if r["variant"]=="no_memory" and (r["cache_hits"] or int(r["lessons_after"]) or int(r["cache_size"])):
            raise ValueError("control arm was not isolated")
        if r.get("lead_to_exit_s") is not None and abs(r["exit_lag_midpoint_s"]+r["lead_to_exit_s"])>.001:
            raise ValueError("exit time mismatch")
    write_csv(root/"door_review.csv",rows)
    for arm in ("full","no_memory"):
        group=[r for r in rows if r["variant"]==arm]
        def summary(k):
            vals=[r[k] for r in group if r.get(k) is not None]
            return [round(f(vals),3) for f in (min,statistics.median,max)] if vals else []
        print(arm,len(group),"arrived",sum(r["success"] for r in group),
              "accepted hits",sum(bool(r.get("accepted_cache_hit")) for r in group),
              {k:summary(k) for k in ("nominal_overlap_s","lead_to_entry_s","lead_to_exit_s",
                "control_p95_ms","min_human_dist","distance_during_first_request_m")})
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    review(parser.parse_args().root)
