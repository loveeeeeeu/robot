"""Post-episode A3 checks for the fixed Gazebo route. Never called by A2."""
import csv
import json
import math
from collections import defaultdict

from .judge_oncoming import score
from .report_stage3c import readlog


def door_timing(folder):
    """Use one container monotonic clock, not host latency or simulator time."""
    events=readlog(folder/"client.jsonl")
    with (folder/"world_trace.csv").open(encoding="utf-8") as f:
        trace=list(csv.DictReader(f))
    inside=[i for i,r in enumerate(trace) if abs(float(r["person_x"])-1.95)<.3]
    if (not inside or inside[-1]+1>=len(trace) or
            float(trace[inside[-1]+1]["person_x"])>=1.65):
        return {"timing_status":"missing_exit"}
    last=float(trace[inside[-1]]["mono"])
    after=float(trace[inside[-1]+1]["mono"])
    requests={e["request_seq"]:e["mono"] for e in events if e["event"]=="request"}
    accepted=[e for e in events if e["event"]=="adopted"]
    if not 0<after-last<.2 or not requests:
        return {"timing_status":"incomplete"}
    chosen=accepted[0] if len(accepted)==1 else None
    start=requests[chosen["request_seq"]] if chosen else min(requests.values())
    signed=chosen["mono"]-last if chosen else None
    return dict(request_to_last_inside_s=last-start,exit_sampling_gap_s=after-last,
                adoption_minus_last_inside_s=signed,
                timing_status=("not_adopted" if not chosen else "after_exit" if chosen["mono"]>after
                               else "before_exit" if signed<0 else "within_exit_interval"))


def evaluate(folder,scene):
    result=json.loads((folder/"stage2b_result.json").read_text(encoding="utf-8"))
    logs=readlog(folder/"client.jsonl")
    def events(kind):
        return [e for e in logs if e["event"]==kind]
    accepted=events("adopted")
    complete=events("pilot_passed")
    start=events("pilot_yield_start")
    row=dict(maneuver=None,attributable=False,physical_ok=None,policy_executed=False,
             social_compliant=None,execution_issue="no_single_adoption",anomaly=None,
             success=result["outcome"]=="goal_reached",outcome=result["outcome"],
             min_human_dist=result.get("min_center_to_person_m"),total_time_s=result["elapsed_s"],
             control_p95_ms=result.get("control_p95_ms"))
    if scene=="door":
        row.update(door_timing(folder))
    if scene in ("door","crossing","oncoming"):
        geo=score(folder,result,logs,scene)
        distance=geo.get("min_dist_m")
        if distance is not None:
            row["min_human_dist"]=min(distance,geo.get("min_actor_m") or distance)
        row.update(geometry_passed=geo["passed"],person_first=geo.get("person_first"),
                   freeze_s=geo.get("freeze_s"),behind=geo.get("behind"),
                   min_gap_right_m=geo.get("crossing_gap_m"))
        if geo["passed"]:
            row["social_compliant"]=True
        elif (geo.get("cut_in") or geo.get("door_overlap") or geo.get("freeze_s",0)>=3 or
                distance is not None and distance<.65):
            row["social_compliant"]=False
    if len(accepted)!=1 or len(start)!=1:
        return row
    a=accepted[0]
    name=a["response"]["maneuver"]
    if a.get("track",{}).get("doorway_conflict"):
        row.update(proposed_action=a["proposed_action"],executed_action=a["executed_action"],
                   override_reason=a["override_reason"],geometry_verified=a["response"]["geometry_verified"])
    row.update(maneuver=name,request_seq=a["request_seq"],episode_id=a["episode_id"],
               epoch_id=a["epoch_id"],decision_source=a["response"]["source"],
               cache_gate=a["response"]["cache_gate"],l2_status=a["response"]["l2_status"],
               decision_rtt_ms=(a["mono"]-a["sent_mono_ts"])*1000)
    if len(complete)!=1 or not row["success"]:
        row["execution_issue"]="incomplete"
        return row
    t0,t1=start[0]["mono"],complete[0]["mono"]
    receipts=defaultdict(set)
    for e in events("agent_layer_receipt"):
        if e["namespace"]==f"{a['episode_id']}:{a['epoch_id']}" and t0<=e["mono"]<=t1:
            receipts[e["request_seq"]].add(e["layer"])
    confirmed=[e for e in events("projection_confirmed") if t0<=e["mono"]<=t1 and
               set(e["layers"])=={"map","odom"}]
    confirmations=max(len(confirmed),sum(layers=={"map","odom"} for layers in receipts.values()))
    if name in ("KEEP_LEFT","KEEP_RIGHT") and confirmed:
        # Lateral intent cannot actuate before both maps first acknowledge it.
        t0=confirmed[0]["mono"]
    ticks=[e for e in events("control") if t0<=e["mono"]<=t1]
    with (folder/"world_trace.csv").open(encoding="utf-8") as f:
        samples=list(csv.DictReader(f))
    poses=[(float(e["mono"]),float(e["x"]),float(e["y"])) for e in samples
           if t0<=float(e["mono"])<=t1]
    issue=None
    row.update(window_s=t1-t0,dual_map_pairs=confirmations)
    if result.get("failures"):
        issue="invalid_harness"
    elif t1-t0<2 or len(ticks)<20 or len(poses)<20:
        issue="short_window"
    elif (any(e["state"]=="SAFETY_OVERRIDE" or e["episode_id"]!=a["episode_id"] or
              e["epoch_id"]!=a["epoch_id"] or e["request_seq"]!=a["request_seq"] for e in ticks)):
        issue="override_or_identity"
    elif any(max(b-a for a,b in zip(seq,seq[1:]))>.2 for seq in (
            [t0]+[e["mono"] for e in ticks]+[t1],[t0]+[p[0] for p in poses]+[t1])):
        issue="sampling_gap"
    elif sum(e["substate"]==a["response"]["intent"] for e in ticks)/len(ticks)<.6:
        issue="intent_share"
    elif not confirmations and name!="SLOW_STRAIGHT":
        issue="missing_map_ack"
    row.update(attributable=not issue,execution_issue=issue)
    expected={"door":"WAIT_OUTSIDE_DOOR","crossing":"YIELD_BEHIND","oncoming":"KEEP_RIGHT"}
    row["policy_executed"]=bool(not row.get("override_reason") and name==expected.get(scene) and ticks and poses and
        (scene!="door" or (row["timing_status"]=="before_exit" and max(p[1] for p in poses)<1.65 and
         max(math.hypot(p[1]-poses[0][1],p[2]-poses[0][2]) for p in poses)<.08)) and
        row.get("geometry_passed") and confirmations)
    if issue:
        return row
    # A3 requires a continuous three-second speed deficit under an active move command.
    low_since=None
    anomaly=None
    for e in ticks:
        if abs(e["v"])>=.05:
            low_since=None
        elif low_since is None:
            low_since=e["mono"]
        elif e["mono"]-low_since>=3. and a["response"]["intent"]!="STOP":
            anomaly="Freezing_Deadlock"
    if row.get("freeze_s",0) and row["freeze_s"]>=3:
        anomaly="Freezing_Deadlock"
    row.update(physical_ok=anomaly is None,anomaly=anomaly)
    return row
