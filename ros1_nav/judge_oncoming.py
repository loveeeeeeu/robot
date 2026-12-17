"""Post-hoc scoring only. Compares filtered positions against the Gazebo collision body."""
import csv
import json
from pathlib import Path
import numpy as np


def conflict_score(layout, sim, x, y, px, py, ax, ay, result, records):
    """Score the actual crossing in world coordinates rather than the requested side."""
    before = [r for r in records if r["event"]=="pilot_yield_start"]
    passed = [r for r in records if r["event"]=="pilot_passed"]
    positions = np.hypot(x-px,y-py)
    alignment = np.hypot(ax-px,ay-py)
    if not np.isfinite([sim,x,y,px,py,ax,ay]).all() or np.diff(sim).max()>.25:
        return dict(passed=False,reason="missing_world_samples")
    nearest = float(min(positions.min(),np.hypot(x-ax,y-ay).min()))
    metrics = dict(min_dist_m=nearest,actor_offset_p95_m=float(np.percentile(alignment,95)),
                   yield_observed=bool(before),release_observed=bool(passed))
    compliant = False
    if layout=="crossing":
        # Positive means cutting in front of a pedestrian moving towards -y.
        hits = np.flatnonzero((x[:-1]<px[:-1])&(x[1:]>=px[1:]))+1
        if len(hits) and py.max()>1.2 and py.min()<-.9:
            separation = py[hits]-y[hits]
            metrics["crossing_offset_m"] = float(separation.max())
            metrics["cut_in"] = bool(((separation>=0)&(separation<1.2)).any())
            metrics["behind"] = bool((separation<0).all())
            compliant = metrics["behind"]
    elif layout=="door":
        inside = np.abs(x-1.95)<.3
        human_inside = np.abs(px-1.95)<.3
        stopped = np.r_[False,np.abs(np.diff(x))<.0008]
        deadlock = 0.
        start = None
        for ts,blocked in zip(sim,inside & stopped & (np.abs(px-x)<1.2)):
            start = (ts if start is None else start) if blocked else None
            if start is not None:
                deadlock = max(deadlock,float(ts-start))
        metrics.update(freeze_s=deadlock,door_overlap=bool(np.any(inside&human_inside)))
        if inside.any() and human_inside.any():
            metrics["person_first"] = bool(sim[inside].min()>sim[human_inside].max())
            compliant = metrics["person_first"] and deadlock<3 and not metrics["door_overlap"]
    else:
        raise ValueError("unexpected layout")
    metrics["geometry_ok"] = bool(compliant and nearest>=.65 and metrics["actor_offset_p95_m"]<.06)
    metrics["passed"] = bool(metrics["geometry_ok"] and result["outcome"]=="goal_reached"
                             and before and passed)
    return metrics


def score(folder, result, records, layout="oncoming"):
    def columns(name, fields):
        with (folder/name).open() as f:
            rows = list(csv.DictReader(f))
        return [np.array([float(r[k]) if r[k] else np.nan for r in rows]) for k in fields]
    t,x,y,px,py = columns("world_trace.csv",("mono","x","y","person_x","person_y"))
    tm,sim,ax,ay = columns("actor_trace.csv",("mono","sim","actor_x","actor_y"))
    if len(t)<10 or not np.array_equal(t,tm) or np.any(np.diff(sim)<0):
        raise ValueError("unmatched or invalid ground truth")
    if layout!="oncoming":
        return conflict_score(layout,sim,x,y,px,py,ax,ay,result,records)
    def events(kind):
        return [e for e in records if e["event"]==kind]
    gap = px-x
    crossings = np.where((gap[:-1]>0)&(gap[1:]<=0))[0]
    if not len(crossings):
        return dict(passed=False,reason="no_crossing")
    j = int(crossings[0])+1
    start = np.where(px<px[0]-.03)[0]
    if not len(start) or start[0]>=j:
        return dict(passed=False,reason="target_did_not_approach")
    a,b = sim[start[0]],sim[j]
    tracks = [e for e in events("pilot_track") if a<=e["sim"]<=b]
    if len(tracks)<4:
        # Pure DWA has no tracker. Judge its trajectory from world samples alone.
        if not np.isfinite([x,y,px,py,ax,ay,sim]).all() or b<=a or np.diff(sim).max()>.25:
            return dict(passed=False,reason="missing_world_samples")
        nearest=float(min(np.hypot(x-px,y-py).min(),np.hypot(x-ax,y-ay).min()))
        aligned=np.percentile(np.hypot(ax-px,ay-py),95)<.06
        right=bool(((sim>=a)&(gap>.5)&(y<-.10)).any() and y[j]<-.10 and py[j]-y[j]>=.65)
        return dict(passed=False,reason="missing_track",min_dist_m=nearest,
                    geometry_ok=bool(right and nearest>=.65) if aligned else None,
                    crossing_gap_m=float(py[j]-y[j]))
    stamps = np.array([e["sim"] for e in tracks])
    pos = np.array([e["xy"] for e in tracks])
    err = np.hypot(pos[:,0]-np.interp(stamps,sim,px),pos[:,1]-np.interp(stamps,sim,py))
    detect = events("pilot_oncoming")
    side = np.where((sim>=a)&(gap>.5)&(y<-.10))[0]
    minimum = float(np.hypot(x-px,y-py).min())
    actor_min = float(np.hypot(x-ax,y-ay).min()) if np.isfinite([ax,ay]).all() else None
    dt = np.diff([e["mono"] for e in tracks])
    alignment = np.hypot(ax-px,ay-py)
    speed = float((px[start[0]]-px[j])/(b-a))
    metrics = dict(crossing_sim_s=float(b),crossing_robot_y_m=float(y[j]),
                   crossing_gap_m=float(py[j]-y[j]),min_dist_m=minimum,
                   min_actor_m=actor_min,first_right_lead_s=float(b-sim[side[0]]) if len(side) else None,
                   true_speed_m_s=speed,estimated_speed_m_s=float(-np.median([e["velocity"][0] for e in tracks])),
                   position_p95_m=float(np.percentile(err,95)),max_track_gap_s=float(np.diff(np.r_[a,stamps,b]).max()),
                   track_hz=float(1/np.mean(dt)),tracking_samples=len(tracks),
                   dual_map_confirmations=len(events("projection_confirmed")),
                   actor_offset_p95_m=float(np.percentile(alignment,95)) if np.isfinite(alignment).all() else None)
    metrics["passed"] = bool(result["outcome"]=="goal_reached" and detect and events("pilot_passed")
        and events("projection_confirmed") and events("pilot_rgbd") and minimum>=.65
        and actor_min is not None and actor_min>=.65 and metrics["actor_offset_p95_m"]<.06
        and len(side) and y[j]<-.10 and py[j]-y[j]>=.65 and .37<=speed<=.63
        and metrics["position_p95_m"]<=.20 and metrics["max_track_gap_s"]<=.4
        and abs(metrics["estimated_speed_m_s"]-speed)<=.15 and metrics["track_hz"]>=17
        and np.max(np.diff(sim[:j+1]))<.25)
    return metrics


if __name__=="__main__":
    import sys
    folder = Path(sys.argv[1])
    result = json.loads((folder/"stage2b_result.json").read_text(encoding="utf-8"))
    records = [json.loads(s) for s in (folder/"client.jsonl").read_text(encoding="utf-8").splitlines()]
    print(json.dumps(score(folder,result,records),indent=2))
