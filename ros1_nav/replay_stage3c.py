"""Re-evaluate only the nested-box gate from stopped Gazebo logs, never a navigation score."""
import argparse
import csv
from pathlib import Path

if __package__:
    from .dynamic_track import StationaryRecheck
    from .report_stage3c import readlog, write_csv
else:
    from dynamic_track import StationaryRecheck
    from report_stage3c import readlog, write_csv


def replay(folder,host):
    records=readlog(folder/"client.jsonl")
    observations=[r for r in records if r["event"]=="pilot_rgbd"]
    first=next(i for i,r in enumerate(observations) if r["count"]>1)
    frames=observations[first:first+3]
    if len(frames)!=3:
        raise ValueError("missing follow-up frames")
    start,end=frames[0]["mono"]-.2,frames[-1]["mono"]
    ticks=[r for r in records if r["event"]=="control" and start<=r["mono"]<=end]
    with (folder/"world_trace.csv").open(encoding="utf-8") as stream:
        points=[(float(r["x"]),float(r["y"])) for r in csv.DictReader(stream)
                if start<=float(r["mono"])<=end]
    if (len(ticks)<10 or len(points)<10 or any(r["v"] or r["w"] for r in ticks)
            or max((x-points[0][0])**2+(y-points[0][1])**2 for x,y in points)>.01**2):
        raise ValueError("stationary precondition not confirmed")
    gate=StationaryRecheck()
    rows=[]
    for r in frames:
        (obs,)=[h for h in host if h["event"]=="observation" and all(
            h.get(k)==r[k] for k in ("episode_id","epoch_id","request_seq","frame_id","frame_sim_ts"))]
        if obs["clip_top1"]=="行人举手停止" or len(obs["persons"])!=r["count"]:
            raise ValueError("not a valid crossing ambiguity example")
        action=gate.check(obs["persons"],r["frame_sim_ts"],r["xy"] is not None,True)
        rows.append(dict(batch=folder.parent.name,episode_id=r["episode_id"],request_seq=r["request_seq"],
                         frame_sim_ts=r["frame_sim_ts"],boxes=r["count"],localized=r["xy"] is not None,
                         gate=action,stationary_samples=len(points),scope="offline_gate_only"))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("episodes",type=Path,nargs="+")
    args=parser.parse_args()
    log=readlog(args.host)
    groups=[replay(folder,log) for folder in args.episodes]
    write_csv(args.out,[r for group in groups for r in group])
    if any([r["gate"] for r in group]!=["wait","wait","normal"] for group in groups):
        raise SystemExit("gate replay failed")
