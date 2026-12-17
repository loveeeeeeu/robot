"""Render observed door trials; no fitted or assumed learning trajectory."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
if __package__:
    from .stage3b_figures import Artwork,key,style,TEAL,ORANGE,INK,GREY
else:
    from stage3b_figures import Artwork,key,style,TEAL,ORANGE,INK,GREY


def draw(source,preview=False):
    with source.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    groups=[("full","Memory enabled",TEAL,"o","-"),("no_memory","Memory disabled",ORANGE,"s","--")]
    pairs={(r["variant"],int(r["ep_idx"])):r for r in rows}
    if len(rows)!=len(pairs) or any(r["scene"]!="door" for r in rows):
        raise ValueError("one door study per file")
    n=max(i for k,i in pairs)
    if not preview and (n not in (6,7,8) or any((g[0],i) not in pairs for g in groups for i in range(1,n+1))):
        raise ValueError("incomplete pairs")
    where=source.parent/("draft" if preview else "figure")
    where.mkdir(exist_ok=True)
    fig=Artwork(where/"door_comparison",104)
    x=np.arange(1,n+1)
    a=fig.panel("a",0,0,59,68,margins=(15,13,3,7))
    b=fig.panel("b",60,0,59,68,margins=(17,13,3,7))
    goal=fig.panel("c",120,0,60,68,margins=(16,13,3,7))
    for ax in (a,b,goal):
        style.clean_axes(ax)
        ax.set(xlabel="Episode",xticks=x,xlim=(.7,n+.3))
    a.set_ylabel("Decision latency (s)")
    b.set_ylabel("Adoption − door exit (s)")
    goal.set_ylabel("Time to goal (s)")
    b.axhline(0,color=INK,lw=.8)
    a.axhline(6,color=GREY,ls=":",lw=1.1)
    c=fig.panel("d",0,69,180,24,margins=(41,6,5,2))
    c.set(xticks=x,xlim=(.65,n+.35),yticks=[1,0],yticklabels=[g[1] for g in groups],ylim=(-.47,1.47))
    c.tick_params(axis="both",length=0,pad=4)
    c.set_xlabel("")
    c.spines[["left","bottom"]].set_visible(False)
    c.grid(False)
    handles=[]
    symbols={"KEEP_RIGHT":">","KEEP_LEFT":"<","WAIT_OUTSIDE_DOOR":"o",
             "SLOW_STRAIGHT":"^","YIELD_BEHIND":"D","":"x"}
    names={"KEEP_RIGHT":"Keep right","KEEP_LEFT":"Keep left","WAIT_OUTSIDE_DOOR":"Wait outside",
           "SLOW_STRAIGHT":"Slow ahead","YIELD_BEHIND":"Yield behind","":"Not adopted"}
    used=set()
    for j,(group,label,color,marker,line) in enumerate(groups):
        y1,y2,delta=[],[],[]
        c.axhline(1-j,color="#DCE2E6",linewidth=.75,zorder=0)
        for i in x:
            row=pairs.get((group,i))
            if not row:
                y1.append(np.nan)
                y2.append(np.nan)
                delta.append(np.nan)
                continue
            t=float(row["avg_decision_ms"] or "nan")/1000
            if row.get("maneuver"):
                y1.append(t)
            else:
                y1.append(np.nan)
                if math.isfinite(t):
                    a.plot(i,t,marker="x",mew=1.6,ms=7,color=color,ls="none",zorder=5)
            y2.append(float(row["total_time_s"]) if row["success"]=="True" else np.nan)
            delta.append(float(row.get("exit_lag_midpoint_s") or "nan"))
            token=row.get("maneuver","")
            c.plot(i,1-j,ls="none",marker=symbols[token],ms=7,color=color,mew=1.35)
            used.add(token)
        for ax,y in ((a,y1),(b,delta),(goal,y2)):
            ax.plot(x,y,color=color,ls=line,marker=marker,lw=1.35,ms=5.3,mew=1.05,
                    mfc="white" if j else color)
        handles.append(key(label,color,line,marker,filled=not j))
    a.set_ylim(0,max(7,math.ceil(a.get_ylim()[1])))
    b.set_ylim(min(-.1,b.get_ylim()[0]),max(.2,b.get_ylim()[1]))
    goal.set_ylim(0,5*math.ceil(goal.get_ylim()[1]/5))
    handles.append(key("6 s client limit",GREY,":"))
    handles += [key(names[k],INK,marker=symbols[k]) for k in symbols if k in used]
    fig.legend("methods",94,handles)
    fig.save()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    draw(args.source,args.preview)
