"""Plot observed runs only. Preserve old, time-triggered studies separately."""
import argparse
from pathlib import Path
import math

import numpy as np
from .stage3b_figures import Artwork,key,style,TEAL,ORANGE,BLUE,INK,GREY,table,write_rows
from .report_stage3c import readlog


def trajectory(root):
    """Plot a named single pilot independent of the 12-run experiment."""
    rows=table(root/"door_review.csv")
    if len(rows)!=1 or rows[0]["task_success"]!="True":
        raise ValueError("expected one completed pilot")
    path=root/rows[0]["folder"]
    events=readlog(path/"client.jsonl")
    def one(name):
        (event,)=[e for e in events if e["event"]==name]
        return event
    start=one("request")["mono"]
    adopted=one("adopted")["mono"]-start
    resumed=one("pilot_passed")["mono"]-start
    world=table(path/"world_trace.csv")
    sim=table(path/"actor_trace.csv")
    time=np.array([float(w["mono"])-start for w in world])
    x=np.array([float(w["x"]) for w in world])
    h=np.array([float(w["person_x"]) for w in world])
    clock=np.array([float(w["sim"]) for w in sim])
    nominal=np.interp(0,time,x)+.22*(clock-np.interp(0,time,clock))
    nominal[(time<0)|(nominal>2.7)]=np.nan
    folder=root/"figure"
    folder.mkdir(exist_ok=True)
    end=math.ceil(time[-1])
    fig=Artwork(folder/"rolling_request",101)
    top=fig.panel("a",0,0,180,49,margins=(18,6,5,9))
    speed=fig.panel("b",0,50,180,40,margins=(18,12,5,6))
    for ax in (top,speed):
        style.clean_axes(ax)
        ax.set(xlim=(max(-1.5,time[0]),end),xticks=np.arange(0,end+.05,3))
        ax.axvspan(0,adopted,color="#E1EFF7",lw=0,zorder=-1)
        for t in (0,adopted,resumed):
            ax.axvline(t,color=GREY,ls=":",lw=.9)
    top.set(ylabel="Position, x (m)",ylim=(-1,5),yticks=[-1,0,1,2,3,4,5])
    top.tick_params(labelbottom=False)
    top.axhspan(1.65,2.25,color="#E5E7EA",lw=0,zorder=-2)
    top.text(end-.3,1.95,"Door zone",ha="right",va="center",fontsize=9)
    for t,label in [(0,"Request"),(adopted,"Wait adopted"),(resumed,"Released")]:
        top.text(t,5.25,label,fontsize=9,ha="center",va="bottom")
    top.plot(time,x,color=TEAL,lw=1.5)
    top.plot(time,h,color=ORANGE,lw=1.45)
    top.plot(time,nominal,color=GREY,lw=1.35,ls="--")
    top.plot([0,adopted],np.interp([0,adopted],time,x),color=TEAL,ls="none",marker="o",ms=5)
    ticks=[e for e in events if e["event"]=="control"]
    speed.plot([e["mono"]-start for e in ticks],[e["v"] for e in ticks],color=BLUE,lw=1.15)
    speed.set(ylim=(-.025,.255),yticks=[0,.1,.2],ylabel="Command (m/s)",
              xlabel="Time from decision request (s)")
    fig.legend("key",91,[key("Robot",TEAL,"-"),key("Pedestrian",ORANGE,"-"),
                         key("Nominal approach",GREY,"--"),key("Linear velocity",BLUE,"-")])
    fig.save()
    write_rows(folder/"trajectory.csv",[
        dict(t_s=t,x_m=r,person_x_m=p,nominal_x_m=n if np.isfinite(n) else None)
        for t,r,p,n in zip(time,x,h,nominal)])


def comparison(root,masks=False):
    rows=table(root/("comparison.csv" if masks else "door_review.csv"))
    groups=([("masked","Mask on",TEAL,"o","-"),("unmasked","Mask off",ORANGE,"s","--")]
            if masks else [("full","Memory enabled",TEAL,"o","-"),("no_memory","Memory disabled",ORANGE,"s","--")])
    data={(r["group" if masks else "variant"],int(r["ep_idx"])):r for r in rows}
    n=len(rows)//2
    if (len(data)!=len(rows) or n not in (6,7,8) or len(rows)!=2*n or
            any((arm,i) not in data for arm,*_ in groups for i in range(1,n+1))):
        raise ValueError("incomplete door pairs")
    for i in range(1,n+1):
        if len({data[arm,i]["sim_seed_applied"] for arm,*_ in groups})!=1:
            raise ValueError("unmatched pair")
    folder=root/"figure"
    folder.mkdir(exist_ok=True)
    fig=Artwork(folder/("door_masks" if masks else "door_comparison"),112)
    x=np.arange(1,n+1)
    a,b,c=[fig.panel(k,60*i,0,60,69,margins=(16,13,4,7)) for i,k in enumerate("abc")]
    for ax in (a,b,c):
        style.clean_axes(ax)
        ax.set(xlabel="Episode",xticks=x,xlim=(.65,n+.35))
    a.set_ylabel("Server latency (s)" if masks else "Decision latency (s)")
    b.set_ylabel("Adoption − door exit (s)")
    c.set_ylabel("Min. human distance (m)")
    b.axhline(0,color=GREY,lw=.9)
    c.axhline(.65,color=GREY,lw=1.1,ls=":")
    d=fig.panel("d",0,70,180,24,margins=(41,5,5,2))
    d.set(xticks=x,xlim=(.65,n+.35),yticks=[1,0],yticklabels=[g[1] for g in groups],ylim=(-.5,1.5))
    d.tick_params(axis="both",length=0,pad=4)
    d.spines[["left","bottom"]].set_visible(False)
    d.grid(False)
    handles=[]
    tokens=set()
    for j,(arm,label,color,marker,line) in enumerate(groups):
        group=[data[arm,i] for i in x]
        y=[[float(r[k] or "nan")/scale for r in group] for k,scale in
           [("avg_decision_ms",1000),("exit_lag_midpoint_s",1),("min_human_dist",1)]]
        for ax,values in zip((a,b,c),y):
            ax.plot(x,values,color=color,ls=line,marker=marker,lw=1.25,ms=5.3,mew=1.1,
                    mfc="white" if j else color)
        handles.append(key(label,color,line,marker,filled=not j))
        d.axhline(1-j,color="#DCE2E6",linewidth=.75,zorder=0)
        for i,r in zip(x,group):
            symbol=("P" if r.get("recovery_ok")=="True" else
                    "x" if not r.get("executed_action") else "^" if r["override_reason"] else
                    "D" if r["accepted_cache_hit"]=="True" else "o")
            tokens.add(symbol)
            d.plot(i,1-j,ls="none",marker=symbol,ms=6,color=color)
            if r["success"]!="True":
                d.plot(i,1-j,ls="none",marker="o",ms=10,mfc="none",mec=INK,mew=.9)
    a.set_ylim(0,max(1,math.ceil(a.get_ylim()[1])))
    b.set_ylim(min(-1,math.floor(b.get_ylim()[0])),max(.35,b.get_ylim()[1]))
    c.set_ylim(min(.60,c.get_ylim()[0]),max(.9,c.get_ylim()[1]))
    fig.legend("methods",94,handles+[key("0.65 m criterion",GREY,":")])
    labels={"o":"VLM wait","D":"Cached wait","^":"Override","x":"No adoption","P":"Sensor release"}
    events=[key(name,INK,marker=m) for m,name in labels.items() if m in tokens]
    if any(r["success"]!="True" for r in rows):
        events.append(key("Did not reach goal",INK,marker="o",filled=False))
    fig.legend("events",102,events)
    fig.save()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot",action="store_true")
    mode.add_argument("--masks",action="store_true")
    opts=parser.parse_args()
    if opts.pilot:
        trajectory(opts.root)
    else:
        comparison(opts.root,opts.masks)
