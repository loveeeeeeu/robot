"""Prepare paired trial assignments only. This file never launches ROS or writes memory."""
import argparse
import csv
from pathlib import Path


# All arms retain physical monitoring. No-reflection keeps verified cache reuse.
ARMS = {
    "pure_dwa": (False, False, False, False),
    "vlm_only": (True, False, False, False),
    "no_cache": (True, False, True, True),
    "no_reflection": (True, True, False, False),
    "full": (True, True, True, True),
}
SCENES = ("photo_open", "oncoming", "crossing", "door", "photo_wall", "gesture")


def assignments(rounds=5):
    if not 5 <= rounds <= 10:
        raise ValueError("expected 5 to 10 rounds")
    for index, scene in enumerate(SCENES):
        for trial in range(1,rounds+1):
            # Rotate execution order without disturbing each arm's memory history.
            arms = list(ARMS)
            offset = (index+trial-1)%len(arms)
            for name in arms[offset:]+arms[:offset]:
                social,cache,l2,reflection = ARMS[name]
                yield dict(status="planned",panel="main" if index<4 else "boundary",
                           scene=scene,episode=trial,paired_seed=1000*(index+1)+trial,
                           speed_m_s=.5 if scene in ("oncoming","crossing","door") else None,
                           variant=name,social=social,cache=cache,dynamic_l2=l2,
                           reflection=reflection,physical_monitor=True,
                           memory_group=f"{scene}/{name}" if cache or l2 else None,
                           memory_reset=(trial==1) if cache or l2 else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds",type=int,choices=range(5,11),default=5)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    rows=list(assignments(args.rounds))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
