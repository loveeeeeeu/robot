"""Serial, read-only Gazebo tracking pilot. Run with a local real cognition service."""
import argparse
import csv
from contextlib import contextmanager
import json
import subprocess
import socket
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent


@contextmanager
def service_slot(port):
    # The service admits only one slow request. Keep separate pilot processes
    # from competing for perception and leaking load into another run.
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as slot:
        if hasattr(socket,"SO_EXCLUSIVEADDRUSE"):
            slot.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        slot.bind(("127.0.0.1",port))
        deadline=time.monotonic()+20
        while True:
            with urllib.request.urlopen("http://127.0.0.1:%d/health"%port,timeout=4) as f:
                h = json.load(f)
            if h.get("mode")!="real" or h.get("writable") or h.get("status")!="ready":
                raise RuntimeError("real read-only service not ready")
            if not h.get("busy"):
                yield
                return
            if time.monotonic()>deadline:
                raise TimeoutError("previous decision still in flight")
            time.sleep(.5)


def episode(folder, port, speed, mode, agents=False):
    with service_slot(port):
        return run_isolated(folder,port,speed,mode,agents=agents)


def run_isolated(folder,port,speed,mode,agents=False,extra_env=None):
    folder.mkdir(parents=True,exist_ok=False)
    name = "social-nav-3c-%d" % time.time_ns()
    cmd = ["docker","run","--rm","--name",name,"--network","bridge"]
    env = dict(STAGE3B_SOCIAL_LAYER="true",STAGE2_ACCEPT="real",STAGE2_TEST_ENABLED="false",
               STAGE2_FEEDBACK_ENABLED="false",STAGE3B_SIM_JUDGE="true",
               STAGE2_URL="http://host.docker.internal:%d/decide"%port)
    if mode in ("oncoming","crossing","door"):
        env.update(STAGE3C_ONCOMING="true",STAGE3C_LAYOUT=mode,STAGE3C_SPEED=str(speed))
    elif mode in ("photo_open","photo_wall"):
        env.update(STAGE3B_STATIC_PASSAGE="true",STAGE3B_CAMERA_PROP="true",
                   STAGE3B_PHOTO_PROJECTION="true",STAGE3B_PHOTO_SCENE="true",
                   PHOTO_WALL="1" if mode=="photo_wall" else "0")
    elif mode=="gesture":
        env.update(STAGE3C_GESTURE="true",STAGE3B_OPEN_CORRIDOR="true",
                   STAGE3B_CAMERA_PROP="true",STAGE2_FRAME_DIR="/workspace/output/frames",
                   STAGE3B_SOCIAL_LAYER="true",STAGE2_STOP_RELEASE="false")
    elif mode=="probe_fixture":
        env.update(STAGE3B_FAST_REFRESH="true",STAGE3B_OPEN_CORRIDOR="true",STAGE3B_CAMERA_PROP="true",
                   STAGE3C_PROBE_FIXTURE="true",STAGE2_STOP_RELEASE="false")
    elif mode=="refresh":
        env.update(STAGE3B_FAST_REFRESH="true")
    else:
        raise ValueError(mode)
    if agents:
        env.update(STAGE3C_AGENTS="true",STAGE2_STOP_RELEASE="false")
    if extra_env:
        env.update(extra_env)
    if env.get("STAGE3C_DOOR_CONFLICT")=="true":
        plugin=ROOT/"runs/door_build"
        if not (plugin/"libdoor_trigger.so").is_file():
            raise RuntimeError("build door_trigger.cpp before running the door study")
        cmd.extend(["--mount","type=bind,source=%s,target=/door,readonly"%plugin])
    for k,v in env.items():
        cmd.extend(["-e",k+"="+v])
    for path,target in [(ROOT/"ros1_nav","ros1_nav"),(ROOT/"runs/social_layer_build_v3","social_build"),
                        (folder,"output")]:
        cmd.extend(["--mount","type=bind,source=%s,target=/workspace/%s%s"%
                    (path,target,"" if target=="output" else ",readonly")])
    cmd.extend(["social-nav-noetic:dev","bash","/workspace/ros1_nav/run_stage2.sh"])
    (folder/"config.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    with (folder/"console.log").open("wb") as log:
        try:
            ret = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=165).returncode
        except (subprocess.TimeoutExpired,KeyboardInterrupt) as exc:
            subprocess.run(["docker","stop","-t","4",name],timeout=20,check=False)
            if isinstance(exc,KeyboardInterrupt):
                raise
            ret = 124
    result_file = folder/"stage2b_result.json"
    result = json.loads(result_file.read_text(encoding="utf-8")) if result_file.is_file() else {}
    row = dict(run=folder.name,scenario=mode,speed_m_s=speed,exit_code=ret,
               outcome=result.get("outcome","harness_error"),elapsed_s=result.get("elapsed_s"),
               control_p95_ms=result.get("control_p95_ms"),min_dist_m=result.get("min_center_to_person_m"))
    row.update(result.get(mode,{}))
    if mode.startswith("photo_"):
        photo = result.get("photo_evaluation",{})
        row.update(min_dist_m=photo.get("min_person_center_m"),geometry=photo.get("reason"),
                   roles_matched=result.get("roles_match_world"))
    if mode=="gesture":
        row["gesture_evidence"] = result.get("gesture_evidence")
    row["passed"] = ret==0 and bool(result.get("passed"))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--port",type=int,default=18831)
    parser.add_argument("--speeds",type=float,nargs="+",default=[.4,.5,.6])
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--agents",action="store_true",help="A2 tracked policy, two trials per dynamic scene")
    parser.add_argument("--batch-after",type=Path,help="metrics.csv of the successful oncoming smoke")
    parser.add_argument("--only",nargs="+",help="named cases to replay serially after smoke")
    args = parser.parse_args()
    if any(not .4<=v<=.6 for v in args.speeds):
        parser.error("speeds must be 0.4–0.6 m/s")
    with urllib.request.urlopen("http://127.0.0.1:%d/health"%args.port,timeout=4) as f:
        h = json.load(f)
    if h["status"]!="ready" or h["mode"]!="real" or h["writable"]:
        raise RuntimeError("expected a ready read-only real service")
    plan = [("refresh",None)] if args.refresh else [("oncoming",v) for v in args.speeds]
    if args.agents and not args.batch_after and not args.refresh:
        plan=[(m,.5) for _ in range(2) for m in ("door","oncoming","crossing")]
    if args.only and not args.batch_after:
        parser.error("--only requires --batch-after")
    if args.batch_after:
        with args.batch_after.open(encoding="utf-8-sig") as f:
            previous = list(csv.DictReader(f))
        if (args.refresh or len(previous)<3 or
                not all(r["scenario"]=="oncoming" and r["passed"]=="True" for r in previous)):
            parser.error("batch requires at least three passing oncoming trials")
        plan = [("crossing",.5),("door",.5),("gesture",None),("oncoming",.5),
                ("photo_wall",None),("photo_open",None)]
        if args.only:
            if set(args.only)-set(dict(plan)):
                parser.error("unknown replay scenario")
            plan = [(mode,dict(plan)[mode]) for mode in args.only]
    base = args.out.resolve()
    base.mkdir(parents=True,exist_ok=False)
    rows = []
    for i,(mode,speed) in enumerate(plan,1):
        folder = base/("ep%02d"%i)
        try:
            row = episode(folder,args.port,speed,mode,agents=args.agents)
        except TimeoutError as exc:
            if folder.exists():
                raise
            row = dict(run=folder.name,scenario=mode,speed_m_s=speed,passed=False,
                       outcome="not_started",reason=str(exc))
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
        with (base/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
    raise SystemExit(0 if all(r["passed"] for r in rows) else 1)


if __name__=="__main__":
    main()
