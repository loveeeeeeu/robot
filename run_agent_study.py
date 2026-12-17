"""Serial, isolated Gazebo experiments. Never imports the project's live memory store."""
import argparse
import csv
import json
import statistics
import threading
from pathlib import Path

from cognitive_service import Service,ReadOnlyEngine
from run_stage3c_smoke import run_isolated
from ros1_nav.agent_evaluation import evaluate
from ros1_nav.plan_stage3c import ARMS,assignments
from ros1_nav.report_stage3c import readlog,write_csv


def paired(rounds):
    for i in range(1,rounds+1):
        arms=["full","no_memory"] if i%2 else ["no_memory","full"]
        for arm in arms:
            yield dict(scene="door",variant=arm,episode=i,paired_seed=4000+i,
                       speed_m_s=.5,memory_reset=i==1 or arm=="no_memory")


def summary(rows):
    for variant,scene,mode in sorted({(r["variant"],r["scene"],r["memory_mode"]) for r in rows}):
        group=[r for r in rows if (r["variant"],r["scene"],r["memory_mode"])==(variant,scene,mode)]
        def avg(k):
            values=[r[k] for r in group if r.get(k) is not None]
            return statistics.mean(values) if values else None
        yield dict(variant=variant,scene=scene,memory_mode=mode,n=len(group),
                   arrival_rate=avg("success"),task_SR=avg("task_success"),
                   SCR_judged=avg("social_compliant"),unknown=sum(r.get("social_compliant") is None for r in group),
                   strategy_rate=avg("policy_executed"),avg_min_human_dist=avg("min_human_dist"),
                   mean_decision_ms=avg("avg_decision_ms"),mean_time_s=avg("total_time_s"),
                   cache_hits=sum(r["cache_hits"] for r in group),vlm_calls=sum(r["vlm_calls"] for r in group),
                   promotions=sum(r.get("trial")=="promoted" for r in group))


def restore(engine,path,reset,variant):
    from adapters import MemoryPersistence
    _,cache,l2,reflect=ARMS.get(variant,(True,False,False,False))
    engine.cache.import_state({"entries":[]})
    engine.memory.import_l2([])
    engine.pending.clear()
    engine.cache_enabled,engine.lessons_enabled=cache,l2
    engine.writable=cache or reflect
    if not reset and engine.writable:
        if not MemoryPersistence(path).load(engine.cache,engine.memory,allow_simulated=True):
            raise RuntimeError("previous episode state missing")
    return reflect


def measure(folder,item,service,engine,reset,motion):
    from adapters import MemoryPersistence
    arm,scene=item["variant"],item["scene"]
    state=folder.parent/"memory.json"
    reflect=restore(engine,state,reset,arm)
    before=len(engine.memory.export_l2())
    env={"STAGE3C_MOTION_ONSET":str(motion).lower(),"STAGE3C_PURE":str(arm=="pure_dwa").lower()}
    env["STAGE3C_SEED"]=str(int(item["paired_seed"]))
    if item.get("door_start_x"):
        env["STAGE3C_DOOR_START_X"]=str(item["door_start_x"])
    if item.get("door_conflict"):
        env["STAGE3C_DOOR_CONFLICT"]="true"
    engine.door_study=bool(item.get("door_conflict"))
    engine.pre_mask=item.get("pre_mask",True)
    if item.get("miss_window"):
        env["STAGE3C_MISS_WINDOW"]="true"
    if arm=="pure_dwa":
        env.update(STAGE3B_SOCIAL_LAYER="false",STAGE3B_PHOTO_PROJECTION="false")
    trial=run_isolated(folder,service.server_port,item["speed_m_s"],scene,agents=arm!="pure_dwa",extra_env=env)
    row=dict(variant=arm,scene=scene,ep_idx=item["episode"],paired_seed=item["paired_seed"],
             memory_mode="reset" if reset else "retained",success=False,social_compliant=None,
             min_human_dist=None,vlm_calls=0,cache_hits=0,avg_decision_ms=None,total_time_s=None,
             failure_reason=None,task_success=False,folder=folder.relative_to(folder.parents[2]).as_posix(),
             lessons_before=before,reflection_enabled=reflect)
    if engine.door_study:
        row.update(pre_mask=engine.pre_mask,miss_window_probe=bool(item.get("miss_window")))
    if not (folder/"stage2b_result.json").is_file():
        row["failure_reason"]="harness_error"
        if engine.writable:
            MemoryPersistence(state).save(engine.cache,engine.memory,metadata=dict(
                simulated_execution=True,variant=arm,scene=scene,ep_idx=item["episode"],incomplete=True))
        return row
    result=json.loads((folder/"stage2b_result.json").read_text(encoding="utf-8"))
    logs=readlog(folder/"client.jsonl")
    identity=next((e for e in logs if e["event"]=="control"),None)
    if identity is None or "outcome" not in result:
        row.update(failure_reason="incomplete_result",outcome=result.get("outcome") or "harness_error",
                   total_time_s=result.get("elapsed_s"),min_human_dist=trial.get("min_dist_m"))
        if engine.writable:
            MemoryPersistence(state).save(engine.cache,engine.memory,metadata=dict(
                simulated_execution=True,variant=arm,scene=scene,ep_idx=item["episode"],incomplete=True))
        return row
    if not service.busy.acquire(timeout=15):
        raise TimeoutError("previous decision still executing")
    service.busy.release()
    decisions=[e for e in readlog(service.log_path) if e.get("episode_id")==identity["episode_id"]
               and e["event"] in ("decision","error")] if service.log_path.exists() else []
    response_ms=[e["server_elapsed_s"]*1000 for e in decisions if e["event"]=="decision"]
    row.update(episode_id=identity["episode_id"],vlm_calls=sum(e.get("vlm_attempts",0) for e in decisions),
               cache_hits=sum(e.get("source")=="cache" for e in decisions),
               avg_decision_ms=statistics.mean(response_ms) if response_ms else None,
               errors=sum(e["event"]=="error" for e in decisions),outcome=result["outcome"],
               total_time_s=result["elapsed_s"],success=result["outcome"]=="goal_reached",
               min_human_dist=trial.get("min_dist_m"),task_success=bool(trial["passed"]))
    if scene in ("oncoming","door","crossing"):
        assessment=evaluate(folder,scene)
        row.update(assessment)
        if engine.door_study:
            reason=next((e.get("release_reason") for e in logs if e["event"]=="pilot_passed"),None)
            row.update(release_reason=reason,recovery_ok=bool(reason=="conflict_cleared_without_vlm"
                       and row["success"] and not result["failures"] and result["door"]["geometry_ok"]
                       and not any(e["event"]=="adopted" for e in logs)))
        if (engine.writable and "request_seq" in assessment and not result.get("failures")
                and (reflect or not assessment["anomaly"] and not assessment.get("override_reason"))):
            record=engine.ingest_episode(folder,scene,assessment)
            service.record(record)
            row.update(trial=record.get("l2_trial"),a4_queued=record["a4_queued"],
                       cacheable=record.get("cacheable"),write_skipped=record.get("write_skipped_reason"))
        if arm=="pure_dwa":
            geo=result.get(scene,{})
            row.update(policy_executed=None,execution_issue=None,
                       task_success=row["success"] and not result["failures"])
            if geo.get("geometry_ok") is not None and row["success"]:
                row["social_compliant"]=geo["geometry_ok"]
        else:
            row["task_success"]=bool(trial["passed"] and row["policy_executed"])
    else:
        if arm=="pure_dwa" and scene=="photo_open":
            verdict=result.get("photo_evaluation",{}).get("social_compliance")
            row["social_compliant"]={"compliant":True,"violation":False}.get(verdict)
            row["task_success"]=row["success"] and not result["failures"]
        elif trial["passed"]:
            row["social_compliant"]=True
        elif scene in ("gesture","photo_wall") and row["success"]:
            row["social_compliant"]=False
        elif result.get("photo_evaluation",{}).get("social_compliance")=="violation":
            row["social_compliant"]=False
    if not row["task_success"]:
        row["failure_reason"]=(row["outcome"] if not row["success"] else
                               row.get("execution_issue") or "strategy_or_geometry_failed")
    # Only this offline runner waits, after the simulated robot has stopped.
    engine.a4.wait_until_idle()
    if engine.a4.errors:
        raise RuntimeError("A4 error, refusing to propagate incomplete memory")
    row.update(cache_size=engine.cache.size(),lessons_after=len(engine.memory.export_l2()))
    if engine.writable:
        meta=dict(simulated_execution=True,variant=arm,scene=scene,ep_idx=item["episode"])
        for path in (state,folder/"memory_after.json"):
            MemoryPersistence(path).save(engine.cache,engine.memory,metadata=meta)
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--rounds",type=int,choices=[6,7,8],default=6)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--plan",type=Path)
    mode.add_argument("--door-pilot",action="store_true")
    mode.add_argument("--door-conflict",action="store_true")
    mode.add_argument("--door-natural",action="store_true")
    mode.add_argument("--door-reflection",action="store_true",help="Unmask prompt only, keep execution checks")
    mode.add_argument("--door-release-probe",action="store_true",help="Withhold /decide to test missed-window recovery")
    mode.add_argument("--early-probe",action="store_true",
                      help="Separate diagnostic: ask on first stable track, before motion onset.")
    mode.add_argument("--checked-probe",action="store_true",
                      help="One isolated door and crossing trial with geometry checks.")
    mode.add_argument("--approach-probe",action="store_true",
                      help="Longer decision window diagnostic, distinct from the main benchmark.")
    parser.add_argument("--independent",action="store_true")
    args=parser.parse_args()
    schedule=list(paired(args.rounds))
    single_arm=args.door_natural or args.door_reflection or args.door_release_probe
    door_study=args.door_pilot or args.door_conflict or single_arm
    if door_study:
        src=Path(__file__).resolve().parent
        plugin=src/"runs"/"door_build"/"libdoor_trigger.so"
        if not plugin.exists() or plugin.stat().st_mtime<(src/"ros1_nav"/"door_trigger.cpp").stat().st_mtime:
            from ros1_nav.build_door_trigger import build
            build()
        if single_arm:
            schedule=[item for item in schedule if item["variant"]=="full"]
        if args.door_pilot or args.door_release_probe:
            schedule=schedule[:1]
        for item in schedule:
            item.update(door_conflict=True,door_start_x=4.75,speed_m_s=.4,
                        pre_mask=not args.door_reflection,miss_window=args.door_release_probe)
    if args.approach_probe:
        schedule=[dict(scene=scene,variant="full",episode=1,paired_seed=seed,speed_m_s=.4,
                       memory_reset=True,door_start_x=3.55 if scene=="door" else None)
                  for scene,seed in [("door",4001),("crossing",3001)]]
    if args.early_probe or args.checked_probe:
        schedule=[dict(scene=scene,variant="full",episode=i,paired_seed=1000*index+i,
                       speed_m_s=.5,memory_reset=True)
                  for i in range(1,2 if args.checked_probe else 3)
                  for index,scene in ((4,"door"),(3,"crossing"))]
    if args.plan:
        with args.plan.open(encoding="utf-8-sig") as f:
            items=list(csv.DictReader(f))
        schedule=list(assignments())
        canonical=[{k:"" if v is None else str(v) for k,v in item.items()} for item in schedule]
        if items!=canonical:
            parser.error("expected the unmodified paired 150-row manifest")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/"schedule.csv",schedule)
    engine=ReadOnlyEngine(writable=True,memory_out=out/"sandbox.json",vlm_timeout_s=45)
    engine.persistence=None
    # Reuse TLS connections before the first billed VL call (photo arms are cold-start sensitive).
    for attempt in range(2):
        try:
            engine.a2.vlm_client._client.models.list(timeout=6)
            break
        except Exception as exc:
            print("transport warmup:",type(exc).__name__,type(exc.__cause__).__name__,flush=True)
    rows=[]
    with Service(("127.0.0.1",0),"real",out/"service.jsonl",engine) as service:
        threading.Thread(target=service.serve_forever,daemon=True).start()
        try:
            for item in schedule:
                scene,arm=item["scene"],item["variant"]
                folder=out/scene/arm/("ep%02d"%item["episode"])
                reset=bool(args.independent or item["memory_reset"] or not item.get("memory_group",True))
                row=measure(folder,item,service,engine,reset,
                            scene=="door" and not (args.early_probe or args.checked_probe))
                rows.append(row)
                print(json.dumps(row,ensure_ascii=False),flush=True)
                write_csv(out/"episodes.csv",rows)
                write_csv(out/"summary.csv",list(summary(rows)))
        finally:
            service.shutdown()
            engine.a4.shutdown()


if __name__=="__main__":
    main()
