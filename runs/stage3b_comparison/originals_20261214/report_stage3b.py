"""Rebuild the December static-scene acceptance evidence from the original run directories."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parents[1] / "runs"
OUT = ROOT / "stage3b_comparison"


def run(name):
    return ROOT / ("stage3b_" + name)


def read(name, file="stage2b_result.json"):
    return json.loads((run(name)/file).read_text(encoding="utf-8"))


def log(name, file="client.jsonl"):
    with (run(name)/file).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def correlate(name, service, wall=False):
    records = log(name)
    end = next(r for r in records if r["event"] == ("photo_blocked" if wall else "static_passage_complete"))
    start = next(r for r in records if r["event"] == "projection_request" and
                 (r["request_seq"] == end["request_seq"] if wall else r["decision_seq"] == end["decision_seq"]))
    key = dict(episode_id=start["episode_id"], epoch_id=start["epoch_id"], request_seq=start["decision_seq"])
    def matches(r):
        return all(r.get(k) == v for k,v in key.items())
    host = [r for r in log(service, "service.jsonl") if matches(r)]
    decision = next(r for r in host if r["event"] == "decision")
    execution = next((r for r in records if r["event"] == "exec_window_close" and matches(r)), {})
    feedback = next((r for r in host if r["event"] == "feedback"), {})
    result = read(name)
    return dict(run=name, service=service, **key, outcome=result["outcome"], elapsed_s=result["elapsed_s"],
                control_p95_ms=result["control_p95_ms"], min_center_m=result["min_center_to_person_m"],
                source=decision["source"], model=decision["model"], decision_s=decision["server_elapsed_s"],
                action=decision["direction"], projection=start["direction"], role_index=decision["photographer_index"],
                gate=decision["cache_gate"], reason=decision["reason"], cache=decision["cache_entry_id"],
                lesson=decision["l2_rule_id"], adopted_lesson=decision["l2_trial_applied"],
                trial=feedback.get("l2_trial"), anomaly=execution.get("anomaly_type"),
                attributable=execution.get("attributable"), completed=execution.get("completed"),
                physical_ok=execution.get("physical_ok"), social=execution.get("social_compliance"),
                min_front_laser_m=execution.get("min_front_laser_m"), wall_clearance_m=end.get("clearance_m"))


def plot(open_case, wall_case, lessons):
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig = plt.figure(figsize=(13,8.3), facecolor="#f4f6fa")
    grid = fig.add_gridspec(2,2, width_ratios=(1.1,1), left=.055, right=.96, bottom=.105, top=.84, hspace=.39)
    main, photo, memory = fig.add_subplot(grid[:,0]), fig.add_subplot(grid[0,1]), fig.add_subplot(grid[1,1])
    fig.text(.055,.935,"3B  |  同一个终点，不同的绕行路线", fontsize=21, weight="bold", color="#102944")
    fig.text(.055,.89,"Gazebo 静态场景    /    起点 (0, 0)    /    终点 (4, 0)    /    坐标单位为米", fontsize=11, color="#506378")
    def path(ax,name,label,color,baseline=False):
        with (run(name)/("path_trace.csv" if baseline else "world_trace.csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        ax.plot([float(r["x"]) for r in rows],[float(r["y"]) for r in rows],color=color,
                lw=2.7, label=label, linestyle="--" if color=="#d98314" else "-")
    for ax, title, h in [(main,"拍照场景  /  三种规划结果",1.75),(photo,"贴墙场景  /  识别后原地停等",1.75),
                         (memory,"候选教训试用  /  从右绕改为左绕",1.2)]:
        ax.set_title(title,loc="left",pad=12,fontsize=13,weight="bold",color="#102944")
        ax.set(xlim=(-.23,4.23), ylim=(-h-.08,h+.08), xticks=range(5))
        ax.grid(color="#e2e8ef",lw=.8)
        ax.set_axisbelow(True)
        for y in (-h,h):
            ax.axhline(y,color="#8595a4",lw=2)
        ax.spines[:].set_visible(False)
        ax.scatter([0,4],[0,0],s=42,color="#21354b",zorder=6)
    main.set_aspect("equal")
    for ax,case in [(main, open_case),(photo,wall_case)]:
        with (run(case["run"])/"world_trace.csv").open() as stream:
            first=next(csv.DictReader(stream))
        x, a, b = [float(first[k]) for k in ("person_x","person_y","subject_y")]
        ax.plot([x,x],[a,b],color="#ae4052",lw=2,ls=":")
        for y, name in [(a,"摄影师"),(b,"被拍者")]:
            ax.add_patch(Circle((x,y),.2,color="#844759",zorder=4))
            ax.text(x+.25,y,name,va="center",fontsize=10,color="#6d3443")
    path(main,"photo_camera_pure01","纯 DWA","#3565a8",True)
    path(main,"photo_camera_slow01","仅限速","#d98314",True)
    path(main,open_case["run"],"识别拍照后绕行","#00846f")
    main.legend(loc="upper center",bbox_to_anchor=(.5,-.09),ncol=3,frameon=False)
    photo.scatter([0],[0],s=155,facecolors="none",edgecolors="#00846f",lw=2)
    photo.text(.17,.15,"停稳 3 秒",color="#00846f",fontsize=10)
    photo.text(2.35,-.92,"背后净距 %.3f m" % wall_case["wall_clearance_m"],color="#6d3443",fontsize=10)
    memory.add_patch(Circle((1.5,-.25),.2,color="#844759"))
    path(memory,lessons[0]["run"],"初次右绕","#d98314")
    path(memory,lessons[1]["run"],"采纳教训后左绕","#00846f")
    memory.legend(loc="lower right",fontsize=9,frameon=False)
    fig.text(.055,.035,"各轨迹来自独立仿真。基线使用里程计，模型组使用仿真世界坐标。人物标记用于事后核对，规划采用视觉定位和静态圆柱激光跟踪。",fontsize=10,color="#506378")
    fig.savefig(OUT/"stage3b_routes.png",dpi=155)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    cases = [correlate("lesson02a","lesson02"), correlate("lesson03b","lesson03"),
             correlate("lesson03c","lesson03"), correlate("photo_auto05","photo_live02"),
             correlate("photo_auto_wall02","photo_live02",True)]
    a,b,c,p,w = cases
    before = read("lesson02","after_a.json")
    after = read("lesson03","after_b.json")
    def status(snapshot):
        return next(x["status"] for x in snapshot["l2_lessons"] if x["rule_id"] == b["lesson"])
    checks = {
        "alignment_stress_mock": read("goal_alignment03","goal_alignment_result.json")["passed"],
        "alignment_live": read("goal_real05")["passed"] and read("goal_real05")["static_alignment_turns"] > 0,
        "original_corridor_arrival_and_distance_only": read("static_scan02")["passed"],
        "delayed_refresh_mock": read("tracking_mock02","tracking_result.json")["passed"],
        "simulation_runs": all(read(t["run"])["passed"] for t in cases),
        "baseline_arrivals": all(read(n,"path_result.json")["outcome"] == "goal_reached"
                                 for n in ("photo_camera_pure01","photo_camera_slow01")),
        "candidate_created": a["anomaly"] == "Obstacle_Too_Close" and a["attributable"] and
                             status(before) == "CANDIDATE" and a["episode_id"] != b["episode_id"],
        "trial_verified": b["adopted_lesson"] and b["trial"] == "promoted" and status(after) == "VERIFIED",
        "cache_reused": c["source"] == "cache" and any(e["entry_id"] == c["cache"] and
                          e["action"]["direction"] == b["action"] == c["action"] for e in after["cache"]["entries"]),
        "crossings": all(t["completed"] and t["attributable"] and t["physical_ok"] and
                         t["social"] == "compliant" and t["min_center_m"] >= .65 for t in (b,c,p)),
        "role_and_hold": all(t["model"] == "qwen3-vl-plus" and t["projection"] == "PHOTO_BYPASS"
                             and read(t["run"])["roles_match_world"] for t in (p,w))
                         and w["outcome"] == "social_hold" and 0 < w["wall_clearance_m"] < .85,
    }
    with (OUT/"stage3b_trace.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(a))
        writer.writeheader()
        writer.writerows(cases)
    # Keep unsuccessful trials visible even when a later implementation passes.
    diagnostics = {}
    for name in ("real_refresh02","static_scan01","static_scan02","lesson02b","photo_auto01",
                 "photo_auto02","photo_auto04","photo_auto_wall01","goal_real01","goal_real02",
                 "goal_real03","goal_real04","goal_real05"):
        r = read(name)
        diagnostics[name] = {key:r[key] for key in ("outcome","elapsed_s","control_p95_ms",
                             "min_center_to_person_m","static_alignment_turns","skip_reasons",
                             "drop_reasons","laser_requests_at_static_turn","passed") if key in r}
    report = dict(scope="selected static Gazebo fixtures only", checks=checks, cases=cases,
                  historical_runs=diagnostics)
    (OUT/"stage3b_evidence.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(checks)
    if not all(checks.values()):
        raise SystemExit(1)
    plot(p,w,cases[:3])


if __name__ == "__main__":
    main()
