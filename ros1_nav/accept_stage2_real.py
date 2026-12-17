#!/usr/bin/env python3
"""Real perception/VLM smoke in Gazebo; a safe abort is reported, not hidden."""
import collections
import csv
import math
import os
import json
import threading
import time
import sys
from pathlib import Path

import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import Odometry
from gazebo_msgs.msg import ModelStates
from std_msgs.msg import String

rospy.init_node("stage2_real_smoke", anonymous=True)
lock = threading.Lock()
states = []
latest_odom = None
truth = []
actor_trace = []
startup_trace = []
gesture = os.environ.get("STAGE3C_GESTURE")=="true"


def sample_world(msg):
    """Independent scoring only. Neither A1/A2 nor the planner sees these samples."""
    now = time.monotonic()
    if truth and now - truth[-1][0] < .045:
        return
    try:
        robot, person = [msg.pose[msg.name.index(k)].position for k in ("turtlebot3_burger", "static_person")]
        other = msg.pose[msg.name.index("photo_subject")].position if "photo_subject" in msg.name else None
        if os.environ.get("STAGE3C_ONCOMING")=="true":
            actor = msg.pose[msg.name.index("pedestrian_visual")].position if "pedestrian_visual" in msg.name else None
            if (os.environ.get("STAGE3C_DOOR_CONFLICT")=="true" and not actor_trace
                    and (not actor or abs(actor.x-person.x)>.12)):
                if not startup_trace or now-startup_trace[-1][0]>=.045:
                    startup_trace.append((now,robot.x,robot.y,person.x,person.y))
                return
            actor_trace.append((now,rospy.Time.now().to_sec(),actor.x if actor else None,actor.y if actor else None))
        truth.append((now, robot.x, robot.y, person.x, person.y,
                      other.x if other else None, other.y if other else None))
    except (ValueError, IndexError):
        return


def status_cb(msg):
    try:
        item = json.loads(msg.data)
        with lock:
            states.append(item)
    except ValueError:
        pass


def odom_cb(msg):
    global latest_odom
    latest_odom = msg


rospy.Subscriber("/social_nav/arbiter_status", String, status_cb, queue_size=50)
rospy.Subscriber("/odom", Odometry, odom_cb, queue_size=1)
if os.environ.get("STAGE3B_SIM_JUDGE") == "true":
    rospy.Subscriber("/gazebo/model_states", ModelStates, sample_world, queue_size=1)
client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)
result = {"sim_only": True, "failures": []}
try:
    if not client.wait_for_server(rospy.Duration(40)):
        raise RuntimeError("move_base unavailable")
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = "map"
    goal.target_pose.header.stamp = rospy.Time.now()
    goal.target_pose.pose.position.x = 4
    result["goal_turn"] = os.environ.get("STAGE3B_GOAL_TURN") == "true"
    if result["goal_turn"]:
        goal.target_pose.pose.orientation.z = 1
    else:
        goal.target_pose.pose.orientation.w = 1
    client.send_goal(goal)
    start = time.monotonic()
    outcome = "timeout"
    wall_case = os.environ.get("PHOTO_WALL") == "1"
    seen_stop = False
    stopped_at = None
    blocked_at = None
    while time.monotonic() - start < (25 if gesture or wall_case else 90):
        with lock:
            last = states[-1] if states else {}
        if (os.environ.get("STAGE3C_ONCOMING")=="true" and last.get("state")=="SAFETY_OVERRIDE"
                and last.get("substate") not in ("social_projection_stale","tracking_unavailable")):
            blocked_at = blocked_at or time.monotonic()
            if time.monotonic()-blocked_at>=8:
                outcome="abort_physical_hold"
                break
        else:
            blocked_at = None
        if wall_case or gesture:
            seen_stop = seen_stop or last.get("substate")=="STOP"
            holding = (seen_stop and last.get("substate") in ("STOP","HOLD_STOP") if gesture
                       else last.get("substate")=="social_blocked_hold")
            if (holding and latest_odom is not None
                    and abs(latest_odom.twist.twist.linear.x) < .02 and abs(latest_odom.twist.twist.angular.z) < .05
                    and time.monotonic() - last["wall_monotonic"] < .2
                    and 0 <= (rospy.Time.now() - latest_odom.header.stamp).to_sec() < .3):
                stopped_at = stopped_at or time.monotonic()
                if time.monotonic() - stopped_at >= 3:
                    outcome = "gesture_hold" if gesture else "social_hold"
                    break
            else:
                stopped_at = None
        if last.get("substate") in ("ABORT_TRACKING","ABORT_REFRESH"):
            outcome = last["substate"].lower()
            break
        if last.get("substate") == "ABORT_SERVICE_LOST":
            outcome = "abort_service_lost"
            break
        if client.get_state() == GoalStatus.SUCCEEDED:
            outcome = "goal_reached"
            break
        if client.get_state() in (GoalStatus.ABORTED, GoalStatus.REJECTED):
            outcome = "navigation_failed"
            break
        time.sleep(.1)
    client.cancel_all_goals()
    time.sleep(.5)
    result.update(outcome=outcome, elapsed_s=time.monotonic() - start,
                  end_xy=[latest_odom.pose.pose.position.x, latest_odom.pose.pose.position.y] if latest_odom else None)
except Exception as exc:
    result.setdefault("outcome", "harness_error")
    result.setdefault("elapsed_s", 0.)
    result["failures"].append("accept: "+str(exc)[:160])
finally:
    samples = truth[:]
    if os.environ.get("STAGE3C_DOOR_CONFLICT")=="true":
        with Path("/workspace/output/pre_trigger.csv").open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(("mono","x","y","person_x","person_y"))
            writer.writerows(startup_trace)
        if (not startup_trace or abs(startup_trace[0][1])>.05 or not samples or
                abs(samples[0][1]-.25)>.06 or any(abs(s[1]-t[1])>.08
                    for s,t in zip(startup_trace,startup_trace[1:]+samples[:1]))):
            result["failures"].append("invalid_progress_trigger")
    if actor_trace:
        with Path("/workspace/output/actor_trace.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("mono","sim","actor_x","actor_y"))
            writer.writerows(actor_trace[:len(samples)])
    if samples:
        with Path("/workspace/output/world_trace.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("mono", "x", "y", "person_x", "person_y", "subject_x", "subject_y"))
            writer.writerows(samples)
        result["min_center_to_person_m"] = min(math.hypot(x-px, y-py) for _, x,y,px,py,_,_ in samples)
        if all(s[5] is not None for s in samples):
            from social_judge import judge_photo_path
            result["photo_evaluation"] = judge_photo_path([s[1:3] for s in samples],
                                                          samples[0][3:5], samples[0][5:7])
    times = [s["wall_monotonic"] for s in states if "wall_monotonic" in s]
    periods = sorted((b-a)*1000 for a,b in zip(times, times[1:]))
    if periods:
        result["control_p95_ms"] = periods[math.ceil(len(periods)*.95)-1]
    path = Path("/workspace/output/client.jsonl")
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                pass
    result["client_event_counts"] = dict(collections.Counter(x.get("event") for x in records))
    result["drop_reasons"] = dict(collections.Counter(x.get("drop_reason") for x in records if x.get("event") == "drop"))
    result["adopted_intents"] = dict(collections.Counter(x.get("response", {}).get("intent") for x in records if x.get("event") == "adopted"))
    result["skip_reasons"] = dict(collections.Counter(x.get("reason") for x in records if x.get("event") == "skip_request"))
    result["preemptive_slow_count"] = sum(1 for x in records if x.get("event") == "preemptive_slow")
    result["adopted_static_context"] = sum(
        1 for x in records if x.get("event") == "adopted" and x.get("static_context")
    )
    result["adopted_mono_limits"] = dict(
        collections.Counter(x.get("mono_limit_s") for x in records if x.get("event") == "adopted")
    )
    result["states"] = dict(collections.Counter(x.get("substate") or x.get("state") for x in states))
    turns = [r for r in records if r.get("event") == "alignment_check" and r["suppress"]
             and abs(r["turn_rate"]) > .05]
    result["static_alignment_turns"] = len(turns)
    result["laser_requests_at_static_turn"] = sum(
        any(0 <= r["mono"]-t["mono"] < .25 for t in turns)
        for r in records if r.get("event") == "request" and r.get("launch_reason") == "laser_reprobe")
    # 到达目标且至少采纳过一次意图；安全锁存终止记为未通过，但不掩盖统计
    result["passed"] = result.get("outcome") == "goal_reached" and bool(result["adopted_intents"]) and not result["failures"]
    if os.environ.get("STAGE3B_STATIC_PASSAGE") == "true":
        result["navigation_passed"] = result["passed"]
        passed_zone = any(r.get("event") == "static_passage_complete" for r in records)
        result["passed"] = bool(result["navigation_passed"] and passed_zone and
                                result.get("min_center_to_person_m", 0) >= .65)
        if result.get("goal_turn"):
            result["passed"] = bool(result["passed"] and turns and not result["laser_requests_at_static_turn"])
        if os.environ.get("STAGE3B_PHOTO_SCENE") == "true":
            photo = result.get("photo_evaluation", {})
            plans = [r for r in records if r.get("event") == "projection_request"
                     and r.get("direction") == "PHOTO_BYPASS"]
            matched = bool(plans and samples and samples[0][5] is not None and
                           all(k in r and math.hypot(r[k][0]-samples[0][i],r[k][1]-samples[0][i+1]) < .1
                               for r in plans for k,i in (("photographer_xy",3),("subject_xy",5))))
            result["roles_match_world"] = matched
            if os.environ.get("PHOTO_WALL") == "1":
                result["passed"] = bool(matched and result.get("outcome") == "social_hold"
                                        and photo.get("min_person_center_m",0) >= .65
                                        and not photo.get("crossings_along_m"))
            else:
                result["passed"] = bool(result["passed"] and matched and photo.get("social_compliance") == "compliant")
    if gesture:
        result["gesture_evidence"]=any(r["event"]=="adopted" and r["response"]["intent"]=="STOP"
            and "stop_gesture_with_person" in (r["response"].get("stop_evidence") or []) for r in records)
        result["passed"]=bool(result.get("outcome")=="gesture_hold" and result["gesture_evidence"]
                              and result.get("min_center_to_person_m",0)>=.65 and not result["failures"])
    if os.environ.get("STAGE3C_ONCOMING")=="true":
        from judge_oncoming import score
        result["passed"] = False
        try:
            layout = os.environ.get("STAGE3C_LAYOUT","oncoming")
            result[layout] = score(Path("/workspace/output"),result,records,layout)
            result["passed"] = result[layout]["passed"] and not result["failures"]
        except (ValueError,KeyError,IndexError,OSError) as exc:
            result["failures"].append("judge: "+str(exc))
    if os.environ.get("STAGE3C_AGENTS")=="true" and (os.environ.get("STAGE3C_ONCOMING")=="true"
            or os.environ.get("STAGE3B_FAST_REFRESH")=="true"):
        accepted=[r for r in records if r["event"]=="adopted"]
        result["maneuvers"]=[r["response"].get("maneuver") for r in accepted]
        result["passed"]=bool(result["passed"] and accepted and any(r["event"]=="pilot_passed" for r in records))
    Path("/workspace/output/stage2b_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
sys.exit(0 if result["passed"] else 1)
