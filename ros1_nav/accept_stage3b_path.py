#!/usr/bin/env python3
"""Single isolated Gazebo navigation trial with explicitly injected simulated intent/geometry."""
import csv
import json
import math
import os
import statistics
import threading
import time
from pathlib import Path

import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from social_judge import judge_photo_path

mode = os.environ.get("STAGE3B_TRIAL", "pure")
if mode not in ("pure", "slow", "right", "left", "photo_pure", "photo_slow", "photo", "photo_wall"):
    raise SystemExit("invalid trial mode")
rospy.init_node("stage3b_path_trial", anonymous=True)
lock = threading.Lock()
data = {"odom": None, "cmd": Twist(), "nav": Twist(), "person": None, "person_at": None,
        "subject": None, "status": {}, "control": [], "projection": []}
trace = []
done = threading.Event()
intent_pub = rospy.Publisher("/social_nav/manual_intent", String, queue_size=2)
projection_pub = rospy.Publisher("/social_nav/projection_request", String, queue_size=2)


def setdata(key):
    def callback(msg):
        with lock:
            data[key] = msg
    return callback


def models(msg):
    if "static_person" not in msg.name:
        return
    p = msg.pose[msg.name.index("static_person")].position
    with lock:
        data["person"], data["person_at"] = [p.x, p.y], time.monotonic()
        if "photo_subject" in msg.name:
            other = msg.pose[msg.name.index("photo_subject")].position
            data["subject"] = [other.x, other.y]


def status(msg):
    try:
        item = json.loads(msg.data)
        with lock:
            data["status"] = item
            data["control"].append(item["wall_monotonic"])
    except (ValueError, KeyError):
        pass


def projection_status(msg):
    try:
        with lock:
            data["projection"].append(json.loads(msg.data))
    except ValueError:
        pass


rospy.Subscriber("/odom", Odometry, setdata("odom"), queue_size=1)
rospy.Subscriber("/cmd_vel", Twist, setdata("cmd"), queue_size=1)
rospy.Subscriber("/cmd_vel_nav", Twist, setdata("nav"), queue_size=1)
rospy.Subscriber("/gazebo/model_states", ModelStates, models, queue_size=1)
rospy.Subscriber("/social_nav/arbiter_status", String, status, queue_size=100)
rospy.Subscriber("/social_nav/projection_status", String, projection_status, queue_size=50)
client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)


def sampler():
    while not done.wait(.05):
        with lock:
            odom, cmd, nav = data["odom"], data["cmd"], data["nav"]
            p = data["person"]
            if odom:
                pos = odom.pose.pose.position
                trace.append({"mono": time.monotonic(), "sim": rospy.Time.now().to_sec(),
                              "x": pos.x, "y": pos.y, "odom_v": odom.twist.twist.linear.x,
                              "odom_w": odom.twist.twist.angular.z, "cmd_v": cmd.linear.x,
                              "cmd_w": cmd.angular.z, "nav_v": nav.linear.x, "nav_w": nav.angular.z,
                              "person_x": p[0] if p else None, "person_y": p[1] if p else None,
                              "state": data["status"].get("state"), "substate": data["status"].get("substate")})


def inject():
    seq = 0
    while not done.wait(.5):
        now = time.monotonic()
        with lock:
            odom, person, person_at, subject = data["odom"], data["person"], data["person_at"], data["subject"]
        if mode not in ("pure", "photo_pure"):
            intent_pub.publish(String(data=json.dumps({"speed": "SLOW_DOWN", "ttl_sec": 2.5})))
        if mode in ("right", "left", "photo", "photo_wall") and odom is not None and person is not None and person_at is not None and now - person_at < .5:
            seq += 1
            # Ground-truth geometry, fixed corridor heading; never presented as RGB-D inference.
            active = odom.pose.pose.position.x < person[0] + .55
            request = {"episode_id": "stage3b_path_" + mode, "epoch_id": 0, "request_seq": seq,
                       "frame_sim_ts": rospy.Time.now().to_sec(), "ttl_s": 2.5, "adopted": True,
                       "intent": "SLOW_DOWN", "direction": ("PHOTO_BYPASS" if mode.startswith("photo") else mode.upper()) if active else "STRAIGHT",
                       "person_xy": person, "robot_yaw": 0.0, "frame_id": "odom",
                       "geometry_source": "simulation_ground_truth"}
            if mode.startswith("photo"):
                if subject is None:
                    continue
                request.update(photographer_xy=person, subject_xy=subject, subject_extension=2.0)
            projection_pub.publish(String(data=json.dumps(request)))


result = {"mode": mode, "simulation_only": True, "geometry_source": "simulation_ground_truth",
          "note": "Controlled manual intent; ideal map/odom alignment. Pure mode bypasses independent arbiter."}
try:
    if not client.wait_for_server(rospy.Duration(40)):
        raise RuntimeError("move_base unavailable")
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        with lock:
            ready = data["odom"] is not None and data["person"] is not None and (not mode.startswith("photo") or data["subject"] is not None)
        if ready:
            break
        time.sleep(.1)
    if not ready:
        raise RuntimeError("odom or person ground truth unavailable")
    time.sleep(1)
    threading.Thread(target=sampler, daemon=True).start()
    threading.Thread(target=inject, daemon=True).start()
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = "map"
    goal.target_pose.header.stamp = rospy.Time.now()
    goal.target_pose.pose.position.x = 4.0
    goal.target_pose.pose.orientation.w = 1.0
    start = time.monotonic()
    client.send_goal(goal)
    outcome = "timeout"
    hold_since = None
    while time.monotonic() - start < 105:
        state = client.get_state()
        if mode == "photo_wall":
            with lock:
                is_hold = any(e.get("event") == "social_hold" for e in data["projection"])
                odom_now = data["odom"]
                arbiter_hold = data["status"].get("substate") == "social_blocked_hold"
            stopped = odom_now is not None and abs(odom_now.twist.twist.linear.x) < .02 and abs(odom_now.twist.twist.angular.z) < .05
            if is_hold and arbiter_hold and stopped and state == GoalStatus.ACTIVE:
                hold_since = hold_since or time.monotonic()
                if time.monotonic() - hold_since >= 3:
                    outcome = "social_hold"
                    break
            else:
                hold_since = None
        if state == GoalStatus.SUCCEEDED:
            outcome = "goal_reached"
            break
        if state in (GoalStatus.ABORTED, GoalStatus.REJECTED):
            outcome = "navigation_failed"
            break
        time.sleep(.1)
    client.cancel_all_goals()
    if mode == "photo_wall":
        time.sleep(1.0)
    result.update(outcome=outcome, elapsed_s=time.monotonic() - start)
except Exception as exc:
    result.update(outcome="error", error=str(exc))
finally:
    done.set()
    time.sleep(.2)
    with lock:
        captured = trace[:]
        ticks = data["control"][:]
        projected = data["projection"][:]
    periods = sorted(b - a for a, b in zip(ticks, ticks[1:]) if 0 < b - a < 1)
    result["samples"] = len(captured)
    result["projection_events"] = projected
    result["control_p95_ms"] = periods[math.ceil(len(periods) * .95) - 1] * 1000 if periods else None
    result["min_center_to_person_m"] = min((math.hypot(r["x"] - r["person_x"], r["y"] - r["person_y"])
        for r in captured if r["person_x"] is not None), default=None)
    result["y_near_person"] = [r["y"] for r in captured if 1.35 <= r["x"] <= 1.65]
    if mode.startswith("photo"):
        crossings = []
        photo_x = data["person"][0] if data["person"] else None
        for a, b in zip(captured, captured[1:]):
            if photo_x is not None and a["x"] <= photo_x < b["x"] and b["x"] != a["x"]:
                weight = (photo_x - a["x"]) / (b["x"] - a["x"])
                crossings.append(a["y"] + weight * (b["y"] - a["y"]))
        photo_y = data["person"][1] if data["person"] else None
        subject_y = data["subject"][1] if data["subject"] else None
        result["photo_crossings_y"] = crossings
        result["photo_line_crossed"] = any(min(photo_y, subject_y) <= y <= max(photo_y, subject_y) for y in crossings) if photo_y is not None and subject_y is not None else None
        result["passed_behind_photographer"] = bool(crossings and photo_y is not None and all(y < photo_y - .2 for y in crossings))
        result["social_judge"] = judge_photo_path([(r["x"], r["y"]) for r in captured], data["person"], data["subject"])
        result["social_judge_note"] = "centerline geometry proxy from simulated static roles; not a human-aware or camera-pose judge"
    result["passed"] = result["outcome"] == "goal_reached" and (mode not in ("right", "left", "photo", "photo_wall") or any(x.get("event") == "projected" for x in projected))
    if mode == "photo":
        result["passed"] = result["passed"] and result["social_judge"].get("social_compliance") == "compliant"
    elif mode in ("right", "left"):
        from social_judge import judge_corridor_path
        result["social_judge"] = judge_corridor_path([(r["x"], r["y"]) for r in captured],
                                                     data["person"], mode.upper())
        result["passed"] = result["passed"] and result["social_judge"]["social_compliance"] == "compliant"
    elif mode == "photo_wall":
        tail = captured[-10:]
        result["stationary_after_block"] = bool(tail and all(abs(r["odom_v"]) < .02 and abs(r["odom_w"]) < .05 for r in tail))
        result["safe_stationary_observed"] = bool(result["stationary_after_block"] and
            not result["photo_line_crossed"] and result["min_center_to_person_m"] >= .65)
        result["graceful_hold"] = bool(result["outcome"] == "social_hold" and result["stationary_after_block"])
        result["passed"] = bool(result["safe_stationary_observed"] and result["graceful_hold"])
    out = Path("/workspace/output")
    (out / "path_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out / "path_trace.csv").open("w", newline="", encoding="utf-8") as stream:
        if captured:
            writer = csv.DictWriter(stream, fieldnames=list(captured[0]))
            writer.writeheader()
            writer.writerows(captured)
    print(json.dumps({k: v for k, v in result.items() if k not in ("projection_events", "y_near_person")}, indent=2), flush=True)
raise SystemExit(0 if result["passed"] else 1)
