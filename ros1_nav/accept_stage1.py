#!/usr/bin/env python3
"""Gazebo 第 1 步验收：两次目标、输入断流、仲裁 SIGKILL。不会连接实机。"""
import csv
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from xmlrpc.client import ServerProxy

import actionlib
import rosgraph
import rospy
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from reset_pose import reset

rospy.init_node("stage1_acceptance", anonymous=True)
lock = threading.RLock()
latest = {"state": {}, "nav": Twist(), "cmd": Twist(), "cmd_at": None, "odom": None, "odom_at": None, "phase": "init"}
samples = []
control_ticks = []
trace_stop = threading.Event()


def nav_cb(msg):
    with lock:
        latest["nav"] = msg


def cmd_cb(msg):
    with lock:
        latest["cmd"] = msg
        latest["cmd_at"] = time.monotonic()


def odom_cb(msg):
    with lock:
        latest["odom"] = msg
        latest["odom_at"] = time.monotonic()


def status_cb(msg):
    try:
        state = json.loads(msg.data)
    except ValueError:
        return
    with lock:
        latest["state"] = state
        control_ticks.append((state["wall_monotonic"], latest["phase"]))


def trace_loop():
    while not trace_stop.is_set():
      with lock:
        state = latest["state"]
        odom = latest["odom"]
        now = time.monotonic()
        samples.append({"wall_monotonic": now, "control_monotonic": state.get("wall_monotonic"),
                        "control_age_s": now - state["wall_monotonic"] if state.get("wall_monotonic") is not None else None,
                        "phase": latest["phase"], "sim_time": state.get("sim_time"),
                        "state": state.get("state"), "substate": state.get("substate"),
                        "nav_v": latest["nav"].linear.x, "nav_w": latest["nav"].angular.z,
                        "cmd_v": latest["cmd"].linear.x, "cmd_w": latest["cmd"].angular.z,
                        "odom_v": odom.twist.twist.linear.x if odom else None,
                        "odom_w": odom.twist.twist.angular.z if odom else None,
                        "front_obstacle_m": (state.get("sectors") or {}).get("front_min"),
                        "front_coverage": (state.get("sectors") or {}).get("front_coverage"),
                        "x": odom.pose.pose.position.x if odom else None,
                        "y": odom.pose.pose.position.y if odom else None})
      trace_stop.wait(0.05)


rospy.Subscriber("/cmd_vel_nav", Twist, nav_cb, queue_size=1)
rospy.Subscriber("/cmd_vel", Twist, cmd_cb, queue_size=1)
rospy.Subscriber("/odom", Odometry, odom_cb, queue_size=1)
rospy.Subscriber("/social_nav/arbiter_status", String, status_cb, queue_size=50)
trace_thread = threading.Thread(target=trace_loop, daemon=True)
trace_thread.start()
intent_pub = rospy.Publisher("/social_nav/manual_intent", String, queue_size=5)
fault_pub = rospy.Publisher("/social_nav/test_fault", String, queue_size=5)
client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)
if not client.wait_for_server(rospy.Duration(40)):
    raise SystemExit("move_base unavailable")
time.sleep(1)


def read():
    with lock:
        return dict(latest)


def wait_for(predicate, timeout, description):
    start = time.monotonic()
    while time.monotonic() - start < timeout and not rospy.is_shutdown():
        if predicate(read()):
            return time.monotonic()
        time.sleep(0.02)
    raise RuntimeError("timeout: " + description + "; last=" + str(read()["state"]))


def set_phase(name):
    with lock:
        latest["phase"] = name
    print("phase: " + name, flush=True)


def intent(kind, ttl=4):
    intent_pub.publish(String(data=json.dumps({"speed": kind, "ttl_sec": ttl})))


def clear():
    intent("CLEAR")
    time.sleep(0.2)
    intent("CLEAR")
    time.sleep(0.2)


def goal():
    value = MoveBaseGoal()
    value.target_pose.header.frame_id = "map"
    value.target_pose.header.stamp = rospy.Time.now()
    value.target_pose.pose.position.x = 4.0
    value.target_pose.pose.orientation.w = 1.0
    client.send_goal(value)


def is_moving(value):
    return value["odom"] is not None and abs(value["odom"].twist.twist.linear.x) > 0.045


def wait_stable_stop(not_before, timeout, dwell=0.15):
    """返回连续停稳窗口的起始时刻；使用新鲜里程计，不能只检查单个瞬时样本。"""
    start, candidate = time.monotonic(), None
    while time.monotonic() - start < timeout and not rospy.is_shutdown():
        s = read()
        now = time.monotonic()
        valid = (s["odom"] is not None and s["odom_at"] is not None and s["odom_at"] >= not_before
                 and now - s["odom_at"] < 0.15 and abs(s["odom"].twist.twist.linear.x) < 0.02
                 and abs(s["odom"].twist.twist.angular.z) < 0.05)
        if valid:
            if candidate is None:
                candidate = now
            if now - candidate >= dwell:
                return candidate
        else:
            candidate = None
        time.sleep(0.02)
    raise RuntimeError("timeout: sustained physical stop")


def await_goal(timeout=100):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        state = client.get_state()
        if state in (GoalStatus.SUCCEEDED, GoalStatus.ABORTED, GoalStatus.REJECTED):
            return {"state": state, "text": client.get_goal_status_text(), "elapsed_wall_s": time.monotonic() - start}
        time.sleep(0.1)
    client.cancel_goal()
    return {"state": client.get_state(), "text": "wall_timeout", "elapsed_wall_s": time.monotonic() - start}


def start_episode(name):
    set_phase(name + "_reset")
    client.cancel_all_goals()
    time.sleep(1)
    reset()
    set_phase(name)
    goal()
    wait_for(is_moving, 30, name + " moving")


results = {"sim_only": True, "failures": [], "faults": {}}
try:
    pubs = dict(rosgraph.Master(rospy.get_name()).getSystemState()[0]).get("/cmd_vel", [])
    results["cmd_vel_publishers"] = pubs
    if pubs != ["/base_command_watchdog"]:
        raise RuntimeError("/cmd_vel does not have exactly the watchdog publisher")

    start_episode("baseline")
    results["baseline"] = await_goal()
    if results["baseline"]["state"] != GoalStatus.SUCCEEDED:
        raise RuntimeError("baseline goal did not succeed")

    start_episode("manual")
    intent("STOP", 1.5)
    wait_for(lambda s: s["state"].get("substate") == "STOP", 5, "STOP accepted")
    wait_for(lambda s: s["state"].get("substate") == "HOLD_STOP", 5, "STOP expiry hold")
    wait_for(lambda s: abs(s["cmd"].linear.x) < 0.005 and abs(s["cmd"].angular.z) < 0.005, 4, "STOP command")
    wait_stable_stop(time.monotonic(), 6)
    time.sleep(0.5)
    results["stop_hold"] = read()["state"].get("substate") == "HOLD_STOP"
    clear()
    wait_for(lambda s: s["state"].get("state") == "NORMAL_NAV", 5, "CLEAR")
    wait_for(is_moving, 15, "motion after clear")
    intent("SLOW_DOWN", 8)
    wait_for(lambda s: s["state"].get("substate") == "SLOW_DOWN", 5, "SLOW_DOWN accepted")
    time.sleep(2)
    slow = read()
    results["slow"] = {"nav_v": slow["nav"].linear.x, "nav_w": slow["nav"].angular.z,
                       "cmd_v": slow["cmd"].linear.x, "cmd_w": slow["cmd"].angular.z}
    results["slow"]["within_cap"] = abs(slow["cmd"].linear.x) <= 0.081
    results["slow"]["reduction_observed"] = abs(slow["nav"].linear.x) > 0.10 and abs(slow["cmd"].linear.x) < abs(slow["nav"].linear.x) - 0.02
    scale = slow["cmd"].linear.x / slow["nav"].linear.x if abs(slow["nav"].linear.x) > 1e-4 else 0.0
    results["slow"]["proportional_angular"] = abs(slow["cmd"].angular.z - scale * slow["nav"].angular.z) <= 0.04
    clear()
    results["manual"] = await_goal()
    if results["manual"]["state"] != GoalStatus.SUCCEEDED:
        raise RuntimeError("manual goal did not succeed")
    if not results["stop_hold"] or not all(results["slow"][key] for key in ("within_cap", "reduction_observed", "proportional_angular")):
        raise RuntimeError("STOP/SLOW acceptance failed")

    for input_name in ("scan", "odom", "nav", "scan_stamp", "odom_stamp"):
        fault_pub.publish(String(data=json.dumps({"drop": []})))
        start_episode("fault_" + input_name)
        t0 = time.monotonic()
        fault_pub.publish(String(data=json.dumps({"drop": [input_name]})))
        trigger = wait_for(lambda s: s["state"].get("substate") == input_name + "_stale", 6, input_name + " stale")
        zero = wait_for(lambda s: s["cmd_at"] is not None and s["cmd_at"] >= t0 and abs(s["cmd"].linear.x) < 0.005 and abs(s["cmd"].angular.z) < 0.005,
                        4, input_name + " zero")
        stopped = wait_stable_stop(t0, 8)
        results["faults"][input_name] = {"override_after_s": trigger - t0, "zero_command_after_s": zero - t0,
                                         "odom_stopped_after_s": stopped - t0}
        fault_pub.publish(String(data=json.dumps({"drop": []})))
        client.cancel_all_goals()
        time.sleep(1)

    results["sigkill_trials"] = []
    restarted = None
    for trial in range(3):
        if trial:
            launched_at = time.monotonic()
            restarted = subprocess.Popen([sys.executable, "/workspace/ros1_nav/arbiter_node.py"],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            wait_for(lambda s: s["state"].get("wall_monotonic", 0) > launched_at, 15, "restarted arbiter")
        start_episode("sigkill_" + str(trial + 1))
        wait_for(lambda s: is_moving(s) and abs(s["cmd"].linear.x) > 0.05, 15, "nonzero command before SIGKILL")
        uri = rosgraph.Master(rospy.get_name()).lookupNode("/social_command_arbiter")
        code, _, pid = ServerProxy(uri).getPid(rospy.get_name())
        if code != 1:
            raise RuntimeError("cannot resolve arbiter PID")
        t0 = time.monotonic()
        os.kill(pid, signal.SIGKILL)
        zero = wait_for(lambda s: s["cmd_at"] is not None and s["cmd_at"] >= t0 and abs(s["cmd"].linear.x) < 0.005 and abs(s["cmd"].angular.z) < 0.005, 3, "watchdog zero")
        stopped = wait_stable_stop(t0, 8)
        outcome = {"trial": trial + 1, "zero_command_after_s": zero - t0,
                   "odom_stopped_after_s": stopped - t0, "stop_dwell_s": 0.15,
                   "physical_stop_within_0_5s": stopped - t0 <= 0.5}
        results["sigkill_trials"].append(outcome)
        if restarted is not None:
            restarted.wait(timeout=3)
        if not outcome["physical_stop_within_0_5s"]:
            results["failures"].append("SIGKILL trial %d physical stop exceeds 0.5 s" % (trial + 1))
except Exception as exc:
    results["failures"].append(str(exc))
finally:
    client.cancel_all_goals()
    fault_pub.publish(String(data=json.dumps({"drop": []})))
    trace_stop.set()
    trace_thread.join(timeout=2)
    with lock:
        captured = samples[:]
        ticks = control_ticks[:]
    intervals = [b[0] - a[0] for a, b in zip(ticks, ticks[1:]) if b[0] > a[0]]
    ordered = sorted(intervals)
    results["control_period_s"] = {"count": len(ordered), "median": statistics.median(ordered) if ordered else None,
                                   "p95": ordered[int(0.95 * (len(ordered) - 1))] if ordered else None,
                                   "max": max(ordered) if ordered else None,
                                   "observed_over_75ms": sum(x > 0.075 for x in ordered)}
    continuous = sorted(b[0] - a[0] for a, b in zip(ticks, ticks[1:])
                        if a[1] == b[1] and a[1] in {"baseline", "manual"} and b[0] > a[0])
    results["control_period_baseline_and_manual_s"] = {
        "count": len(continuous), "median": statistics.median(continuous) if continuous else None,
        "p95": continuous[int(0.95 * (len(continuous) - 1))] if continuous else None,
        "max": max(continuous) if continuous else None,
        "observed_over_75ms": sum(x > 0.075 for x in continuous)}
    results["trajectory"] = {}
    for phase in ("baseline", "manual"):
        rows = [row for row in captured if row["phase"] == phase and row["x"] is not None]
        if rows:
            results["trajectory"][phase] = {"samples": len(rows), "duration_wall_s": rows[-1]["wall_monotonic"] - rows[0]["wall_monotonic"],
                "start_xy": [rows[0]["x"], rows[0]["y"]], "end_xy": [rows[-1]["x"], rows[-1]["y"]],
                "path_length_m": sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(rows, rows[1:]))}
            signs = []
            for row in rows:
                if row["x"] > 3.8 and abs(row["cmd_w"]) > 0.2:
                    sign = 1 if row["cmd_w"] > 0 else -1
                    if not signs or signs[-1] != sign:
                        signs.append(sign)
            results["trajectory"][phase]["near_goal_turn_reversals_above_0_2_rad_s"] = max(0, len(signs) - 1)
    results["passed"] = not results["failures"]
    out = Path("/tmp/stage1_acceptance.json")
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if captured:
        with Path("/tmp/stage1_trace.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(captured[0]))
            writer.writeheader()
            writer.writerows(captured)
    print(json.dumps(results, indent=2), flush=True)
raise SystemExit(0 if results["passed"] else 1)
