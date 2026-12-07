#!/usr/bin/env python3
"""Deterministic ROS/Gazebo stage 2A acceptance, never controls hardware."""
import json
import math
import statistics
import threading
import time
import uuid
from pathlib import Path

import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from std_srvs.srv import Empty

rospy.init_node("stage2_acceptance", anonymous=True)
lock = threading.Lock()
status = []
odom = None
log_path = Path("/workspace/output/client.jsonl")
result_path = Path("/workspace/output/stage2a_result.json")
control_pub = rospy.Publisher("/social_nav/test_cognition", String, queue_size=5)
nav_pub = rospy.Publisher("/cmd_vel_nav", Twist, queue_size=1)
nav_stub_running = True


def nav_stub():
    # Most fault cases hold the robot stationary; the final case uses real move_base.
    while not rospy.is_shutdown():
        if nav_stub_running:
            nav_pub.publish(Twist())
        time.sleep(.1)


threading.Thread(target=nav_stub, daemon=True).start()


def on_status(msg):
    try:
        item = json.loads(msg.data)
        with lock:
            status.append(item)
    except ValueError:
        pass


rospy.Subscriber("/social_nav/arbiter_status", String, on_status, queue_size=50)
def on_odom(msg):
    global odom
    odom = msg
rospy.Subscriber("/odom", Odometry, on_odom, queue_size=1)


def read_status():
    with lock:
        return status[-1] if status else {}


def events():
    if not log_path.exists():
        return []
    output = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            output.append(json.loads(line))
        except ValueError:
            pass
    return output


def wait_for(predicate, timeout, what):
    end = time.monotonic() + timeout
    while time.monotonic() < end and not rospy.is_shutdown():
        value = predicate()
        if value:
            return value
        time.sleep(.05)
    raise RuntimeError("timeout: " + what + "; last status=" + str(read_status()))


def event_after(t, event, reason=None):
    return next((v for v in events() if v.get("mono", 0) >= t and v.get("event") == event
                 and (reason is None or v.get("drop_reason") == reason)), None)


def configure(**value):
    for _ in range(3):
        control_pub.publish(String(data=json.dumps(value)))
        time.sleep(.1)


def scenario(name):
    print("phase: " + name, flush=True)


def check(name, condition):
    if not condition:
        raise RuntimeError("check failed: " + name)


result = {"sim_only": True, "failures": [], "checks": {}}
try:
    time.sleep(1)
    wait_for(lambda: control_pub.get_num_connections(), 20, "control subscription")
    scenario("on_time_clear")
    wait_for(lambda: read_status().get("state") == "NORMAL_NAV", 25, "two fresh CLEAR")
    result["checks"]["on_time_clear"] = True

    scenario("delay_5s")
    configure(fault={"delay_s": 5, "intent": "STOP"})
    t = time.monotonic()
    request = wait_for(lambda: event_after(t, "request"), 5, "delayed request")
    # New configuration affects the next request, not the one in flight.
    configure(fault={"intent": "CLEAR"})
    drop = wait_for(lambda: event_after(request["mono"], "drop", "mono_age"), 8, "5s stale response")
    with lock:
        ticks = [v["wall_monotonic"] for v in status if request["mono"] <= v["wall_monotonic"] <= drop["mono"]]
    periods = sorted(b - a for a, b in zip(ticks, ticks[1:]))
    check("delay ticks", len(periods) > 50)
    result["delay_period_s"] = {"count": len(periods), "p50": statistics.median(periods),
        "p95": periods[math.ceil(len(periods) * .95) - 1], "max": max(periods),
        "over_75ms": sum(v > .075 for v in periods)}
    result["checks"]["delay_dropped_mono_age"] = True

    for label, override in (("old_seq", {"request_seq": 0}), ("future_seq", {"request_seq": 999999}),
                            ("wrong_episode", {"episode_id": "wrong"})):
        scenario(label)
        t = time.monotonic()
        configure(fault={"intent": "CLEAR", "response_override": override})
        wait_for(lambda: event_after(t, "drop", "response_identity_mismatch"), 6, label)
        result["checks"][label] = True
    configure(fault={"intent": "CLEAR"})
    wait_for(lambda: read_status().get("state") == "NORMAL_NAV", 8, "recovery after identity tests")

    scenario("episode_change_in_flight")
    configure(fault={"delay_s": 2, "intent": "STOP"})
    t = time.monotonic()
    request = wait_for(lambda: event_after(t, "request"), 5, "in-flight before episode change")
    configure(episode_id="second-" + uuid.uuid4().hex, fault={"intent": "CLEAR"})
    wait_for(lambda: event_after(request["mono"], "drop", "episode_mismatch"), 5, "old episode drop")
    result["checks"]["old_episode_in_flight"] = True
    wait_for(lambda: read_status().get("state") == "NORMAL_NAV", 8, "episode recovery")

    scenario("pause")
    configure(fault={"delay_s": 4, "intent": "STOP"})
    t = time.monotonic()
    request = wait_for(lambda: event_after(t, "request"), 5, "pause in-flight")
    rospy.wait_for_service("/gazebo/pause_physics", timeout=10)
    rospy.ServiceProxy("/gazebo/pause_physics", Empty)()
    try:
        wait_for(lambda: read_status().get("substate") == "clock_stalled", 4, "pause safety override")
        wait_for(lambda: event_after(request["mono"], "drop", "mono_age"), 6, "paused mono timeout")
        result["checks"]["pause_clock_and_mono"] = True
    finally:
        rospy.ServiceProxy("/gazebo/unpause_physics", Empty)()
    configure(fault={"intent": "CLEAR"})
    wait_for(lambda: read_status().get("state") == "NORMAL_NAV", 12, "unpause recovery")

    scenario("reset")
    configure(fault={"delay_s": 2, "intent": "STOP"})
    t = time.monotonic()
    request = wait_for(lambda: event_after(t, "request"), 5, "reset in-flight")
    rospy.ServiceProxy("/gazebo/reset_simulation", Empty)()
    configure(fault={"intent": "CLEAR"})
    wait_for(lambda: event_after(request["mono"], "clock_reset"), 6, "clock reset")
    wait_for(lambda: event_after(request["mono"], "drop", "epoch_mismatch"), 6, "old epoch drop")
    result["checks"]["reset_old_epoch"] = True
    wait_for(lambda: read_status().get("state") == "NORMAL_NAV", 15, "reset recovery")

    scenario("slow_uncertain_and_fresh_clear")
    configure(fault={"intent": "SLOW_DOWN"})
    wait_for(lambda: read_status().get("substate") == "SLOW_DOWN", 8, "slow intent")
    configure(url="http://host.docker.internal:18766/decide", fault={})
    wait_for(lambda: read_status().get("substate") == "CAUTIOUS_SLOW", 5, "slow service loss")
    configure(url="http://host.docker.internal:18765/decide", fault={"intent": "CLEAR", "delay_s": .3})
    wait_for(lambda: read_status().get("clear_count") == 1, 5, "first clear")
    control_pub.publish(String(data=json.dumps({"fault": {"intent": "SLOW_DOWN"}})))
    wait_for(lambda: read_status().get("substate") == "SLOW_DOWN" and read_status().get("clear_count") == 0,
             6, "non-clear interrupts recovery")
    configure(url="http://host.docker.internal:18766/decide", fault={})
    wait_for(lambda: read_status().get("substate") == "CAUTIOUS_SLOW", 5, "slow service loss again")
    result["checks"]["clear_interruption_resets_count"] = True
    t = time.monotonic()
    configure(url="http://host.docker.internal:18765/decide", freeze_frame=True, fault={"intent": "CLEAR"})
    duplicate = wait_for(lambda: event_after(t, "drop", "duplicate_clear_frame") or
                         event_after(t, "drop", "frame_or_pose_unavailable"), 5, "duplicate frame rejected")
    result["duplicate_frame_drop_reason"] = duplicate["drop_reason"]
    check("duplicate frame cannot restore navigation", read_status().get("state") != "NORMAL_NAV")
    configure(freeze_frame=False, fault={"intent": "CLEAR"})
    wait_for(lambda: read_status().get("state") == "NORMAL_NAV", 8, "two new CLEAR frames")
    result["checks"]["slow_duplicate_clear_and_recovery"] = True

    scenario("stop_service_lost")
    nav_stub_running = False
    client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)
    check("move_base available", client.wait_for_server(rospy.Duration(15)))
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = "map"
    goal.target_pose.header.stamp = rospy.Time.now()
    goal.target_pose.pose.position.x = 4.0
    goal.target_pose.pose.orientation.w = 1.0
    client.send_goal(goal)
    wait_for(lambda: odom is not None and abs(odom.twist.twist.linear.x) > .045, 20, "moving before STOP")
    configure(fault={"intent": "STOP"})
    wait_for(lambda: read_status().get("substate") == "STOP", 6, "STOP")
    configure(fault={"intent": "STOP", "delay_s": 5})
    t = time.monotonic()
    delayed = wait_for(lambda: event_after(t, "request"), 5, "delayed in-flight while stopped")
    stop_events = [x for x in events() if x.get("event") == "adopted" and
                   x.get("response", {}).get("intent") == "STOP" and x.get("mono", 0) < delayed["mono"]]
    check("valid STOP logged", bool(stop_events))
    last_stop = stop_events[-1]["mono"]
    configure(url="http://host.docker.internal:18766/decide", fault={})
    wait_for(lambda: read_status().get("substate") == "HOLD_STOP", 5, "HOLD_STOP on refused connection")
    wait_for(lambda: read_status().get("substate") == "ABORT_SERVICE_LOST", 14, "latched service abort")
    abort_after_last_valid = time.monotonic() - last_stop
    check("abort measured from last valid decision", 9.5 <= abort_after_last_valid <= 10.8)
    result["stop_abort_after_last_valid_s"] = abort_after_last_valid
    check("abort zero", abs(read_status().get("v", 1)) < .005 and abs(read_status().get("w", 1)) < .005)
    check("physical stop", odom is not None and abs(odom.twist.twist.linear.x) < .02 and abs(odom.twist.twist.angular.z) < .05)
    client.cancel_all_goals()
    result["checks"]["stop_disconnect_abort"] = True
except Exception as exc:
    result["failures"].append(str(exc))
finally:
    result["passed"] = not result["failures"]
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)

raise SystemExit(0 if result["passed"] else 1)
