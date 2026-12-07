#!/usr/bin/env python3
"""Real perception/VLM smoke in Gazebo; a safe abort is reported, not hidden."""
import collections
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
from std_msgs.msg import String

rospy.init_node("stage2_real_smoke", anonymous=True)
lock = threading.Lock()
states = []
latest_odom = None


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
client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)
result = {"sim_only": True, "failures": []}
try:
    if not client.wait_for_server(rospy.Duration(40)):
        raise RuntimeError("move_base unavailable")
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = "map"
    goal.target_pose.header.stamp = rospy.Time.now()
    goal.target_pose.pose.position.x = 4
    goal.target_pose.pose.orientation.w = 1
    client.send_goal(goal)
    start = time.monotonic()
    outcome = "timeout"
    while time.monotonic() - start < 90:
        with lock:
            last = states[-1] if states else {}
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
finally:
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
    # 到达目标且至少采纳过一次意图；安全锁存终止记为未通过，但不掩盖统计
    result["passed"] = result.get("outcome") == "goal_reached" and bool(result["adopted_intents"]) and not result["failures"]
    Path("/workspace/output/stage2b_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
sys.exit(0 if result["passed"] else 1)
