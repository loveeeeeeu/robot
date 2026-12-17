#!/usr/bin/env python3
"""Goal rotation reprobe smoke; mock perception, real Gazebo scan, map and TF."""
import json
import math
import time
from pathlib import Path
import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from std_msgs.msg import String

rospy.init_node("stage3b_goal_alignment_test", anonymous=True)
publisher = rospy.Publisher("/social_nav/test_cognition", String, queue_size=5)
client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)
out = {"simulation_only": True, "decision_source": "mock_empty", "failures": []}


def log_records():
    path = Path("/workspace/output/client.jsonl")
    if not path.exists():
        return []
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            result.append(json.loads(line))
        except ValueError:
            pass
    return result


try:
    if not client.wait_for_server(rospy.Duration(40)):
        raise RuntimeError("move_base unavailable")
    end = time.monotonic() + 15
    while not publisher.get_num_connections() and time.monotonic() < end:
        time.sleep(.1)
    fault = {"intent": "CLEAR", "result_fields": {"person_count": 0, "persons": [],
             "clip_top1": "空走廊", "clip_margin": .001, "cache_gate": "clip_margin_below_threshold"}}
    for _ in range(4):
        publisher.publish(String(data=json.dumps({"fault": fault}, ensure_ascii=False)))
        time.sleep(.1)
    goal = MoveBaseGoal()
    goal.target_pose.header.frame_id = "map"
    goal.target_pose.header.stamp = rospy.Time.now()
    goal.target_pose.pose.position.x = 4.0
    goal.target_pose.pose.orientation.z = 1.0
    goal.target_pose.pose.orientation.w = 0.0
    client.send_goal(goal)
    start = time.monotonic()
    outcome = "timeout"
    while time.monotonic() - start < 90:
        if client.get_state() == GoalStatus.SUCCEEDED:
            outcome = "goal_reached"
            break
        if client.get_state() in (GoalStatus.ABORTED, GoalStatus.REJECTED):
            outcome = "navigation_failed"
            break
        time.sleep(.1)
    client.cancel_all_goals()
    time.sleep(.5)
    entries = log_records()
    skipped = [x for x in entries if x.get("event") == "skip_request"
               and x.get("reason") == "goal_static_wall_alignment"]
    laser = [x for x in entries if x.get("event") == "request" and x.get("launch_reason") == "laser_reprobe"]
    out.update(outcome=outcome, elapsed_s=time.monotonic() - start, static_wall_skips=len(skipped),
               laser_reprobes=len(laser), sample_skip=skipped[0] if skipped else None)
    if outcome != "goal_reached" or not skipped:
        raise RuntimeError("goal reached and observed wall-reprobe suppression are both required")
except Exception as exc:
    out["failures"].append(str(exc))
finally:
    out["passed"] = not out["failures"]
    Path("/workspace/output/goal_alignment_result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                                   encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
raise SystemExit(0 if out["passed"] else 1)
