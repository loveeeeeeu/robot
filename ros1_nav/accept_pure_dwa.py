#!/usr/bin/env python3
"""隔离 Gazebo 内纯 DWA 对照；保留底盘命令超时看门狗，不启用社交仲裁。"""
import csv
import json
import math
import sys
import threading
import time
from pathlib import Path

import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from gazebo_msgs.srv import GetModelState
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

root = Path(sys.argv[1])
if (root / "pure_result.json").exists() or (root / "pure_trace.csv").exists():
    raise SystemExit("output exists")
rospy.init_node("pure_dwa_probe", anonymous=True)
latest = {"nav": Twist(), "cmd": Twist(), "odom": None}
lock = threading.Lock()


def callback(name):
    def consume(msg):
        with lock:
            latest[name] = msg
    return consume


rospy.Subscriber("/cmd_vel_nav", Twist, callback("nav"), queue_size=1)
rospy.Subscriber("/cmd_vel", Twist, callback("cmd"), queue_size=1)
rospy.Subscriber("/odom", Odometry, callback("odom"), queue_size=1)
rospy.wait_for_message("/scan", LaserScan, timeout=40)
rospy.wait_for_service("/gazebo/get_model_state", timeout=20)
model_state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
person_deadline = time.monotonic() + 30
while time.monotonic() < person_deadline and not model_state("static_person", "world").success:
    time.sleep(0.1)
if not model_state("static_person", "world").success:
    raise SystemExit("static person unavailable")
client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)
if not client.wait_for_server(rospy.Duration(40)):
    raise SystemExit("move_base unavailable")
deadline = time.monotonic() + 15
while latest["odom"] is None and time.monotonic() < deadline:
    time.sleep(0.05)
if latest["odom"] is None:
    raise SystemExit("odometry unavailable")
goal = MoveBaseGoal()
goal.target_pose.header.frame_id = "map"
goal.target_pose.header.stamp = rospy.Time.now()
goal.target_pose.pose.position.x = 4.0
goal.target_pose.pose.orientation.w = 1.0
start = time.monotonic()
client.send_goal(goal)
rows = []
terminal = {GoalStatus.SUCCEEDED, GoalStatus.ABORTED, GoalStatus.REJECTED, GoalStatus.PREEMPTED, GoalStatus.LOST}
while time.monotonic() - start < 120 and client.get_state() not in terminal and not rospy.is_shutdown():
    with lock:
        odom, nav, cmd = latest["odom"], latest["nav"], latest["cmd"]
        if odom:
            rows.append({"elapsed_wall_s": time.monotonic() - start, "x": odom.pose.pose.position.x,
                         "y": odom.pose.pose.position.y, "odom_v": odom.twist.twist.linear.x,
                         "odom_w": odom.twist.twist.angular.z, "nav_v": nav.linear.x,
                         "nav_w": nav.angular.z, "cmd_v": cmd.linear.x, "cmd_w": cmd.angular.z})
    time.sleep(0.05)
state = client.get_state()
if state not in terminal:
    client.cancel_goal()
result = {"status": state, "success": state == GoalStatus.SUCCEEDED,
          "elapsed_wall_s": time.monotonic() - start, "samples": len(rows),
          "start_xy": [rows[0]["x"], rows[0]["y"]] if rows else None,
          "end_xy": [rows[-1]["x"], rows[-1]["y"]] if rows else None,
          "path_length_m": sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(rows, rows[1:])),
          "minimum_center_to_person_m": min((math.hypot(r["x"] - 1.5, r["y"] + 0.25) for r in rows), default=None),
          "note": "simulation-only pure DWA; no independent scan/odom safety arbiter; watchdog remains; ideal map/odom alignment"}
root.mkdir(parents=True, exist_ok=True)
(root / "pure_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
if rows:
    with (root / "pure_trace.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
print(json.dumps(result, indent=2), flush=True)
raise SystemExit(0 if result["success"] and result["path_length_m"] > 3 else 1)
