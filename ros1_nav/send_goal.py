#!/usr/bin/env python3
"""在单一容器内测量静态障碍导航；map/odom 理想对齐，非定位评估。"""
import json
import math
import sys
import threading
import time
from pathlib import Path

import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan

output = Path(sys.argv[1])
if output.exists():
    raise SystemExit("output already exists")
rospy.init_node("social_nav_baseline_probe", anonymous=True)
positions = []
lock = threading.Lock()


def on_odom(msg):
    with lock:
        pos = msg.pose.pose.position
        positions.append((float(pos.x), float(pos.y)))


rospy.Subscriber("/odom", Odometry, on_odom, queue_size=20)
rospy.wait_for_message("/scan", LaserScan, timeout=40.0)
client = actionlib.SimpleActionClient("/move_base", MoveBaseAction)
if not client.wait_for_server(rospy.Duration(40)):
    raise SystemExit("move_base action server unavailable")
deadline = time.monotonic() + 15
while not positions and time.monotonic() < deadline:
    time.sleep(0.1)
if not positions:
    raise SystemExit("no odometry")
goal = MoveBaseGoal()
goal.target_pose.header.frame_id = "map"
goal.target_pose.header.stamp = rospy.Time.now()
goal.target_pose.pose.position.x = 4.0
goal.target_pose.pose.orientation.w = 1.0
start = time.monotonic()
client.send_goal(goal)
terminal = {GoalStatus.SUCCEEDED, GoalStatus.ABORTED, GoalStatus.REJECTED, GoalStatus.PREEMPTED, GoalStatus.LOST}
while time.monotonic() - start < 180 and not rospy.is_shutdown() and client.get_state() not in terminal:
    time.sleep(0.2)
state = client.get_state()
if state not in terminal:
    client.cancel_goal()
with lock:
    pts = positions[:]
distance = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
def box_distance(p):
    return math.hypot(max(abs(p[0] - 2.0) - 0.225, 0.0), max(abs(p[1] - 0.25) - 0.225, 0.0))
result = {"goal_map_m": [4.0, 0.0], "status": state, "status_text": client.get_goal_status_text(),
          "succeeded": state == GoalStatus.SUCCEEDED, "elapsed_wall_s": time.monotonic() - start,
          "start_odom_m": pts[0] if pts else None, "end_odom_m": pts[-1] if pts else None,
          "odometry_samples": len(pts), "odom_path_length_m": distance,
          "minimum_center_to_obstacle_box_m": min(map(box_distance, pts)) if pts else None,
          "limitations": "simulated ground-truth map/odom alignment; static obstacle; odometry-based distance; no camera, pedestrians, social controller or real robot"}
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2), flush=True)
raise SystemExit(0 if result["succeeded"] and distance > 3 else 1)
