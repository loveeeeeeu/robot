#!/usr/bin/env python3
"""Gazebo-only repeated watchdog braking measurements; never connect to hardware."""
import csv
import json
import math
import os
import threading
import time
from pathlib import Path

import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState

rospy.init_node("braking_diagnostic", anonymous=True)
mutex = threading.Lock()
samples = []
current_case = "setup"
pub = rospy.Publisher("/cmd_vel_arbiter", Twist, queue_size=1)


def emit(source, values):
    with mutex:
        samples.append({"case": current_case, "source": source, "mono": time.monotonic(), **values})


def odom_cb(msg):
    emit("odom", {"stamp": msg.header.stamp.to_sec(), "v": msg.twist.twist.linear.x,
                   "w": msg.twist.twist.angular.z})


def cmd_cb(msg):
    emit("cmd", {"v": msg.linear.x, "w": msg.angular.z})


def joint_cb(msg):
    positions = dict(zip(msg.name, msg.position))
    emit("joint", {"stamp": msg.header.stamp.to_sec(), "left": positions.get("wheel_left_joint"),
                   "right": positions.get("wheel_right_joint")})


rospy.Subscriber("/odom", Odometry, odom_cb, queue_size=100)
rospy.Subscriber("/cmd_vel", Twist, cmd_cb, queue_size=100)
rospy.Subscriber("/joint_states", JointState, joint_cb, queue_size=100)
rospy.wait_for_service("/gazebo/set_model_state", timeout=30)
set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
time.sleep(2)
profile = os.environ.get("DIAG_PROFILE", "low")
if profile not in ("low", "high"):
    raise RuntimeError("DIAG_PROFILE must be low or high")
repeats = int(os.environ.get("DIAG_REPEATS", "8"))
if not 1 <= repeats <= 100:
    raise RuntimeError("DIAG_REPEATS must be between 1 and 100")
max_v, max_w, ramp_steps = (.10, .15, 5) if profile == "low" else (.22, .60, 10)
result = {"sim_only": True, "profile": profile, "target_v": max_v, "target_turn_w": max_w,
          "cases": [], "failures": []}
try:
    for group, angular in (("straight", 0.0), ("curve_right", -max_w), ("curve_left", max_w)):
        for number in range(1, repeats + 1):
            with mutex:
                current_case = "%s_%02d" % (group, number)
            state = ModelState()
            state.model_name = "turtlebot3_burger"
            state.reference_frame = "world"
            state.pose.orientation.w = 1.0
            response = set_state(state)
            if not response.success:
                raise RuntimeError("set_model_state failed: " + response.status_message)
            time.sleep(1.5)
            # Reproduce the short ramp seen in the failed real-SIGKILL trace.
            for index in range(1, ramp_steps + 1):
                msg = Twist()
                msg.linear.x = min(max_v, 0.025 * index)
                msg.angular.z = math.copysign(min(abs(angular), 0.075 * index), angular) if angular else 0.0
                pub.publish(msg)
                time.sleep(.05)
            cut = time.monotonic()  # publish no further inputs; independent watchdog must send zero
            time.sleep(2.2)
            with mutex:
                case_data = [x for x in samples if x["case"] == current_case and x["mono"] >= cut]
                before_cut = [x for x in samples if x["case"] == current_case and x["source"] == "odom" and x["mono"] <= cut]
            cmds = [x for x in case_data if x["source"] == "cmd" and abs(x["v"]) < .005 and abs(x["w"]) < .005]
            odoms = [x for x in case_data if x["source"] == "odom"]
            candidate, stopped = None, None
            for x in odoms:
                if abs(x["v"]) < .02 and abs(x["w"]) < .05:
                    if candidate is None:
                        candidate = x["mono"]
                    if x["mono"] - candidate >= .15:
                        stopped = candidate - cut
                        break
                else:
                    candidate = None
            item = {"case": current_case, "input_cut_mono": cut,
                    "pre_cut_odom_v": before_cut[-1]["v"] if before_cut else None,
                    "pre_cut_odom_w": before_cut[-1]["w"] if before_cut else None,
                    "zero_cmd_after_s": cmds[0]["mono"] - cut if cmds else None,
                    "stable_odom_start_s": stopped,
                    "max_abs_odom_w_after_cut": max((abs(x["w"]) for x in odoms), default=None),
                    "odom_samples": len(odoms), "joint_samples": sum(x["source"] == "joint" for x in case_data)}
            result["cases"].append(item)
            print(json.dumps(item), flush=True)
finally:
    with mutex:
        captured = samples[:]
    output = Path("/workspace/output")
    (output / "braking_cases.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / "braking_trace.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["case", "source", "mono", "stamp", "v", "w", "left", "right"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(captured)
