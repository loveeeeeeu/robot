#!/usr/bin/env python3
"""Capture a simulator image of an alternative static human visual."""
import json
import os
import threading
import time
from pathlib import Path

import cv2
import rospy
from cv_bridge import CvBridge
from gazebo_msgs.srv import GetModelState
from sensor_msgs.msg import Image, LaserScan

rospy.init_node("capture_mesh_scene", anonymous=True)
rospy.wait_for_service("/gazebo/get_model_state", timeout=40)
get_state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    person = get_state("static_person", "world")
    robot = get_state("turtlebot3_burger", "world")
    if person.success and robot.success:
        break
    time.sleep(.2)
else:
    raise RuntimeError("models were not spawned")
time.sleep(2)
rgb = rospy.wait_for_message("/camera/rgb/image_raw", Image, timeout=15)
depth = rospy.wait_for_message("/camera/depth/image_raw", Image, timeout=15)
scan = rospy.wait_for_message("/scan", LaserScan, timeout=15)
actor = get_state("pedestrian_visual", "world")
bridge = CvBridge()
image = bridge.imgmsg_to_cv2(rgb, desired_encoding="bgr8")
out = Path("/workspace/output")
if not cv2.imwrite(str(out / "mesh_rgb.png"), image):
    raise RuntimeError("failed to save RGB")
frame_count = int(os.environ.get("FRAME_COUNT", "1"))
if not 1 <= frame_count <= 20:
    raise ValueError("FRAME_COUNT must be 1–20")
frames = [{"path": "mesh_rgb.png", "stamp": rgb.header.stamp.to_sec()}]
condition = threading.Condition()
latest_frame = [None]
def on_frame(msg):
    with condition:
        latest_frame[0] = msg
        condition.notify_all()
subscriber = rospy.Subscriber("/camera/rgb/image_raw", Image, on_frame, queue_size=1)
previous_stamp = rgb.header.stamp.to_nsec()
for index in range(1, frame_count):
    time.sleep(.4)
    deadline = time.monotonic() + 15
    with condition:
        while (latest_frame[0] is None or latest_frame[0].header.stamp.to_nsec() <= previous_stamp) and time.monotonic() < deadline:
            condition.wait(timeout=.2)
        frame = latest_frame[0]
    if frame is None or frame.header.stamp.to_nsec() <= previous_stamp:
        raise RuntimeError("camera did not deliver a distinct fresh frame")
    previous_stamp = frame.header.stamp.to_nsec()
    name = "frame_%02d.png" % index
    if not cv2.imwrite(str(out / name), bridge.imgmsg_to_cv2(frame, desired_encoding="bgr8")):
        raise RuntimeError("failed to save " + name)
    frames.append({"path": name, "stamp": frame.header.stamp.to_sec()})
metadata = {"rgb_stamp": rgb.header.stamp.to_sec(), "depth_stamp": depth.header.stamp.to_sec(),
            "scan_stamp": scan.header.stamp.to_sec(), "rgb_size": [rgb.width, rgb.height],
            "person_position": [person.pose.position.x, person.pose.position.y, person.pose.position.z],
            "person_spawned": person.success, "robot_spawned": robot.success,
            "frames": frames, "note": "snapshot only; image, depth, and scan are not synchronized"}
if actor.success:
    metadata["actor_position"] = [actor.pose.position.x, actor.pose.position.y, actor.pose.position.z]
(out / "capture.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(json.dumps(metadata, indent=2))
