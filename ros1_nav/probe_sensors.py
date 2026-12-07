#!/usr/bin/env python3
"""静止起点的相机、深度、激光和 TF/仿真时间核验。"""
import json
import math
import threading
from pathlib import Path
import time

import cv2
import message_filters
import numpy as np
import rospy
import tf2_ros
from cv_bridge import CvBridge
from gazebo_msgs.srv import GetModelState
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from tf.transformations import euler_from_quaternion, quaternion_matrix

rospy.init_node("stage1_sensor_probe", anonymous=True)
rospy.wait_for_service("/gazebo/get_model_state", timeout=30)
get_model = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    person = get_model("static_person", "world")
    if person.success:
        break
    time.sleep(0.1)
else:
    raise SystemExit("person model was not spawned")
time.sleep(1)
buffer = tf2_ros.Buffer()
listener = tf2_ros.TransformListener(buffer)
bridge = CvBridge()
paired = []
ready = threading.Event()
rgb_sub = message_filters.Subscriber("/camera/rgb/image_raw", Image)
depth_sub = message_filters.Subscriber("/camera/depth/image_raw", Image)
scan_sub = message_filters.Subscriber("/scan", LaserScan)
sync = message_filters.ApproximateTimeSynchronizer([rgb_sub, depth_sub, scan_sub], queue_size=15, slop=0.05)
def on_pair(rgb, depth, laser):
    if not ready.is_set():
        paired.append((rgb, depth, laser))
        ready.set()
sync.registerCallback(on_pair)
if not ready.wait(30):
    raise SystemExit("synchronized RGB/depth/scan not received")
rgb_msg, depth_msg, scan = paired[0]
info = rospy.wait_for_message("/camera/rgb/camera_info", CameraInfo, timeout=30)
deadline = time.monotonic() + 15
while time.monotonic() < deadline:
    try:
        transform = buffer.lookup_transform("camera_optical_frame", "map", rgb_msg.header.stamp, rospy.Duration(0.2))
        laser_tf = buffer.lookup_transform("base_footprint", scan.header.frame_id, scan.header.stamp, rospy.Duration(0.2))
        laser_world_tf = buffer.lookup_transform("map", scan.header.frame_id, scan.header.stamp, rospy.Duration(0.2))
        break
    except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
        time.sleep(0.1)
else:
    raise SystemExit("TF not available")
rgb = bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
depth = bridge.imgmsg_to_cv2(depth_msg, "32FC1")
cv2.imwrite("/tmp/stage1_rgb.png", rgb)
q, t = transform.transform.rotation, transform.transform.translation
m = quaternion_matrix([q.x, q.y, q.z, q.w])
person_x, person_y = person.pose.position.x, person.pose.position.y
point = m.dot(np.array([person_x, person_y, 1.12, 1.0]))[:3] + np.array([t.x, t.y, t.z])
u = int(round(info.K[0] * point[0] / point[2] + info.K[2]))
v = int(round(info.K[4] * point[1] / point[2] + info.K[5]))
x0, x1 = max(0, u - 25), min(rgb.shape[1], u + 26)
y0, y1 = max(0, v - 35), min(rgb.shape[0], v + 36)
roi = rgb[y0:y1, x0:x1].astype(np.int16)
blue = (roi[:, :, 0] > roi[:, :, 1] + 25) & (roi[:, :, 0] > roi[:, :, 2] + 25) & (roi[:, :, 0] > 40)
region_depth = depth[y0:y1, x0:x1]
with np.errstate(invalid="ignore"):
    valid = blue & np.isfinite(region_depth) & (region_depth > 0)
median_depth = float(np.median(region_depth[valid])) if valid.any() else None
laser_q = laser_world_tf.transform.rotation
laser_roll, laser_pitch, laser_yaw = euler_from_quaternion((laser_q.x, laser_q.y, laser_q.z, laser_q.w))
laser_t = laser_world_tf.transform.translation
dx, dy = person_x - laser_t.x, person_y - laser_t.y
person_angle = (math.atan2(dy, dx) - laser_yaw + math.pi) % (2 * math.pi) - math.pi
expected_laser = math.hypot(dx, dy) - 0.20
ranges = []
for i, value in enumerate(scan.ranges):
    angle = (scan.angle_min + i * scan.angle_increment + math.pi) % (2 * math.pi) - math.pi
    if abs(angle - person_angle) < 0.12 and math.isfinite(value) and scan.range_min <= value <= scan.range_max:
        ranges.append(value)
laser_min = min(ranges) if ranges else None
sim_now = rospy.Time.now().to_sec()
result = {"rgb_shape": list(rgb.shape), "depth_shape": list(depth.shape),
          "rgb_encoding": rgb_msg.encoding, "depth_encoding": depth_msg.encoding,
          "projected_person_pixel": [u, v], "projected_person_depth_m": float(point[2]),
          "blue_person_pixels": int(blue.sum()), "person_blue_depth_median_m": median_depth,
          "laser_person_sector_min_m": laser_min, "laser_frame": scan.header.frame_id,
          "expected_person_surface_range_m": expected_laser,
          "laser_tf_base_xy": [laser_tf.transform.translation.x, laser_tf.transform.translation.y],
          "laser_pitch_rad": laser_pitch,
          "rgb_time": rgb_msg.header.stamp.to_sec(), "depth_time": depth_msg.header.stamp.to_sec(),
          "scan_time": scan.header.stamp.to_sec(), "sim_time": sim_now,
          "rgb_depth_skew_s": abs(rgb_msg.header.stamp.to_sec() - depth_msg.header.stamp.to_sec()),
          "rgb_scan_skew_s": abs(rgb_msg.header.stamp.to_sec() - scan.header.stamp.to_sec()),
          "clock_nonzero": sim_now > 0, "tf_available": True, "rgb_path": "/tmp/stage1_rgb.png"}
result["pass"] = bool(0 <= u < rgb.shape[1] and 0 <= v < rgb.shape[0] and blue.sum() >= 20
                      and median_depth is not None and abs(median_depth - point[2]) < 0.6
                      and laser_min is not None and abs(laser_min - expected_laser) < 0.15
                      and abs(laser_roll) < 0.05 and abs(laser_pitch) < 0.05 and result["clock_nonzero"] and result["rgb_depth_skew_s"] < 0.05
                      and result["rgb_scan_skew_s"] < 0.05)
print(json.dumps(result, indent=2), flush=True)
Path("/tmp/stage1_sensor_probe.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
raise SystemExit(0 if result["pass"] else 1)
