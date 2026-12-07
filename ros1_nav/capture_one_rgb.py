#!/usr/bin/env python3
"""Grab one RGB frame after Stage2 world is up; for YOLO domain checks."""
import json
from pathlib import Path

import cv2
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

rospy.init_node("capture_one_rgb", anonymous=True)
msg = rospy.wait_for_message("/camera/rgb/image_raw", Image, timeout=40)
image = CvBridge().imgmsg_to_cv2(msg, desired_encoding="bgr8")
out = Path("/workspace/output")
out.mkdir(parents=True, exist_ok=True)
path = out / "rgb.png"
if path.exists():
    raise SystemExit("Refusing to overwrite rgb.png")
if not cv2.imwrite(str(path), image):
    raise SystemExit("failed to write rgb.png")
meta = {"rgb": "rgb.png", "stamp": msg.header.stamp.to_sec(), "size": [msg.width, msg.height]}
(out / "capture_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(json.dumps(meta), flush=True)
