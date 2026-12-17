"""Render TurtleBot3 with Stage2 default active-wheel friction; optional experimental plugin."""
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

raw = subprocess.check_output(["xacro", "--inorder", "/workspace/ros1_nav/burger_rgbd.urdf.xacro"])
if os.environ.get("STAGE3C_ONCOMING") == "true" or os.environ.get("STAGE3C_PROBE_FIXTURE")=="true":
    # The simulated end wall is 5 m from the start. Preserve the arbiter's
    # finite-return coverage rule, including when the walking target has passed.
    robot = ET.fromstring(raw)
    laser = robot.find(".//ray/range/max")
    if laser is None:
        raise RuntimeError("missing Gazebo ray sensor")
    laser.text = "6.0"
    raw = ET.tostring(robot,encoding="utf-8")
if os.environ.get("STAGE3B_CAMERA_PROP") == "true":
    camera_robot = ET.fromstring(raw)
    camera = camera_robot.find(".//sensor[@name='rgbd_sensor']/camera")
    camera.find("horizontal_fov").text = "1.55"
    camera.find("image/width").text = "640"
    camera.find("image/height").text = "480"
    raw = ET.tostring(camera_robot, encoding="utf-8")
old = b"libgazebo_ros_diff_drive.so"
new = b"libsocial_nav_diffdrive_candidate.so"
if os.environ.get("EXPERIMENT_DIFFDRIVE") == "1":
    if raw.count(old) != 1:
        raise RuntimeError("expected exactly one upstream differential drive plugin")
    raw = raw.replace(old, new)

# Active drive wheels only. Caster stays at TurtleBot3 stock μ=0.1.
# Default 0.8 is a Gazebo contact realism fix (rubber-on-floor order of magnitude),
# not a hardware tire calibration claim. Set STAGE_WHEEL_MU=0.1 to reproduce stock slip.
mu_raw = os.environ.get("STAGE_WHEEL_MU", os.environ.get("EXPERIMENT_WHEEL_MU", "0.8"))
if mu_raw not in ("", "stock", "none"):
    value = float(mu_raw)
    if not 0.0 < value <= 2.0:
        raise ValueError("wheel friction must be between 0 and 2")
    root = ET.fromstring(raw)
    count = 0
    for gazebo in root.findall("gazebo"):
        if gazebo.get("reference") in ("wheel_left_link", "wheel_right_link"):
            for name in ("mu1", "mu2"):
                node = gazebo.find(name)
                if node is None:
                    raise RuntimeError("missing wheel friction field " + name)
                node.text = str(value)
            count += 1
    if count != 2:
        raise RuntimeError("expected two wheel friction specifications")
    raw = ET.tostring(root, encoding="utf-8")

sys.stdout.buffer.write(raw)
