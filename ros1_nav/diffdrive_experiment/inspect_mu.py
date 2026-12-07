#!/usr/bin/env python3
import subprocess
import xml.etree.ElementTree as ET

raw = subprocess.check_output(
    ["python3", "/workspace/ros1_nav/diffdrive_experiment/render_candidate_robot.py"]
)
root = ET.fromstring(raw)
for gazebo in root.findall("gazebo"):
    ref = gazebo.get("reference")
    if not ref:
        continue
    mu1 = gazebo.find("mu1")
    mu2 = gazebo.find("mu2")
    if mu1 is None and mu2 is None:
        continue
    print(
        "%s mu1=%s mu2=%s"
        % (ref, None if mu1 is None else mu1.text, None if mu2 is None else mu2.text)
    )
