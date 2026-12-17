#!/usr/bin/env python3
"""Test accepted mock direction + real Gazebo RGB-D/TF geometry, no live VLM or feedback."""
import json
import math
import time
from pathlib import Path
import rospy
from gazebo_msgs.msg import ModelStates
from std_msgs.msg import String

rospy.init_node("stage3b_rgbd_acceptance", anonymous=True)
test_pub = rospy.Publisher("/social_nav/test_cognition", String, queue_size=5)
events, position = [], [None]


def status(msg):
    try:
        events.append(json.loads(msg.data))
    except ValueError:
        pass


def models(msg):
    if "static_person" in msg.name:
        p = msg.pose[msg.name.index("static_person")].position
        position[0] = [p.x, p.y]


rospy.Subscriber("/social_nav/projection_status", String, status, queue_size=30)
rospy.Subscriber("/gazebo/model_states", ModelStates, models, queue_size=1)
result = {"simulation_only": True, "decision_source": "mock", "geometry_source": "Gazebo RGB-D and TF", "failures": []}
try:
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline and (not test_pub.get_num_connections() or position[0] is None):
        time.sleep(.1)
    if not test_pub.get_num_connections() or position[0] is None:
        raise RuntimeError("test or model subscriptions unavailable")
    fault = {"intent": "SLOW_DOWN", "result_fields": {"direction": "RIGHT", "person_count": 1,
        "persons": [{"xyxy": [138, 24, 245, 239], "confidence": .92, "position": "中"}],
        "clip_top1": "走廊单人迎面", "clip_margin": .08, "cache_gate": None}}
    for _ in range(4):
        test_pub.publish(String(data=json.dumps({"fault": fault})))
        time.sleep(.1)
    deadline = time.monotonic() + 35
    while time.monotonic() < deadline:
        event = next((e for e in events if e.get("event") == "projected" and e.get("geometry_source") == "rgbd"), None)
        if event:
            break
        time.sleep(.1)
    if not event:
        raise RuntimeError("no RGB-D projection accepted")
    estimated = event["person_xy"]
    distance = math.hypot(estimated[0] - position[0][0], estimated[1] - position[0][1])
    if distance > .55:
        raise RuntimeError("RGB-D point too far from static collision ground truth: %.3f" % distance)
    result.update(estimated_person_xy=estimated, static_collision_center_xy=position[0], error_m=distance,
                  projected_event=event)
except Exception as exc:
    result["failures"].append(str(exc))
finally:
    result["events"] = events
    result["passed"] = not result["failures"]
    Path("/workspace/output/rgbd_projection_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
raise SystemExit(0 if result["passed"] else 1)
