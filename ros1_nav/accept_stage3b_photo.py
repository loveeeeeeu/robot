#!/usr/bin/env python3
"""Photo mapping smoke: mock semantic roles + actual simulated camera/depth/TF."""
import json
import math
import threading
import time
from pathlib import Path
import rospy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from std_msgs.msg import String

rospy.init_node("stage3b_photo_mapping_acceptance", anonymous=True)
test_pub = rospy.Publisher("/social_nav/test_cognition", String, queue_size=5)
nav_pub = rospy.Publisher("/cmd_vel_nav", Twist, queue_size=1)
states, events, humans = [], [], {}
rospy.Subscriber("/social_nav/arbiter_status", String, lambda m: states.append(json.loads(m.data)), queue_size=100)
rospy.Subscriber("/social_nav/projection_status", String, lambda m: events.append(json.loads(m.data)), queue_size=100)


def models(msg):
    for name in ("static_person", "photo_subject"):
        if name in msg.name:
            p = msg.pose[msg.name.index(name)].position
            humans[name] = [p.x, p.y]


rospy.Subscriber("/gazebo/model_states", ModelStates, models, queue_size=1)


def heartbeat():
    while not rospy.is_shutdown():
        try:
            nav_pub.publish(Twist())
        except rospy.ROSException:
            break
        time.sleep(.05)


threading.Thread(target=heartbeat, daemon=True).start()
persons = [{"xyxy": [43, 24, 160, 239], "confidence": .92},
           {"xyxy": [178, 24, 293, 239], "confidence": .92}]
fields = {"direction": "RIGHT", "person_count": 2, "persons": persons, "clip_top1": "双人拍照空旷",
          "clip_margin": .08, "cache_gate": None, "photo_scene": "PHOTO"}
out = {"simulation_only": True, "roles_and_boxes": "mock", "geometry_source": "Gazebo RGB-D and TF",
       "failures": []}


def send(index):
    fault = {"intent": "SLOW_DOWN", "result_fields": {**fields, "photographer_index": index}}
    for _ in range(4):
        test_pub.publish(String(data=json.dumps({"fault": fault}, ensure_ascii=False)))
        time.sleep(.1)


def wait_for(fn, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if fn():
            return True
        time.sleep(.05)
    return False


try:
    if not wait_for(lambda: test_pub.get_num_connections() and len(humans) == 2, 25):
        raise RuntimeError("test or simulated people unavailable")
    send(None)
    if not wait_for(lambda: any(s.get("substate") == "social_projection_stale" for s in states), 20):
        raise RuntimeError("unknown role did not hold")
    cutoff = len(events)
    send(1)
    if not wait_for(lambda: any(e.get("event") == "projected" and e.get("direction") == "PHOTO_BYPASS"
                                and e.get("geometry_source") == "rgbd" for e in events[cutoff:]), 25):
        raise RuntimeError("known role RGB-D photo polygon not projected")
    projected = next(e for e in events[cutoff:] if e.get("event") == "projected" and
                     e.get("direction") == "PHOTO_BYPASS")
    err_photographer = math.dist(projected["photographer_xy"], humans["static_person"])
    err_subject = math.dist(projected["subject_xy"], humans["photo_subject"])
    if max(err_photographer, err_subject) > .55:
        raise RuntimeError("photo role position error too high")
    out.update(projected=projected, role_position_errors_m=[err_photographer, err_subject])
except Exception as exc:
    out["failures"].append(str(exc))
finally:
    out["passed"] = not out["failures"]
    out["events"] = events
    Path("/workspace/output/photo_mapping_result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                                   encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
raise SystemExit(0 if out["passed"] else 1)
