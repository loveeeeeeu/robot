#!/usr/bin/env python3
"""Controlled mock semantic decision with independent mock A1 and real Gazebo RGB-D."""
import json
import threading
import time
from pathlib import Path
import rospy
from std_msgs.msg import String
from geometry_msgs.msg import Twist

rospy.init_node("stage3b_tracking_acceptance", anonymous=True)
control = rospy.Publisher("/social_nav/test_cognition", String, queue_size=5)
nav = rospy.Publisher("/cmd_vel_nav", Twist, queue_size=1)
states = []
rospy.Subscriber("/social_nav/arbiter_status", String,
                 lambda m: states.append(json.loads(m.data)), queue_size=100)


def heartbeat():
    while not rospy.is_shutdown():
        try:
            nav.publish(Twist())
        except rospy.ROSException:
            break
        time.sleep(.05)


threading.Thread(target=heartbeat, daemon=True).start()
person = {"xyxy": [138, 24, 245, 239], "confidence": .92, "position": "中"}
fields = {"direction": "RIGHT", "person_count": 1, "persons": [person],
          "clip_top1": "走廊单人迎面", "clip_margin": .08, "cache_gate": None}
observe = {k: v for k, v in fields.items() if k != "direction"}
out = {"simulation_only": True, "semantic_source": "mock", "a1_source": "mock",
       "geometry_source": "Gazebo RGB-D and TF", "failures": []}
path = Path("/workspace/output/client.jsonl")


def records():
    if not path.exists():
        return []
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            result.append(json.loads(line))
        except ValueError:
            pass
    return result


def wait_for(fn, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if fn():
            return True
        time.sleep(.05)
    return False


def send(delay):
    fault = {"intent": "SLOW_DOWN", "result_fields": fields, "delay_s": delay,
             "observation_fields": observe}
    for _ in range(4):
        control.publish(String(data=json.dumps({"fault": fault}, ensure_ascii=False)))
        time.sleep(.1)


try:
    if not wait_for(lambda: control.get_num_connections() > 0, 25):
        raise RuntimeError("control subscription unavailable")
    send(0)
    if not wait_for(lambda: any(x.get("event") == "tracking_projection" for x in records()), 25):
        raise RuntimeError("no matching fresh observation projected")
    send(5)
    log = records()
    anchor = next(x for x in log if x.get("event") == "projection_request" and x.get("direction") == "RIGHT")
    if not wait_for(lambda: any(x.get("event") == "tracking_projection" and x["mono"] - anchor["mono"] > 2.5
                                for x in records()), 6):
        raise RuntimeError("fresh A1 did not refresh beyond initial TTL")
    if not wait_for(lambda: any(x.get("substate") == "social_projection_stale" and
                                x.get("wall_monotonic", 0) - anchor["mono"] > 5.5
                                for x in states), 12):
        raise RuntimeError("semantic age limit did not cause hold")
    out["first_projection"] = anchor
    out["tracking_count"] = sum(x.get("event") == "tracking_projection" for x in records())
    out["expired_hold"] = next(x for x in states if x.get("substate") == "social_projection_stale" and
                               x.get("wall_monotonic", 0) - anchor["mono"] > 5.5)
except Exception as exc:
    out["failures"].append(str(exc))
finally:
    out["passed"] = not out["failures"]
    Path("/workspace/output/tracking_result.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                               encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
raise SystemExit(0 if out["passed"] else 1)
