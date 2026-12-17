#!/usr/bin/env python3
"""Gazebo fault injection: both maps must apply a zone; expiry must stop; fresh zone may recover."""
import json
import threading
import time
from pathlib import Path

import rospy
from std_msgs.msg import String
from geometry_msgs.msg import Twist
from visualization_msgs.msg import Marker

rospy.init_node("stage3b_projection_lease_test", anonymous=True)
test_pub = rospy.Publisher("/social_nav/test_cognition", String, queue_size=5)
nav_pub = rospy.Publisher("/cmd_vel_nav", Twist, queue_size=1)
states, projections, receipts = [], [], []


def read_json(target):
    def cb(msg):
        try:
            target.append(json.loads(msg.data))
        except ValueError:
            pass
    return cb


def receipt(msg):
    receipts.append({"ns": msg.ns, "seq": msg.id, "frame": msg.header.frame_id, "mono": time.monotonic()})


rospy.Subscriber("/social_nav/arbiter_status", String, read_json(states), queue_size=100)
rospy.Subscriber("/social_nav/projection_status", String, read_json(projections), queue_size=30)
rospy.Subscriber("/social_nav/social_zone_applied", Marker, receipt, queue_size=30)
fields = {"direction": "RIGHT", "person_count": 1,
          "persons": [{"xyxy": [138, 24, 245, 239], "confidence": .92, "position": "中"}],
          "clip_top1": "走廊单人迎面", "clip_margin": .08, "cache_gate": None}
fast = {"fault": {"intent": "SLOW_DOWN", "result_fields": fields}}
slow = {"fault": {"intent": "SLOW_DOWN", "delay_s": 5, "result_fields": fields}}
result = {"simulation_only": True, "decision_source": "mock", "failures": []}


def publish_stationary_nav():
    # No move_base goal is active during this injection; keep nav heartbeat fresh.
    while not rospy.is_shutdown():
        try:
            nav_pub.publish(Twist())
        except rospy.ROSException:
            break
        time.sleep(.05)


threading.Thread(target=publish_stationary_nav, daemon=True).start()


def send(value):
    for _ in range(4):
        test_pub.publish(String(data=json.dumps(value, ensure_ascii=False)))
        time.sleep(.1)


def wait_for(predicate, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(.05)
    return False


try:
    if not wait_for(lambda: test_pub.get_num_connections() > 0, 25):
        raise RuntimeError("test subscriber unavailable")
    send(fast)
    if not wait_for(lambda: any(x.get("event") == "projected" for x in projections)
                    and {"map", "odom"}.issubset({x["frame"] for x in receipts})
                    and any(x.get("substate") == "SLOW_DOWN" for x in states), 30):
        raise RuntimeError("initial zone or both map confirmations unavailable")
    result["initial_receipts"] = receipts[-6:]
    send(slow)
    cutoff = len(states)
    if not wait_for(lambda: any(x.get("substate") == "social_projection_stale"
                                and x.get("v") == 0 and x.get("w") == 0 for x in states[cutoff:]), 20):
        raise RuntimeError("expired zone did not command zero")
    result["expired_hold"] = next(x for x in states[cutoff:] if x.get("substate") == "social_projection_stale")
    cutoff = len(states)
    send(fast)
    if not wait_for(lambda: any(x.get("substate") == "SLOW_DOWN" for x in states[cutoff:]), 25):
        raise RuntimeError("fresh confirmed zone did not recover")
    result["recovered"] = next(x for x in states[cutoff:] if x.get("substate") == "SLOW_DOWN")
    uncertain = {"fault": {"intent": "SLOW_DOWN", "result_fields": {
        "direction": "STRAIGHT", "person_count": 0, "persons": [],
        "clip_top1": "空走廊", "clip_margin": .001, "cache_gate": "clip_margin_below_threshold"}}}
    send(uncertain)
    log_path = Path("/workspace/output/client.jsonl")

    def refreshed_after_uncertain():
        if not log_path.exists():
            return False
        entries = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue  # The background logger may be writing the final line.
        uncertain_seq = [x["request_seq"] for x in entries if x.get("event") == "adopted"
                         and x.get("response", {}).get("cache_gate") == "clip_margin_below_threshold"]
        if not uncertain_seq:
            return False
        later = [x for x in entries if x.get("event") == "request"
                 and x.get("launch_reason") == "projection_refresh"
                 and x.get("request_seq", -1) > uncertain_seq[0]]
        if later:
            result["uncertain_reprobe"] = later[-1]
        return bool(later)

    if not wait_for(refreshed_after_uncertain, 18):
        raise RuntimeError("uncertain empty result did not trigger a fresh observation")
except Exception as exc:
    result["failures"].append(str(exc))
finally:
    result.update(projections=projections, receipts=receipts,
                  passed=not result["failures"])
    Path("/workspace/output/projection_lease_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
raise SystemExit(0 if result["passed"] else 1)
