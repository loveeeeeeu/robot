#!/usr/bin/env python3
"""Validate adopted, localized intents and publish a bounded-lifetime social polygon (simulation only)."""
import json
import math
import os
import threading
import time

import rospy
import tf2_ros
from rosgraph_msgs.msg import Clock
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker
from tf.transformations import euler_from_quaternion
from social_projection_geometry import single_person_barrier, photo_barrier, static_clearance_behind
from agent_contract import CONDITIONAL,wait_polygon

rospy.init_node("social_virtual_projection")
lock = threading.Lock()
publisher = rospy.Publisher("/social_nav/virtual_zone", Marker, queue_size=1)
status = rospy.Publisher("/social_nav/projection_status", String, queue_size=10)
hold_pub = rospy.Publisher("/social_nav/social_hold", String, queue_size=2)
tf_buffer = tf2_ros.Buffer()
tf_listener = tf2_ros.TransformListener(tf_buffer)
state = {"episode": None, "epoch": None, "seq": -1, "last_clock": None,
         "current": None, "seen_episodes": set(), "static_map": None}


def map_cb(msg):
    with lock:
        state["static_map"] = msg


def photo_clearance(data):
    grid = state["static_map"]
    if grid is None or grid.header.frame_id.lstrip("/") != "map":
        return None
    try:
        tf = tf_buffer.lookup_transform("map", "odom", rospy.Time(0), rospy.Duration(0))
        q, t = tf.transform.rotation, tf.transform.translation
        roll, pitch, yaw = euler_from_quaternion((q.x, q.y, q.z, q.w))
        if abs(roll) > .05 or abs(pitch) > .05:
            return None
        if not tf.header.stamp.is_zero() and abs((rospy.Time.now() - tf.header.stamp).to_sec()) > .8:
            return None
        def to_map(point):
            x, y = float(point[0]), float(point[1])
            return (t.x + math.cos(yaw) * x - math.sin(yaw) * y,
                    t.y + math.sin(yaw) * x + math.cos(yaw) * y)
        return static_clearance_behind(to_map(data["photographer_xy"]), to_map(data["subject_xy"]), grid)
    except Exception:
        return None


def event(kind, **values):
    status.publish(String(data=json.dumps({"event": kind, "mono": time.monotonic(), **values})))


def clear_locked(reason):
    old = state["current"]
    if old:
        msg = Marker()
        msg.header.frame_id = "odom"
        msg.header.stamp = rospy.Time.now()
        msg.ns, msg.id, msg.action = old["ns"], old["seq"], Marker.DELETE
        publisher.publish(msg)
        state["current"] = None
        event("cleared", reason=reason, episode_id=old["episode"], epoch_id=old["epoch"], request_seq=old["seq"])


def clock_cb(msg):
    sim = msg.clock.to_sec()
    with lock:
        if state["last_clock"] is not None and sim < state["last_clock"] - 1e-6:
            clear_locked("clock_reset")
        state["last_clock"] = sim


def on_request(msg):
    episode, epoch, seq = None, None, None
    try:
        data = json.loads(msg.data)
        episode = str(data["episode_id"])
        epoch, seq = int(data["epoch_id"]), int(data["request_seq"])
        frame_ts, ttl = float(data["frame_sim_ts"]), float(data.get("ttl_s", 2.5))
        if not episode or epoch < 0 or seq < 0 or seq > 2147483647 or not 0 < ttl <= 2.5:
            raise ValueError("invalid identity or ttl")
        now = rospy.Time.now().to_sec()
        age = now - frame_ts
        if not math.isfinite(age) or frame_ts <= 0 or age < -.2 or age > 3:
            raise ValueError("frame_stale")
        with lock:
            if episode != state["episode"]:
                if episode in state["seen_episodes"]:
                    raise ValueError("old_episode")
                clear_locked("new_episode")
                state.update(episode=episode, epoch=epoch, seq=-1)
                state["seen_episodes"].add(episode)
            elif epoch != state["epoch"]:
                if epoch < state["epoch"]:
                    raise ValueError("old_epoch")
                clear_locked("new_epoch")
                state.update(epoch=epoch, seq=-1)
            if seq <= state["seq"]:
                raise ValueError("old_sequence")
            state["seq"] = seq
            direction = data.get("direction")
            waiting=(direction in CONDITIONAL and data.get("intent")=="STOP"
                     and os.environ.get("STAGE3C_AGENTS")=="true" and data.get("geometry_source")=="rgbd_cv")
            if data.get("adopted") is not True or (not waiting and data.get("intent") != "SLOW_DOWN") or direction == "STRAIGHT":
                clear_locked("no_lateral_intent")
                return
            allowed = {"rgbd", "simulation_ground_truth"}
            if (os.environ.get("STAGE3C_ONCOMING")=="true" or os.environ.get("STAGE3C_AGENTS")=="true") and rospy.get_param("/use_sim_time",False):
                allowed.add("rgbd_cv")
            if os.environ.get("STAGE3B_STATIC_PASSAGE") == "true" and rospy.get_param("/use_sim_time", False):
                allowed.add("rgbd_scan")
            if data.get("frame_id") != "odom" or data.get("geometry_source") not in allowed:
                clear_locked("untrusted_geometry")
                raise ValueError("untrusted_geometry")
            if waiting:
                polygon=wait_polygon(direction,data["kf"],data["profile"])
            elif direction in ("LEFT", "RIGHT"):
                # A 0.55 m disk in the narrow corridor can push the robot into
                # the independent rotation guard. Compare a smaller disk only
                # for the laser-fitted center, with the same 0.65 m evaluator.
                radius = .50 if data["geometry_source"] == "rgbd_scan" else .55
                polygon = single_person_barrier(data["person_xy"], float(data["robot_yaw"]), direction,
                                                 personal_radius=radius)
            elif direction == "PHOTO_BYPASS":
                polygon = photo_barrier(data["photographer_xy"], data["subject_xy"],
                                        personal_radius=.5 if data["geometry_source"] == "rgbd_scan" else None,
                                        subject_extension=float(data.get("subject_extension", 1.0)))
                clearance = photo_clearance(data)
                if clearance is None or clearance < .85:
                    clear_locked("photo_back_unavailable")
                    hold = {"episode_id": episode, "epoch_id": epoch, "request_seq": seq,
                            "frame_sim_ts": frame_ts, "reason": "photo_back_unavailable", "clearance_m": clearance}
                    hold_pub.publish(String(data=json.dumps(hold)))
                    event("social_hold", **hold)
                    return
            else:
                clear_locked("invalid_direction")
                raise ValueError("invalid_direction")
            marker = Marker()
            marker.header.frame_id = "odom"
            marker.header.stamp = rospy.Time.now()
            marker.ns = "%s:%d" % (episode, epoch)
            marker.id = seq
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.lifetime = rospy.Duration.from_sec(ttl)
            marker.scale.x = .02
            marker.color.r, marker.color.a = 1.0, 1.0
            marker.pose.orientation.w = 1.0
            marker.points = [Point(x=x, y=y, z=0.0) for x, y in polygon]
            publisher.publish(marker)
            state["current"] = {"ns": marker.ns, "seq": seq, "episode": episode, "epoch": epoch}
            event("projected", episode_id=episode, epoch_id=epoch, request_seq=seq,
                  direction=direction, geometry_source=data["geometry_source"], ttl_s=ttl, polygon=polygon,
                  person_xy=data.get("person_xy"), photographer_xy=data.get("photographer_xy"),
                  subject_xy=data.get("subject_xy"))
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        event("rejected", reason=str(exc), episode_id=episode, epoch_id=epoch, request_seq=seq)


rospy.Subscriber("/clock", Clock, clock_cb, queue_size=1)
rospy.Subscriber("/map", OccupancyGrid, map_cb, queue_size=1)
rospy.Subscriber("/social_nav/projection_request", String, on_request, queue_size=1)
rospy.spin()
