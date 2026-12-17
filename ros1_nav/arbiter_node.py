#!/usr/bin/env python3
"""Gazebo 手动意图仲裁：控制循环不请求网络；不适用于实机。"""
import copy
import json
import math
import threading
import time

import rospy
import tf2_ros
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf.transformations import euler_from_quaternion

from arbiter_core import ArbiterCore, scan_sectors, sensor_stamp_reason
from projection_lease import projection_hold

rospy.init_node("social_command_arbiter")
lock = threading.RLock()
core = ArbiterCore()
worker = None
data = {"scan": None, "odom": None, "nav": None, "scan_at": None, "odom_at": None, "nav_at": None,
        "faults": set(), "clock_at": None, "clock_sim": None, "social_hold": None}
pub = rospy.Publisher("/cmd_vel_arbiter", Twist, queue_size=1)
status = rospy.Publisher("/social_nav/arbiter_status", String, queue_size=5)
buffer = tf2_ros.Buffer()
listener = tf2_ros.TransformListener(buffer)


def receive(key):
    def cb(msg):
        with lock:
            if key not in data["faults"]:
                if key + "_stamp" in data["faults"] and key in {"scan", "odom"} and data["clock_sim"] is not None:
                    msg = copy.deepcopy(msg)
                    msg.header.stamp = rospy.Time.from_sec(max(0.001, data["clock_sim"] - 5.0))
                data[key] = msg
                data[key + "_at"] = time.monotonic()
    return cb


def on_clock(msg):
    with lock:
        sim = msg.clock.to_sec()
        if data["clock_sim"] is None or sim != data["clock_sim"]:
            data["clock_at"] = time.monotonic()
        data["clock_sim"] = sim
        if worker is not None:
            worker.on_clock(sim)


def on_intent(msg):
    if worker is not None:
        return  # manual input must not bypass cognition freshness gates
    try:
        item = json.loads(msg.data)
        with lock:
            core.apply_intent(item["speed"], float(item.get("ttl_sec", 3.0)), time.monotonic())
    except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
        rospy.logwarn("discarding invalid manual intent: %s", exc)


def on_fault(msg):
    # 实验注入只中断仲裁层对输入的接收，原始 ROS 话题仍可供 move_base 使用。
    try:
        item = json.loads(msg.data)
        with lock:
            data["faults"] = set(item.get("drop", [])) & {"scan", "odom", "nav", "scan_stamp", "odom_stamp"}
    except (ValueError, TypeError):
        rospy.logwarn("invalid test fault command")


def on_social_hold(msg):
    """Simulation-only latched social hold; cannot publish commands directly."""
    try:
        item = json.loads(msg.data)
        frame_ts = float(item["frame_sim_ts"])
        if item.get("reason") != "photo_back_unavailable" or not math.isfinite(frame_ts):
            return
        with lock:
            sim = data["clock_sim"]
            if sim is None or frame_ts <= 0 or sim - frame_ts > 3.0 or sim - frame_ts < -.2:
                return
            if worker is not None and (item.get("episode_id") != worker.gate.episode_id or
                                       int(item.get("epoch_id", -1)) != worker.gate.epoch_id):
                return
            data["social_hold"] = item
    except (ValueError, TypeError, KeyError):
        rospy.logwarn("invalid social hold")


if rospy.get_param("~cognition_enabled", False):
    from cognitive_worker import CognitiveWorker
    worker = CognitiveWorker(core, data, lock, tf_buffer=buffer)

from rosgraph_msgs.msg import Clock
rospy.Subscriber("/scan", LaserScan, receive("scan"), queue_size=1)
rospy.Subscriber("/odom", Odometry, receive("odom"), queue_size=1)
rospy.Subscriber("/cmd_vel_nav", Twist, receive("nav"), queue_size=1)
rospy.Subscriber("/clock", Clock, on_clock, queue_size=1)
rospy.Subscriber("/social_nav/manual_intent", String, on_intent, queue_size=2)
rospy.Subscriber("/social_nav/test_fault", String, on_fault, queue_size=1)
if rospy.get_param("~social_hold_enabled", False):
    rospy.Subscriber("/social_nav/social_hold", String, on_social_hold, queue_size=1)


def safety(snapshot, now):
    if snapshot["clock_at"] is None or now - snapshot["clock_at"] > 0.8:
        return "clock_stalled", None
    for name, max_age in (("scan", 0.8), ("odom", 0.8), ("nav", 0.8)):
        if snapshot[name + "_at"] is None or now - snapshot[name + "_at"] > max_age:
            return name + "_stale", None
    scan, odom, nav = snapshot["scan"], snapshot["odom"], snapshot["nav"]
    for name, msg, max_age in (("scan", scan, 0.8), ("odom", odom, 0.8)):
        stamp_problem = sensor_stamp_reason(snapshot["clock_sim"], msg.header.stamp.to_sec(), max_age)
        if stamp_problem:
            return name + "_stamp_" + stamp_problem, None
    if not scan.header.frame_id:
        return "scan_frame_missing", None
    try:
        trans = buffer.lookup_transform("base_footprint", scan.header.frame_id, rospy.Time(0), rospy.Duration(0))
        world_trans = buffer.lookup_transform("map", scan.header.frame_id, rospy.Time(0), rospy.Duration(0))
    except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
        return "scan_tf_missing", None
    tf_stamp_problem = sensor_stamp_reason(snapshot["clock_sim"], world_trans.header.stamp.to_sec(), 0.8)
    if tf_stamp_problem:
        return "scan_tf_stamp_" + tf_stamp_problem, None
    world_q = world_trans.transform.rotation
    roll, pitch, _ = euler_from_quaternion((world_q.x, world_q.y, world_q.z, world_q.w))
    if not math.isfinite(roll) or not math.isfinite(pitch) or abs(roll) > 0.12 or abs(pitch) > 0.12:
        return "scan_plane_tilted_or_invalid", None
    q = trans.transform.rotation
    yaw = euler_from_quaternion((q.x, q.y, q.z, q.w))[2]
    sectors = scan_sectors(scan, tx=trans.transform.translation.x, ty=trans.transform.translation.y, yaw=yaw)
    if not math.isfinite(odom.twist.twist.linear.x):
        return "odom_velocity_invalid", sectors
    direction = "rear" if nav.linear.x < -1e-4 or odom.twist.twist.linear.x < -1e-4 else "front"
    nearest = sectors[direction + "_min"]
    if nearest is None:
        return direction + "_coverage_insufficient", sectors
    # 仿真参数：半径、余量、反应时间、减速度均尚未在实机标定。
    speed = max(abs(odom.twist.twist.linear.x), abs(nav.linear.x))
    stop_distance = 0.105 + 0.12 + speed * 0.30 + speed * speed / (2 * 0.35)
    if nearest < stop_distance:
        return direction + "_obstacle", sectors
    if abs(nav.angular.z) > 1e-4 or abs(core.last_w) > 1e-4:
        if sectors["all_min"] is None or sectors["all_coverage"] < 0.20:
            return "rotation_coverage_insufficient", sectors
        if sectors["all_min"] < 0.20:
            return "rotation_sweep_obstacle", sectors
    if snapshot.get("social_hold") is not None:
        return "social_blocked_hold", sectors
    if projection_hold(snapshot.get("projection_lease"), now):
        return "social_projection_stale", sectors
    return None, sectors


last = time.monotonic()
try:
    while not rospy.is_shutdown():
        now = time.monotonic()
        with lock:
            snapshot = dict(data)
        reason, sectors = safety(snapshot, now)
        nav = snapshot["nav"] or Twist()
        with lock:
            recovery = "normal"
            pending_cap = 0.
            if worker:
                worker.update_liveness(now)
                if not worker.dynamic_mode:
                    worker.update_stop_release(now, sectors, reason)
                recovery = worker.recovery(now,reason,sectors)
                if worker.core.abort_latched and worker.projection_enabled and reason=="social_projection_stale":
                    reason="ABORT_SERVICE_LOST"
                if recovery=="abort":
                    reason="ABORT_TRACKING" if worker.dynamic_mode else "ABORT_REFRESH"
                elif recovery=="wait" and not reason:
                    reason="tracking_unavailable"
                elif recovery=="crawl" and reason=="social_projection_stale":
                    reason=None
                    core.hold_for_uncertainty(now)
                elif (recovery=="normal" and reason=="social_projection_stale" and worker.dynamic_mode
                      and worker.pilot.action and nav.linear.x>=0):
                    pending_cap=worker.pilot.action.approach(now)
                    if pending_cap>0:
                        reason=None
            scale=min(1.,pending_cap/nav.linear.x) if pending_cap and nav.linear.x>0 else 1.
            result = core.tick(now, now - last, scale*nav.linear.x, scale*nav.angular.z, reason)
            if pending_cap and result["state"]=="NORMAL_NAV":
                result["substate"]="PROJECTION_PENDING"
            if recovery=="crawl" and not reason:
                result["substate"]="REFRESH_PROBE"
            correlation = ({"episode_id": worker.gate.episode_id, "epoch_id": worker.gate.epoch_id,
                            "request_seq": worker.gate.latest_applied_seq} if worker else None)
            clear_count = core.clear_count
        msg = Twist()
        msg.linear.x, msg.angular.z = result["v"], result["w"]
        pub.publish(msg)
        status.publish(String(data=json.dumps({"wall_monotonic": now, "sim_time": snapshot["clock_sim"],
                                               "state": result["state"], "substate": result["substate"],
                                               "v": result["v"], "w": result["w"], "sectors": sectors,
                                               "correlation": correlation, "clear_count": clear_count})))
        if worker:
            worker.note_control(result, sectors)
            worker.record("control", **correlation, sim_time=snapshot["clock_sim"], **result)
        last = now
        time.sleep(max(0.0, 0.05 - (time.monotonic() - now)))
finally:
    pub.publish(Twist())
