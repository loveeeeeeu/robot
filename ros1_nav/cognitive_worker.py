"""ROS simulation client; a single worker owns HTTP, all arbitration remains local."""
import base64
import json
import math
import os
import queue
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import rospy
import tf2_ros
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import OccupancyGrid
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from visualization_msgs.msg import Marker
from tf.transformations import euler_from_quaternion, quaternion_matrix

from attribution import ExecutionWindow, summarize_window
from decision_gate import DecisionGate
from stop_evidence import demote_stop_if_unproven
from stop_release import StopReleaseMonitor
from vlm_request_policy import VlmRequestPolicy
from arbiter_core import scan_sectors
from reprobe_filter import all_near_returns_match_static, should_suppress_alignment_reprobe, defer_final_approach
from rgbd_projection import person_optical_point
from projection_lease import ProjectionLease, projection_hold
from dynamic_track import RefreshBudget, probe_clear
from door_recovery import abort_limit_s
from tracking_guard import refresh_allowed, bounded_refresh_ttl
from static_passage import associate, fit_cylinders, passed, check_static_track
from social_projection_geometry import static_clearance_behind


def _param_bool(name, default=False):
    value = rospy.get_param(name, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


class CognitiveWorker:
    def __init__(self, core, data, lock, tf_buffer=None):
        self.core, self.data, self.lock = core, data, lock
        self.tf_buffer = tf_buffer
        self.static_map = None
        self.goal = None
        self.approach_start = None
        self.url = rospy.get_param("~cognition_url", "http://host.docker.internal:8765/decide")
        feedback_url = rospy.get_param("~cognition_feedback_url", "")
        if feedback_url:
            self.feedback_url = str(feedback_url)
        elif self.url.endswith("/decide"):
            self.feedback_url = self.url[: -len("/decide")] + "/feedback"
        else:
            self.feedback_url = ""
        self.feedback_enabled = _param_bool("~feedback_enabled", bool(self.feedback_url))
        self.exec_window = None
        self._last_odom_v = 0.0
        self.gate = DecisionGate(
            rospy.get_param("~episode_id", "stage2"),
            max_mono_age=float(rospy.get_param("~gate_max_mono_age", 3.0)),
            max_sim_age=float(rospy.get_param("~gate_max_sim_age", 3.0)),
            static_mono_age=float(rospy.get_param("~gate_static_mono_age", 7.0)),
            static_sim_age=float(rospy.get_param("~gate_static_sim_age", 7.0)),
        )
        self.latest_frame = None
        self.frame_received = None
        self.latest_depth = None
        self.depth_received = None
        self.camera_info = None
        self.projection_enabled = _param_bool("~social_projection_enabled", False)
        self.photo_projection_enabled = self.projection_enabled and _param_bool("~photo_projection_enabled", False)
        self.fast_refresh_enabled = self.projection_enabled and _param_bool("~fast_projection_refresh", False)
        self.tracking_anchor = None
        self.projection_lease = ProjectionLease()
        self.fixture_mode = self.projection_enabled and os.environ.get("STAGE3B_STATIC_PASSAGE") == "true"
        self.dynamic_mode = os.environ.get("STAGE3C_ONCOMING") == "true" or (
            self.fast_refresh_enabled and os.environ.get("STAGE3C_AGENTS")=="true")
        self.pure = os.environ.get("STAGE3C_PURE")=="true"
        if self.pure and not rospy.get_param("/use_sim_time",False):
            raise ValueError("baseline is simulation only")
        if self.pure:
            self.dynamic_mode=self.fast_refresh_enabled=self.fixture_mode=False
        if self.dynamic_mode and os.environ.get("STAGE3C_AGENTS")=="true":
            self.fast_refresh_enabled=False
        self.budget = None
        self.pilot = None
        if self.dynamic_mode:
            if (not self.projection_enabled or self.fast_refresh_enabled or self.fixture_mode
                    or self.feedback_enabled or not rospy.get_param("/use_sim_time", False)):
                raise ValueError("oncoming pilot requires exclusive, read-only Gazebo projection")
            self.projection_lease.required = True
            self.core.slow_cap = .17
        elif self.fast_refresh_enabled and rospy.get_param("/use_sim_time", False):
            self.budget = RefreshBudget()
            self.budget_state = "normal"
            # Fault fixture starts with an expired lease, never with free navigation.
            if os.environ.get("STAGE3C_PROBE_FIXTURE")=="true":
                self.projection_lease.required = True
        self.passage = None
        if self.fixture_mode:
            if self.fast_refresh_enabled or not rospy.get_param("/use_sim_time", False):
                raise ValueError("static passage requires simulation and an exclusive tracker")
            self.projection_lease.required = True
        self.pending_projection_window = None
        self.data["projection_lease"] = self.projection_lease.snapshot()
        self.simulation_judge_enabled = _param_bool("~simulation_social_judge_enabled", False)
        self.sim_people = None
        self.sim_people_at = None
        self.sim_alignment_ok = False
        self.sim_alignment_at = None
        self.projection_pub = rospy.Publisher("/social_nav/projection_request", String, queue_size=1) if self.projection_enabled else None
        self.seq = 0
        self.last_clear_frame = None
        self.last_valid = None
        self.epoch_started = time.monotonic()
        self.test_fault = {}
        self.freeze_frame = False
        self.bridge = CvBridge()
        self.log_queue = queue.Queue(maxsize=4000)
        self.log_path = rospy.get_param("~cognition_log", "/tmp/cognitive_client.jsonl")
        self.frame_dir = rospy.get_param("~frame_output_dir", "")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.test_enabled = _param_bool("~test_enabled", False)
        self.policy = VlmRequestPolicy(
            mode=str(rospy.get_param("~vlm_policy", "combo")),
            min_interval_s=float(rospy.get_param("~vlm_min_interval_s", 2.0)),
            reuse_fresh_s=float(rospy.get_param("~vlm_reuse_fresh_s", 2.0)),
            reuse_stop=_param_bool("~vlm_reuse_stop", False),
            strict_social_need=_param_bool("~vlm_strict_social_need", True),
            empty_reprobe_s=float(rospy.get_param("~vlm_empty_reprobe_s", 6.0)),
            skip_untrusted_empty_reprobe=_param_bool("~vlm_skip_untrusted_empty_reprobe", True),
            laser_reprobe_m=float(rospy.get_param("~vlm_laser_reprobe_m", 1.2)),
        )
        self.preemptive_slow_ttl = float(rospy.get_param("~preemptive_slow_ttl_s", 2.5))
        self.stop_require_evidence = _param_bool("~stop_require_evidence", True)
        self.stop_near_m = float(rospy.get_param("~stop_laser_near_m", 1.2))
        self.clear_on_no_social = _param_bool("~clear_on_no_social", True)
        self.stop_release_enabled = _param_bool("~stop_release_enabled", True)
        self.stop_release = StopReleaseMonitor(
            wait_s=float(rospy.get_param("~stop_release_wait_s", 3.5)),
            gesture_wait_s=float(rospy.get_param("~stop_release_gesture_wait_s", 12.0)),
            side_clear_m=float(rospy.get_param("~stop_release_side_clear_m", 0.45)),
            hold_s=float(rospy.get_param("~stop_release_hold_s", 15.0)),
        )
        self.gesture_release_cap = float(rospy.get_param("~stop_release_gesture_cap", 0.04))
        # 采纳后至少执行这么久才允许因「无社交需求」结算窗口，避免零采样窗口。
        self.min_window_s = float(rospy.get_param("~exec_window_min_s", 2.0))
        self.anomaly_proxemics_m = float(rospy.get_param("~anomaly_proxemics_m", 0.55))
        if not self.pure and not (self.dynamic_mode and os.environ.get("STAGE3C_DOOR_CONFLICT")=="true"
                                  and os.environ.get("STAGE3C_AGENTS")=="true"
                                  and os.environ.get("STAGE3C_LAYOUT")=="door"):
            self.core.hold_for_uncertainty(time.monotonic(), stop=not self.dynamic_mode)
        rospy.Subscriber("/camera/rgb/image_raw", Image, self.on_frame, queue_size=1, buff_size=2**22)
        if self.projection_enabled:
            rospy.Subscriber("/camera/depth/image_raw", Image, self.on_depth, queue_size=1, buff_size=2**22)
            rospy.Subscriber("/camera/rgb/camera_info", CameraInfo, self.on_camera_info, queue_size=1)
            rospy.Subscriber("/social_nav/projection_status", String, self.on_projection_status, queue_size=10)
            rospy.Subscriber("/social_nav/social_zone_applied", Marker, self.on_projection_applied, queue_size=10)
        if self.simulation_judge_enabled:
            rospy.Subscriber("/gazebo/model_states", ModelStates, self.on_model_states, queue_size=1)
            threading.Thread(target=self.sim_alignment_loop, daemon=True).start()
        rospy.Subscriber("/map", OccupancyGrid, self.on_map, queue_size=1)
        rospy.Subscriber("/move_base/current_goal", PoseStamped, self.on_goal, queue_size=1)
        if self.test_enabled:
            rospy.Subscriber("/social_nav/test_cognition", String, self.on_test, queue_size=1)
        threading.Thread(target=self.log_loop, daemon=True).start()
        if self.dynamic_mode or self.budget:
            from dynamic_pilot import Pilot
            self.pilot = Pilot(self,self.dynamic_mode)
            self.pilot.start()
        if not self.dynamic_mode and not self.pure:
            threading.Thread(target=self.run, daemon=True).start()
        if self.fast_refresh_enabled:
            threading.Thread(target=self.fast_refresh_loop, daemon=True).start()
        self.record(
            "policy_config",
            static_passage=self.fixture_mode,
            mode=self.policy.mode,
            min_interval_s=self.policy.min_interval_s,
            reuse_fresh_s=self.policy.reuse_fresh_s,
            reuse_stop=self.policy.reuse_stop,
            strict_social_need=self.policy.strict_social_need,
            empty_reprobe_s=self.policy.empty_reprobe_s,
            skip_untrusted_empty_reprobe=self.policy.skip_untrusted_empty_reprobe,
            laser_reprobe_m=self.policy.laser_reprobe_m,
            stop_require_evidence=self.stop_require_evidence,
            clear_on_no_social=self.clear_on_no_social,
            preemptive_slow_ttl_s=self.preemptive_slow_ttl,
            stop_release_enabled=self.stop_release_enabled,
            stop_release_wait_s=self.stop_release.wait_s,
            stop_release_gesture_wait_s=self.stop_release.gesture_wait_s,
            stop_release_gesture_cap=self.gesture_release_cap,
            exec_window_min_s=self.min_window_s,
            anomaly_proxemics_m=self.anomaly_proxemics_m,
            stop_release_side_clear_m=self.stop_release.side_clear_m,
            stop_release_hold_s=self.stop_release.hold_s,
            feedback_enabled=self.feedback_enabled,
            feedback_url=self.feedback_url,
        )

    def record(self, event, **fields):
        try:
            self.log_queue.put_nowait({"event": event, "mono": time.monotonic(), **fields})
        except queue.Full:
            rospy.logerr_throttle(5, "cognition log queue full; records are being dropped")

    def log_loop(self):
        with open(self.log_path, "a", encoding="utf-8") as out:
            while not rospy.is_shutdown():
                try:
                    item = self.log_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                out.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                out.flush()

    def on_frame(self, msg):
        with self.lock:
            if not self.freeze_frame:
                self.latest_frame, self.frame_received = msg, time.monotonic()
            elif self.latest_frame is not None:
                # Test-only: simulate a camera republishing the same stamped image.
                self.frame_received = time.monotonic()

    def on_map(self, msg):
        with self.lock:
            self.static_map = msg

    def on_depth(self, msg):
        with self.lock:
            self.latest_depth, self.depth_received = msg, time.monotonic()

    def on_model_states(self, msg):
        if "static_person" not in msg.name:
            return
        p = msg.pose[msg.name.index("static_person")].position
        subject = None
        if "photo_subject" in msg.name:
            s = msg.pose[msg.name.index("photo_subject")].position
            subject = [s.x, s.y]
        with self.lock:
            self.sim_people = {"person": [p.x, p.y], "subject": subject}
            self.sim_people_at = time.monotonic()

    def check_sim_alignment(self):
        valid = False
        try:
            transform = self.tf_buffer.lookup_transform("map", "odom", rospy.Time(0), rospy.Duration(0))
            t, q = transform.transform.translation, transform.transform.rotation
            roll, pitch, yaw = euler_from_quaternion((q.x, q.y, q.z, q.w))
            values = (t.x, t.y, t.z, roll, pitch, yaw)
            stamp = transform.header.stamp.to_sec()
            now_sim = rospy.Time.now().to_sec()
            valid = (all(math.isfinite(v) for v in values)
                     and max(abs(v) for v in values) < .01
                     and (stamp == 0 or 0 <= now_sim - stamp <= .8))
        except Exception:
            pass
        with self.lock:
            self.sim_alignment_ok, self.sim_alignment_at = valid, time.monotonic()

    def sim_alignment_loop(self):
        # This must not share the HTTP worker: VLM requests can block for seconds.
        while not rospy.is_shutdown():
            self.check_sim_alignment()
            time.sleep(.25)

    def on_camera_info(self, msg):
        with self.lock:
            self.camera_info = msg

    def on_projection_status(self, msg):
        try:
            event = json.loads(msg.data)
            with self.lock:
                if self.projection_lease.confirm(event):
                    self.data["projection_lease"] = self.projection_lease.snapshot()
                    confirmed = self.projection_lease.pending is None and self.projection_lease.deadline is not None
                else:
                    confirmed = False
            if confirmed:
                self.record("projection_confirmed", episode_id=event.get("episode_id"),
                            epoch_id=event.get("epoch_id"), request_seq=event.get("request_seq"),
                            layers=["map", "odom"])
                self.open_confirmed_projection_window()
            elif event.get("event") == "rejected":
                with self.lock:
                    pending = self.projection_lease.pending
                    if self.budget and pending and pending[:3] == (
                            event.get("episode_id"),event.get("epoch_id"),event.get("request_seq")):
                        self.budget.fail(pending[2])
                self.record("projection_rejected", episode_id=event.get("episode_id"),
                            epoch_id=event.get("epoch_id"), request_seq=event.get("request_seq"),
                            reason=event.get("reason"))
            elif event.get("event") == "social_hold":
                self.record("photo_blocked", **{k: event.get(k) for k in
                            ("episode_id", "epoch_id", "request_seq", "reason", "clearance_m")})
        except (TypeError, ValueError):
            rospy.logwarn("invalid projection status")

    def on_projection_applied(self, msg):
        if self.dynamic_mode and os.environ.get("STAGE3C_AGENTS")=="true":
            self.record("agent_layer_receipt",namespace=msg.ns,request_seq=msg.id,layer=msg.header.frame_id)
        with self.lock:
            if self.projection_lease.confirm_layer(msg.ns, msg.id, msg.header.frame_id.lstrip("/")):
                self.data["projection_lease"] = self.projection_lease.snapshot()
                confirmed = self.projection_lease.pending is None and self.projection_lease.deadline is not None
            else:
                confirmed = False
        if confirmed:
            self.record("projection_confirmed", namespace=msg.ns, request_seq=msg.id, layers=["map", "odom"])
            self.open_confirmed_projection_window()

    def open_confirmed_projection_window(self):
        with self.lock:
            pending = self.pending_projection_window
            self.pending_projection_window = None
            now = time.monotonic()
            if (pending is None or self.projection_lease.deadline is None
                    or now >= self.projection_lease.deadline or self.core.intent != "SLOW_DOWN"
                    or now >= self.core.intent_until):
                return
            self.open_window(pending["identity"], "SLOW_DOWN", now_mono=now,
                             direction=pending["direction"], heading_yaw=pending["heading_yaw"])

    def scan_transform(self, target, source, stamp):
        # A scan may arrive just before its matching TF. Use a wall-time bound
        # in this worker only, including when /clock is frozen.
        deadline = time.monotonic() + .065
        while True:
            try:
                return self.tf_buffer.lookup_transform(target, source, stamp, rospy.Duration(0))
            except tf2_ros.ExtrapolationException:
                if time.monotonic() >= deadline or rospy.is_shutdown():
                    raise
                time.sleep(.005)

    def scan_centers(self):
        with self.lock:
            scan = self.data.get("scan")
            received = self.data.get("scan_at")
        if scan is None or received is None or time.monotonic() - received > .45:
            raise ValueError("scan_missing")
        stamp = scan.header.stamp
        tf = self.scan_transform("odom", scan.header.frame_id, stamp)
        q, t = tf.transform.rotation, tf.transform.translation
        yaw = euler_from_quaternion((q.x, q.y, q.z, q.w))[2]
        centers = fit_cylinders(scan, (t.x, t.y, yaw))
        if not 0 <= rospy.Time.now().to_sec() - stamp.to_sec() < .45 or time.monotonic() - received > .45:
            raise ValueError("scan_stale")
        return stamp.to_sec(), centers

    def track_passage(self, plan):
        """One static interaction only. Renew from a new scan, never from the clock alone."""
        item = plan["item"].copy()
        try:
            stamp, centers = self.scan_centers()
            if stamp <= plan["stamp"]:
                raise ValueError("duplicate_scan")
            with self.lock:
                if plan is not self.passage or self.gate.latest_applied_seq != item["decision_seq"]:
                    return
                now = time.monotonic()
                if now - plan["started"] > 65 or now - plan["last_match"] > 1.5 or self.core.abort_latched:
                    raise ValueError("tracking_deadline")
                if self.projection_lease.pending is not None:
                    return
                if projection_hold(self.data["projection_lease"], now):
                    raise ValueError("projection_expired")
                if now - self.data["odom_at"] > .4:
                    raise ValueError("odom_stale")
                position = self.pose(self.data["odom"])
                visibility = check_static_track(centers, plan["centers"], position)
                self.seq += 1
                item.update(request_seq=self.seq, frame_sim_ts=stamp)
                if passed(position, plan["centers"], plan["heading"]):
                    self.settle_window("passage_complete", now)
                    self.passage = None
                    self.projection_lease.clear()
                    self.data["projection_lease"] = self.projection_lease.snapshot()
                    self.fixture_mode = False
                    item.update(direction="STRAIGHT")
                    self.record("static_passage_complete", **item)
                else:
                    self.projection_lease.begin(item, item["direction"], "rgbd_scan", now,
                                                item["ttl_s"], preserve_valid=True)
                    self.data["projection_lease"] = self.projection_lease.snapshot()
                    self.core.apply_intent("SLOW_DOWN", item["ttl_s"], now)
                    plan.update(last_match=now, stamp=stamp)
                    self.record("static_scan_refresh", **item, detected_centers=centers, visibility=visibility)
                self.projection_pub.publish(String(data=json.dumps(item, allow_nan=False)))
        except Exception as exc:
            with self.lock:
                if plan is not self.passage:
                    return
                self.record("static_scan_miss", decision_seq=item["decision_seq"],
                            reason=str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
                if time.monotonic() - plan["last_match"] > .9 or str(exc) == "tracking_deadline":
                    self.passage = None
                    self.projection_lease.invalidate()
                    self.data["projection_lease"] = self.projection_lease.snapshot()

    def project_adopted(self, request, frame, depth, camera_info, result):
        """Use only synchronized depth and the same accepted frame; never infer photographer roles."""
        if self.projection_pub is None:
            return False
        item = {k: request[k] for k in ("episode_id", "epoch_id", "request_seq", "frame_sim_ts")}
        item.update(adopted=True, intent=result.get("intent"), direction=result.get("direction", "STRAIGHT"),
                    frame_id="odom", ttl_s=2.5)
        problem = None
        photo_requested = (self.photo_projection_enabled and result.get("person_count") == 2 and
                           (result.get("photo_scene") == "PHOTO" or result.get("clip_top1") in
                            ("双人拍照空旷", "双人拍照贴墙")))
        if photo_requested:
            item["direction"] = "PHOTO_BYPASS"
            try:
                persons = result.get("persons") or []
                photographer = result.get("photographer_index")
                if (result.get("photo_scene") != "PHOTO" or type(photographer) is not int or
                        photographer not in (0, 1) or len(persons) != 2 or
                        any(float(person.get("confidence", 0)) < .5 for person in persons)):
                    raise ValueError("photo_roles_unproven")
                locations = [self.localize_person(frame, depth, camera_info, person) for person in persons]
                if math.hypot(locations[0][0]-locations[1][0], locations[0][1]-locations[1][1]) < .25:
                    raise ValueError("photo_people_not_separated")
                item.update(photographer_xy=locations[photographer], subject_xy=locations[1-photographer],
                            geometry_source="rgbd")
            except Exception as exc:
                problem = str(exc) or type(exc).__name__
                item["direction"] = "STRAIGHT"
        elif item["intent"] == "SLOW_DOWN" and item["direction"] in ("LEFT", "RIGHT"):
            try:
                persons = result.get("persons") or []
                if len(persons) != 1 or float(persons[0].get("confidence", 0)) < .5:
                    raise ValueError("single_confident_person_required")
                point = self.localize_person(frame, depth, camera_info, persons[0])
                item.update(person_xy=point, robot_yaw=float(request["pose"][2]),
                            geometry_source="rgbd")
            except Exception as exc:
                problem = str(exc) or type(exc).__name__
                # A new accepted decision with unavailable geometry invalidates any older polygon.
                item["direction"] = "STRAIGHT"
        elif item["direction"] not in ("LEFT", "RIGHT", "STRAIGHT"):
            problem = "photo_roles_not_established"
            item["direction"] = "STRAIGHT"
        fixture_centers = None
        if self.fixture_mode:
            try:
                if problem or item["intent"] != "SLOW_DOWN" or item["direction"] not in ("LEFT", "RIGHT", "PHOTO_BYPASS"):
                    raise ValueError(problem or "explicit_passage_required")
                keys = ["photographer_xy", "subject_xy"] if photo_requested else ["person_xy"]
                stamp, centers = self.scan_centers()
                fixture_centers = associate(centers, [item[k] for k in keys], .32)
                item.update(zip(keys, fixture_centers))
                item.update(frame_sim_ts=stamp, geometry_source="rgbd_scan", ttl_s=1.5,
                            semantic_frame_sim_ts=request["frame_sim_ts"])
                if photo_requested:
                    item.update(subject_extension=2.0)
            except Exception as exc:
                self.record("static_initial_hold", decision_seq=request["request_seq"],
                            reason=str(exc) if isinstance(exc, ValueError) else type(exc).__name__)
                return True
        with self.lock:
            if (request["episode_id"] != self.gate.episode_id or request["epoch_id"] != self.gate.epoch_id
                    or request["request_seq"] != self.gate.latest_applied_seq):
                return False
            # Projection IDs share the monotonic counter, but differ from the
            # decision ID so a fresh tracker update cannot make an older VLM
            # response invalidate ordering in the costmap.
            self.seq += 1
            item["decision_seq"] = request["request_seq"]
            item["request_seq"] = self.seq
            if photo_requested or (result.get("intent") == "SLOW_DOWN" and result.get("direction") in ("LEFT", "RIGHT")):
                if self.exec_window is not None:
                    self.settle_window("intent_switch", now_mono=time.monotonic())
                self.pending_projection_window = {
                    "identity": {k: request[k] for k in ("episode_id", "epoch_id", "request_seq")},
                    "direction": "PHOTO_BYPASS" if photo_requested else result["direction"],
                    "heading_yaw": request["pose"][2],
                }
                self.projection_lease.begin(item, "PHOTO_BYPASS" if photo_requested else result["direction"],
                                            item.get("geometry_source"),
                                            time.monotonic(), item["ttl_s"])
                self.data["projection_lease"] = self.projection_lease.snapshot()
                if fixture_centers:
                    now = time.monotonic()
                    self.passage = dict(item=item, centers=fixture_centers, stamp=stamp,
                                        started=now, last_match=now, heading=request["pose"][2])
                self.tracking_anchor = ({
                    "episode_id": request["episode_id"], "epoch_id": request["epoch_id"],
                    "decision_seq": request["request_seq"], "direction": result["direction"],
                    "semantic_frame_mono": request["frame_mono_ts"], "last_frame_id": request["frame_id"],
                    "person_xy": item.get("person_xy"), "robot_yaw": request["pose"][2],
                    "clip_top1": result.get("clip_top1"),
                } if not photo_requested and problem is None and result.get("cache_gate") is None and
                    result.get("clip_top1") not in (None, "空走廊", "行人举手停止") else None)
            elif (result.get("intent") == "CLEAR" and result.get("person_count") == 0
                  and result.get("clip_top1") == "空走廊" and result.get("cache_gate") is None):
                self.pending_projection_window = None
                self.tracking_anchor = None
                self.projection_lease.clear()
                self.data["projection_lease"] = self.projection_lease.snapshot()
            else:
                self.pending_projection_window = None
                self.tracking_anchor = None
                # Clearing the polygon without a trustworthy clear scene must not
                # leave a still-live lease authorizing motion.
                if self.budget and self.projection_lease.required and item["intent"]!="STOP":
                    self.budget.fail(item["request_seq"])
                self.projection_lease.invalidate()
                self.data["projection_lease"] = self.projection_lease.snapshot()
            self.projection_pub.publish(String(data=json.dumps(item, allow_nan=False)))
        self.record("projection_request", **item, skip_reason=problem)
        return photo_requested or (result.get("intent") == "SLOW_DOWN" and result.get("direction") in ("LEFT", "RIGHT"))

    def localize_person(self, frame, depth, camera_info, person):
        if depth is None or camera_info is None or self.tf_buffer is None:
            raise ValueError("rgbd_or_tf_unavailable")
        if (abs(depth.header.stamp.to_sec() - frame.header.stamp.to_sec()) > .1 or
                depth.header.frame_id != frame.header.frame_id or depth.encoding != "32FC1" or
                depth.width != frame.width or depth.height != frame.height or
                camera_info.width != frame.width or camera_info.height != frame.height):
            raise ValueError("rgbd_not_aligned")
        array = self.bridge.imgmsg_to_cv2(depth, desired_encoding="32FC1")
        optical = person_optical_point(array, person["xyxy"], camera_info.K)
        tf = self.tf_buffer.lookup_transform("odom", frame.header.frame_id, frame.header.stamp, rospy.Duration(0))
        q, tr = tf.transform.rotation, tf.transform.translation
        xyz = quaternion_matrix([q.x, q.y, q.z, q.w]).dot(np.array([*optical, 1.0]))[:3] + np.array([tr.x, tr.y, tr.z])
        if not np.all(np.isfinite(xyz)):
            raise ValueError("invalid_transformed_point")
        return [float(xyz[0]), float(xyz[1])]

    def invalidate_tracking(self, anchor, reason):
        with self.lock:
            current = self.tracking_anchor
            if (current is not None and current["decision_seq"] == anchor["decision_seq"]
                    and current["episode_id"] == anchor["episode_id"] and current["epoch_id"] == anchor["epoch_id"]):
                self.projection_lease.invalidate()
                self.data["projection_lease"] = self.projection_lease.snapshot()
                self.tracking_anchor = None
                if self.budget:
                    self.budget.fail(anchor["decision_seq"])
                self.record("tracking_rejected", decision_seq=anchor["decision_seq"], reason=reason)

    def fast_refresh_loop(self):
        """Use fresh A1 + RGB-D only to refresh an existing, bounded semantic decision."""
        observe_url = self.url[:-len("/decide")] + "/observe" if self.url.endswith("/decide") else ""
        if not observe_url:
            return
        last_sent_frame = None
        while not rospy.is_shutdown():
            started = time.monotonic()
            try:
                with self.lock:
                    anchor = dict(self.tracking_anchor) if self.tracking_anchor else None
                    frame, received = self.latest_frame, self.frame_received
                    depth, camera_info = self.latest_depth, self.camera_info
                    odom, sim = self.data.get("odom"), self.data.get("clock_sim")
                    deadline = self.projection_lease.deadline
                    if (anchor is None or frame is None or received is None or odom is None or sim is None
                            or deadline is None or self.projection_lease.pending is not None
                            or started - received > .5
                            or self.data.get("odom_at") is None or started - self.data["odom_at"] > .8):
                        anchor = None
                    else:
                        frame_id = str(frame.header.stamp.to_nsec())
                        if frame_id == last_sent_frame or started - anchor["semantic_frame_mono"] > 6:
                            anchor = None
                        else:
                            self.seq += 1
                            obs = {"episode_id": anchor["episode_id"], "epoch_id": anchor["epoch_id"],
                                   "request_seq": self.seq, "frame_sim_ts": frame.header.stamp.to_sec(),
                                   "frame_mono_ts": received, "frame_id": frame_id, "pose": self.pose(odom)}
                            if self.test_enabled:
                                obs["test_observation"] = self.test_fault.get("observation_fields", {})
                if anchor is None:
                    time.sleep(.25)
                    continue
                image = self.bridge.imgmsg_to_cv2(frame, desired_encoding="bgr8")
                ok, encoded = cv2.imencode(".png", image)
                if not ok:
                    raise ValueError("image encoding failed")
                obs["image_b64"] = base64.b64encode(encoded.tobytes()).decode("ascii")
                last_sent_frame = obs["frame_id"]
                http = urllib.request.Request(observe_url, data=json.dumps(obs).encode("utf-8"),
                                              headers={"Content-Type": "application/json"})
                with self.opener.open(http, timeout=1.5) as response:
                    result = json.loads(response.read(1024 * 1024))
                if any(result.get(k) != obs[k] for k in ("episode_id", "epoch_id", "request_seq", "frame_id", "frame_sim_ts")):
                    raise ValueError("observation_identity_mismatch")
                persons = result.get("persons") or []
                if len(persons) != 1 or float(persons[0].get("confidence", 0)) < .5:
                    self.invalidate_tracking(anchor, "single_confident_person_required")
                    continue
                if (result.get("cache_gate") is not None or result.get("clip_top1") != anchor["clip_top1"]
                        or result.get("clip_top1") in ("空走廊", "行人举手停止")):
                    self.invalidate_tracking(anchor, "scene_mismatch_or_uncertain")
                    continue
                point = self.localize_person(frame, depth, camera_info, persons[0])
                check = dict(result, frame_mono_ts=received, frame_sim_ts=obs["frame_sim_ts"],
                             frame_id=obs["frame_id"], person_xy=point, robot_yaw=obs["pose"][2])
                with self.lock:
                    now, current_sim = time.monotonic(), self.data.get("clock_sim")
                    current = self.tracking_anchor
                    if (current is None or current["decision_seq"] != anchor["decision_seq"]
                            or self.gate.latest_applied_seq != anchor["decision_seq"]
                            or self.gate.episode_id != anchor["episode_id"] or self.gate.epoch_id != anchor["epoch_id"]
                            or current_sim is None):
                        continue
                    allowed, reason = refresh_allowed(anchor, check, now, current_sim)
                    current_odom = self.data.get("odom")
                    if current_odom is None or self.data.get("odom_at") is None or now - self.data["odom_at"] > .8:
                        allowed, reason = False, "odom_stale"
                    else:
                        pose_now = self.pose(current_odom)
                        if math.hypot(pose_now[0]-obs["pose"][0], pose_now[1]-obs["pose"][1]) > .2:
                            allowed, reason = False, "robot_moved"
                        if abs(math.atan2(math.sin(pose_now[2]-obs["pose"][2]),
                                          math.cos(pose_now[2]-obs["pose"][2]))) > math.pi / 6:
                            allowed, reason = False, "robot_rotated"
                    if not allowed:
                        if self.budget:
                            self.budget.fail(anchor["decision_seq"])
                        self.projection_lease.invalidate()
                        self.data["projection_lease"] = self.projection_lease.snapshot()
                        self.tracking_anchor = None
                        self.record("tracking_rejected", decision_seq=anchor["decision_seq"], reason=reason)
                        continue
                    # A fresh location cannot extend the original semantic judgment.
                    ttl = bounded_refresh_ttl(anchor["semantic_frame_mono"], now)
                    if ttl <= 0:
                        continue
                    self.seq += 1
                    item = {"episode_id": anchor["episode_id"], "epoch_id": anchor["epoch_id"],
                            "request_seq": self.seq, "decision_seq": anchor["decision_seq"],
                            "frame_sim_ts": obs["frame_sim_ts"], "adopted": True, "intent": "SLOW_DOWN",
                            "direction": anchor["direction"], "frame_id": "odom", "ttl_s": ttl,
                            "person_xy": point, "robot_yaw": anchor["robot_yaw"], "geometry_source": "rgbd"}
                    self.projection_lease.begin(item, item["direction"], "rgbd", now, item["ttl_s"],
                                                preserve_valid=True)
                    self.data["projection_lease"] = self.projection_lease.snapshot()
                    current["last_frame_id"] = obs["frame_id"]
                    self.projection_pub.publish(String(data=json.dumps(item, allow_nan=False)))
                self.record("tracking_projection", **item)
            except urllib.error.HTTPError as exc:
                self.record("tracking_error", error_type="http_%d" % exc.code)
            except Exception as exc:
                self.record("tracking_error", error_type=type(exc).__name__)
            time.sleep(max(.05, .5 - (time.monotonic() - started)))

    def on_goal(self, msg):
        with self.lock:
            self.goal = msg
            self.approach_start = None

    def suppress_wall_reprobe(self, now, scan, front):
        """Only suppress when near the goal, nearly stationary, and every near hit matches the static map."""
        with self.lock:
            goal, grid = self.goal, self.static_map
            if scan is not self.data.get("scan"):
                return False
            nav, odom = self.data.get("nav"), self.data.get("odom")
            scan_at, clock = self.data.get("scan_at"), self.data.get("clock_sim")
            odom_at, nav_at = self.data.get("odom_at"), self.data.get("nav_at")
        if (self.tf_buffer is None or goal is None or grid is None or scan is None or nav is None or odom is None
                or goal.header.frame_id.lstrip("/") != "map" or grid.header.frame_id.lstrip("/") != "map"
                or scan_at is None or now - scan_at > .8 or clock is None
                or odom_at is None or now - odom_at > .8 or nav_at is None or now - nav_at > .8
                or abs(clock - scan.header.stamp.to_sec()) > .8):
            return False
        try:
            robot = self.scan_transform("map", "base_footprint", scan.header.stamp)
            laser = self.scan_transform("map", scan.header.frame_id, scan.header.stamp)
            if scan is not self.data.get("scan") or time.monotonic() - scan_at > .8:
                return False
            point = robot.transform.translation
            goal_distance = math.hypot(point.x - goal.pose.position.x, point.y - goal.pose.position.y)
            q, t = laser.transform.rotation, laser.transform.translation
            yaw = euler_from_quaternion((q.x, q.y, q.z, q.w))[2]
            static = all_near_returns_match_static(scan, (t.x, t.y, yaw), grid,
                                                    threshold_m=self.policy.laser_reprobe_m)
            suppress = should_suppress_alignment_reprobe(goal_distance=goal_distance,
                turn_rate=odom.twist.twist.angular.z if self.projection_enabled else None, front_min=front,
                nav_v=nav.linear.x, odom_v=odom.twist.twist.linear.x, near_returns_static=static)
            delay = (not suppress and self.projection_enabled and
                     defer_final_approach(goal_distance=goal_distance, front_min=front, nav_v=nav.linear.x,
                           odom_v=odom.twist.twist.linear.x, static=static,
                           age=now-self.approach_start if self.approach_start is not None else 0))
            if delay and self.approach_start is None:
                self.approach_start = now
            if goal_distance < .4:
                self.record("alignment_check", goal_distance=goal_distance, nav_v=nav.linear.x,
                            odom_v=odom.twist.twist.linear.x, turn_rate=odom.twist.twist.angular.z,
                            static=static, suppress=suppress, defer=delay, scan_ts=scan.header.stamp.to_sec())
            return "defer" if delay else suppress
        except Exception as exc:
            self.record("alignment_unavailable", error_type=type(exc).__name__)
            return False  # missing/stale TF never suppresses a possible dynamic obstacle

    def on_clock(self, sim):
        # Called by arbiter while holding the same lock used for response adoption.
        if self.gate.update_clock(sim):
            self.approach_start = None
            self.passage = None
            self.projection_lease.invalidate()
            self.pending_projection_window = None
            self.tracking_anchor = None
            self.data["projection_lease"] = self.projection_lease.snapshot()
            if self.budget:
                self.budget = RefreshBudget()
            self.last_clear_frame = None
            self.latest_frame = None
            self.last_valid = None
            self.epoch_started = time.monotonic()
            self.policy.reset_episode()
            self.stop_release.reset()
            self.core.hold_for_uncertainty(self.epoch_started, stop=True)
            self.core.hold_since = self.epoch_started
            if self.exec_window is not None:
                self.exec_window.clock_reset = True
                self.settle_window("clock_reset", now_mono=time.monotonic())
            self.record("clock_reset", episode_id=self.gate.episode_id, epoch_id=self.gate.epoch_id)

    def on_test(self, msg):
        try:
            item = json.loads(msg.data)
            with self.lock:
                self.test_fault = item.get("fault", {})
                if "url" in item:
                    self.url = str(item["url"])
                if "freeze_frame" in item:
                    self.freeze_frame = bool(item["freeze_frame"])
                if "vlm_policy" in item:
                    self.policy.mode = str(item["vlm_policy"])
                if "episode_id" in item:
                    self.projection_lease.invalidate()
                    self.pending_projection_window = None
                    self.tracking_anchor = None
                    self.data["projection_lease"] = self.projection_lease.snapshot()
                    if self.exec_window is not None:
                        self.exec_window.clock_reset = True
                        self.settle_window("episode_change", now_mono=time.monotonic())
                    self.gate.episode_id = str(item["episode_id"])
                    self.gate.latest_applied_seq = -1
                    self.last_clear_frame = None
                    self.core.abort_latched = False  # only an explicit new episode clears the latch
                    self.last_valid = None
                    self.epoch_started = time.monotonic()
                    self.policy.reset_episode()
                    self.core.hold_for_uncertainty(self.epoch_started, stop=True)
                    self.core.hold_since = self.epoch_started
        except (ValueError, TypeError):
            rospy.logwarn("invalid test cognition control")

    @staticmethod
    def pose(odom):
        p, q = odom.pose.pose.position, odom.pose.pose.orientation
        yaw = euler_from_quaternion((q.x, q.y, q.z, q.w))[2]
        return [p.x, p.y, yaw]

    def failure(self, reason, identity=None):
        with self.lock:
            now = time.monotonic()
            if identity and (identity.get("episode_id"), identity.get("epoch_id")) != (
                    self.gate.episode_id, self.gate.epoch_id):
                self.record("drop",drop_reason="old_epoch_failure",**identity)
                return
            if self.budget and identity and projection_hold(self.data["projection_lease"],now):
                self.budget.fail(identity["request_seq"])
            self.core.hold_for_uncertainty(now)
        self.record("drop", drop_reason=reason, **(identity or {}))

    def apply_preemptive_slow(self, now, reason):
        with self.lock:
            # 不覆盖已有 STOP / HOLD_STOP；只在需要时压到慢行
            if self.core.intent == "STOP" or self.core.hold == "HOLD_STOP" or self.core.abort_latched:
                return False
            applied = self.core.apply_intent("SLOW_DOWN", self.preemptive_slow_ttl, now)
        if applied:
            self.record("preemptive_slow", reason=reason, ttl_s=self.preemptive_slow_ttl)
        return applied

    def front_min_range(self):
        scan = self.data.get("scan")
        if scan is None:
            return None
        try:
            sectors = scan_sectors(scan)
            return sectors.get("front_min")
        except Exception:
            return None

    def note_control(self, result, sectors=None):
        """Called at 20 Hz from arbiter; never blocks on HTTP."""
        if self.exec_window is None:
            return
        now = time.monotonic()
        odom = self.data.get("odom")
        v = float(odom.twist.twist.linear.x) if odom is not None else 0.0
        front = None
        if sectors and isinstance(sectors, dict):
            front = sectors.get("front_min")
        if front is None:
            front = self.front_min_range()
        geometry = None
        if (self.simulation_judge_enabled and odom is not None and self.sim_people is not None
                and self.sim_people_at is not None and now - self.sim_people_at < .4
                and self.sim_alignment_ok and self.sim_alignment_at is not None and now - self.sim_alignment_at < 1.0
                and self.data.get("odom_at") is not None and now - self.data["odom_at"] < .4):
            p = odom.pose.pose.position
            geometry = {"robot": [p.x, p.y], "person": self.sim_people["person"],
                        "subject": self.sim_people["subject"], "heading_yaw": self.exec_window.heading_yaw}
        self.exec_window.sample(
            mono=now,
            v=v,
            front_min_m=front,
            state=result.get("state"),
            substate=result.get("substate"),
            simulation_geometry=geometry,
        )
        self._last_odom_v = v
        if result.get("state") == "SAFETY_OVERRIDE":
            self.settle_window("safety_override", now_mono=now)

    def update_stop_release(self, now, sectors, safety_reason):
        """Called at 20 Hz with the arbiter lock held, before core.tick; never performs I/O."""
        if not self.stop_release_enabled:
            return
        core = self.core
        stopped = (
            (core.intent == "STOP" or core.hold == "HOLD_STOP")
            and not core.abort_latched
            and safety_reason is None
        )
        odom = self.data.get("odom")
        v = float(odom.twist.twist.linear.x) if odom is not None else 0.0
        sectors = sectors or {}
        event = self.stop_release.update(
            now,
            stopped=stopped,
            v=v,
            front_min=sectors.get("front_min"),
            left_min=sectors.get("left_min"),
            right_min=sectors.get("right_min"),
        )
        cap = self.gesture_release_cap if event and event["kind"] == "gesture" else None
        if event is None or not core.release_stop(now, cap=cap):
            return
        self.record("stop_release", **event)
        if self.exec_window is not None:
            self.exec_window.stop_release = True
            self.settle_window("stop_release", now_mono=now)

    def open_window(self, identity, intent, now_mono=None, direction=None, heading_yaw=0.0):
        now_mono = time.monotonic() if now_mono is None else now_mono
        if intent not in {"STOP", "SLOW_DOWN"}:
            return
        with self.lock:
            if (identity["episode_id"] != self.gate.episode_id or identity["epoch_id"] != self.gate.epoch_id
                    or identity["request_seq"] != self.gate.latest_applied_seq):
                return
            if self.exec_window is not None:
                self.settle_window("intent_switch", now_mono=now_mono)
            self.exec_window = ExecutionWindow(
                episode_id=str(identity["episode_id"]), epoch_id=int(identity["epoch_id"]),
                request_seq=int(identity["request_seq"]), intent=intent, opened_mono=now_mono,
                stop_release=self.stop_release.active(now_mono), direction=direction, heading_yaw=heading_yaw,
            )
        self.record(
            "exec_window_open",
            episode_id=identity["episode_id"],
            epoch_id=identity["epoch_id"],
            request_seq=identity["request_seq"],
            intent=intent,
        )

    def settle_window(self, close_reason, now_mono=None):
        now_mono = time.monotonic() if now_mono is None else now_mono
        with self.lock:
            if self.exec_window is None:
                return
            window = self.exec_window
            self.exec_window = None
        threading.Thread(target=self._finalize_window, args=(window, close_reason, now_mono), daemon=True).start()

    def _finalize_window(self, window, close_reason, now_mono):
        try:
            summary = summarize_window(window, close_reason=close_reason, now_mono=now_mono,
                proxemics_m=self.anomaly_proxemics_m, min_window_s=self.min_window_s)
            evidence = summary.get("social_evidence", {})
            if ("person" in evidence and self.static_map is not None and
                    self.simulation_judge_enabled and window.direction in ("LEFT", "RIGHT")):
                # Retrospective map evidence only, never used to choose a side by the controller.
                x, y = evidence["person"]
                c, s = math.cos(window.heading_yaw), math.sin(window.heading_yaw)
                for side, sign in (("left", 1), ("right", -1)):
                    widths = []
                    for offset in (-.4, -.2, 0, .2, .4):
                        a, b = x + offset*c, y + offset*s
                        widths.append(static_clearance_behind((a,b), (a+sign*s,b-sign*c), self.static_map))
                    if None not in widths:
                        summary[side + "_map_clearance_m"] = min(widths)
            self.record("exec_window_close", **summary)
            if self.feedback_enabled and self.feedback_url:
                self._post_feedback(summary)
        except Exception as exc:
            self.record("feedback_error", error_type=type(exc).__name__, episode_id=window.episode_id,
                        epoch_id=window.epoch_id, request_seq=window.request_seq)

    def _post_feedback(self, summary):
        try:
            body = json.dumps(summary, allow_nan=False).encode("utf-8")
            req = urllib.request.Request(
                self.feedback_url,
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with self.opener.open(req, timeout=3.0) as response:
                payload = json.loads(response.read(1024 * 1024))
            self.record("feedback_ack", **{k: payload.get(k) for k in (
                "episode_id", "epoch_id", "request_seq", "l2_rule_id", "l2_trial", "social_judge",
                "attributable", "a4_queued", "write_skipped_reason", "cacheable",
                "cache_entry_id", "memory_out", "pending_found"
            )})
        except Exception as exc:
            self.record(
                "feedback_error",
                error_type=type(exc).__name__,
                request_seq=summary.get("request_seq"),
                episode_id=summary.get("episode_id"),
            )

    def apply_clear_nudge(self, now, reason):
        """无社交需求时推进 CLEAR；两次不同机会才能解除 hold（由 ArbiterCore 计数）。"""
        with self.lock:
            if self.core.abort_latched:
                return False
            applied = self.core.apply_intent("CLEAR", 2.5, now)
        if applied:
            self.record("clear_nudge", reason=reason)
        return applied

    def recovery(self, now, reason, sectors):
        """Called under the arbiter lock; return a mode without doing I/O."""
        if self.dynamic_mode:
            if self.data.get("pilot_abort"):
                return "abort"
            if not self.pilot.done:
                # Missed-window recovery still needs the pedestrian to finish the
                # side pass. Transport warmup can consume much of a fixed 30 s.
                action=self.pilot.action
                latest=self.pilot.latest
                age=None if not latest else now-latest[0]
                limit=abort_limit_s(bool(action and action.conflict),
                                    bool(action and action.seen_track is not None),
                                    bool(action and action.name),age)
                if now-self.epoch_started>limit:
                    return "abort"
            if (self.pilot.action and not self.pilot.done and self.pilot.motion and
                    (not self.pilot.latest or not self.pilot.latest[1]
                     or self.pilot.latest[2]-self.pilot.latest[3]>.32)):
                return "wait"
            if not self.pilot.done and (not self.pilot.latest or now-self.pilot.latest[0]>.2):
                return "wait"
            if (self.pilot.yielding and not self.pilot.done and
                    (not self.pilot.latest[1] or self.pilot.latest[2]-self.pilot.latest[3]>.32)):
                return "wait"
        if not self.budget:
            return "normal"
        latest = self.pilot.latest
        visual = self.pilot.visual
        track = self.pilot.track
        visual_t = track.visual_t
        safe = False
        if (reason=="social_projection_stale" and latest and 0<=now-latest[0]<.12
                and latest[1] and latest[2]-latest[3]<.27 and track.hits>=3
                and not self.pilot.invalid and visual and visual_t is not None
                and 0<=latest[2]-visual_t<.7
                and 0<=latest[2]-visual[0]<.7 and not self.photo_projection_enabled
                and not self.core.abort_latched and self.core.intent!="STOP"
                and self.core.hold not in ("HOLD_STOP","RELEASE_SLOW")
                and self.data["nav"].linear.x>=0):
            safe = probe_clear(latest[1],self.pose(self.data["odom"]),sectors)
        mode = self.budget.tick(now,projection_hold(self.data["projection_lease"],now),safe)
        if mode!=self.budget_state:
            self.record("refresh_recovery",mode=mode,failures=len(self.budget.failures))
            self.budget_state=mode
        return mode

    def update_liveness(self, now):
        # Called with the arbiter lock held, never performs I/O. A TCP timeout may
        # occur long after the last valid decision, so timeout detection is not the anchor.
        anchor = self.last_valid if self.last_valid is not None else self.epoch_started
        if (self.core.intent == "STOP" or self.core.hold == "HOLD_STOP") and now - anchor >= self.core.service_loss_s:
            self.core.hold_for_uncertainty(now, stop=True)
            self.core.abort_latched = True

    def run(self):
        while not rospy.is_shutdown():
            if self.budget and self.budget.aborted:
                return
            if self.budget:
                with self.lock:
                    ready = self.budget.allow_request(time.monotonic(),self.projection_lease.pending)
                if not ready:
                    time.sleep(.05)
                    continue
            # A latched blocked-side hold cannot be lifted by another VLM answer.
            if self.data.get("social_hold") is not None:
                time.sleep(.25)
                continue
            plan = self.passage
            if plan is not None:
                self.track_passage(plan)
                time.sleep(.3)
                continue
            started = time.monotonic()
            with self.lock:
                frame, received = self.latest_frame, self.frame_received
                odom, sim = self.data.get("odom"), self.data.get("clock_sim")
                depth, camera_info = self.latest_depth, self.camera_info
                projection_refresh_required = projection_hold(self.data.get("projection_lease"), started)
                epoch, episode = self.gate.epoch_id, self.gate.episode_id
                fault = dict(self.test_fault)
                if (frame is None or odom is None or sim is None or received is None or started - received > 1.0
                        or self.data.get("odom_at") is None or started - self.data["odom_at"] > 0.8
                        or self.data.get("clock_at") is None or started - self.data["clock_at"] > 0.8):
                    frame = None
                elif abs(frame.header.stamp.to_sec() - odom.header.stamp.to_sec()) > 0.3:
                    frame = None
                if frame is not None:
                    self.seq += 1
                    request = {"episode_id": episode, "epoch_id": epoch, "request_seq": self.seq,
                               "frame_sim_ts": frame.header.stamp.to_sec(), "frame_mono_ts": received,
                               "frame_id": str(frame.header.stamp.to_nsec()), "pose": self.pose(odom),
                               "decision_budget_s": (25.0 if self.fixture_mode or self.photo_projection_enabled
                                                     else 5.6)}
            if frame is None:
                self.failure("frame_or_pose_unavailable")
                time.sleep(0.5)
                continue

            scan = self.data.get("scan")
            front = self.front_min_range()
            alignment = self.suppress_wall_reprobe(started, scan, front)
            launch, launch_reason = self.policy.should_launch(started, front_min_m=front,
                suppress_static_alignment_reprobe=bool(alignment),
                projection_refresh_required=projection_refresh_required)
            if launch_reason == "goal_static_wall_alignment" and alignment == "defer":
                launch_reason = "goal_static_wall_approach_deferred"
            if self.policy.want_preemptive_slow(launching=launch):
                self.apply_preemptive_slow(started, "pending_vlm" if launch else "persons_or_social_label")

            if not launch:
                if (not projection_refresh_required and self.clear_on_no_social
                        and self.policy.want_clear_on_skip(launch_reason)):
                    self.apply_clear_nudge(started, launch_reason)
                    # 无社交 skip→CLEAR：可结算上一社交窗口（驶过交互区 / 意图到期后的放行）
                    if (launch_reason in {"no_social_need", "no_social_need_untrusted", "reuse_fresh"}
                            and self.exec_window is not None
                            and started - self.exec_window.opened_mono >= self.min_window_s):
                        self.settle_window("intent_expired_or_clear", now_mono=started)
                self.record(
                    "skip_request",
                    reason=launch_reason,
                    mode=self.policy.mode,
                    last_person_count=self.policy.last_person_count,
                    last_clip_top1=self.policy.last_clip_top1,
                    last_intent=self.policy.last_intent,
                )
                time.sleep(max(0.0, 0.5 - (time.monotonic() - started)))
                continue

            identity = {k: request[k] for k in ("episode_id", "epoch_id", "request_seq", "frame_sim_ts", "frame_id")}
            try:
                image = self.bridge.imgmsg_to_cv2(frame, desired_encoding="bgr8")
                ok, encoded = cv2.imencode(".png", image)
                if not ok:
                    raise ValueError("image encoding failed")
                if self.frame_dir:
                    os.makedirs(self.frame_dir, exist_ok=True)
                    with open(os.path.join(self.frame_dir, "%s_%06d.png" %
                             (epoch, request["request_seq"])), "wb") as image_file:
                        image_file.write(encoded.tobytes())
                request["image_b64"] = base64.b64encode(encoded.tobytes()).decode("ascii")
                request["sent_mono_ts"] = time.monotonic()
                if self.test_enabled:
                    request["test_fault"] = fault
                body = json.dumps(request, allow_nan=False).encode("utf-8")
                with self.lock:
                    if (self.gate.episode_id,self.gate.epoch_id)!=(episode,epoch):
                        continue
                    if self.budget and not self.budget.allow_request(
                            time.monotonic(),self.projection_lease.pending,reserve=True):
                        continue
                self.policy.note_launch(request["sent_mono_ts"])
                self.record(
                    "request",
                    **identity,
                    pose=request["pose"],
                    frame_mono_ts=request["frame_mono_ts"],
                    sent_mono_ts=request["sent_mono_ts"],
                    policy_mode=self.policy.mode,
                    launch_reason=launch_reason,
                )
                http = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
                http_timeout = 28.0 if (self.fixture_mode or self.photo_projection_enabled) else 6.0
                with self.opener.open(http, timeout=http_timeout) as response:
                    result = json.loads(response.read(1024 * 1024))
                now = time.monotonic()
                front_min = self.front_min_range()
                apply_intent = result.get("intent")
                demote_reason = result.get("stop_demote_reason")
                evidence = list(result.get("stop_evidence") or [])
                if self.stop_require_evidence and apply_intent == "STOP":
                    apply_intent, demote_reason, evidence = demote_stop_if_unproven(
                        apply_intent,
                        person_count=result.get("person_count"),
                        persons=result.get("persons"),
                        clip_top1=result.get("clip_top1"),
                        clip_margin=result.get("clip_margin"),
                        cache_gate=result.get("cache_gate"),
                        front_min_m=front_min,
                        near_m=self.stop_near_m,
                    )
                    result = dict(result)
                    result["intent"] = apply_intent
                    result["raw_intent"] = result.get("raw_intent", "STOP")
                    result["stop_demote_reason"] = demote_reason
                    result["stop_evidence"] = evidence
                    result["front_min_m"] = front_min
                with self.lock:
                    if self.budget and self.budget.aborted:
                        self.record("drop",drop_reason="refresh_aborted",**identity)
                        return
                    current_odom, current_sim = self.data.get("odom"), self.data.get("clock_sim")
                    static_context = (
                        self.core.intent in {"STOP", "SLOW_DOWN"}
                        or self.core.hold in {"HOLD_STOP", "CAUTIOUS_SLOW", "RELEASE_SLOW"}
                    )
                    reason = "pose_unavailable" if current_odom is None or current_sim is None else self.gate.check(
                        request, result, current_sim, now, self.pose(current_odom),
                        static_context=static_context)
                    if reason is None and (self.data.get("odom_at") is None or now - self.data["odom_at"] > 0.8
                        or self.data.get("clock_at") is None or now - self.data["clock_at"] > 0.8):
                        reason = "pose_or_clock_stale"
                    if reason is None and result["intent"] == "CLEAR" and request["frame_id"] == self.last_clear_frame:
                        reason = "duplicate_clear_frame"
                    release_downgrade = (
                        reason is None and result["intent"] == "STOP" and self.stop_release.active(now)
                    )
                    if release_downgrade:
                        # 脱困期内 VLM 仍喊 STOP：维持低速绕行，不重新冻结；激光安全层照常兜底。
                        result = dict(result)
                        result["intent"] = "SLOW_DOWN"
                        result["release_downgraded_from"] = "STOP"
                        cap = self.gesture_release_cap if self.stop_release.release_kind == "gesture" else None
                        if self.core.release_stop(now, cap=cap):
                            self.stop_release.refresh(now)
                            self.gate.accept(request["request_seq"])
                            self.last_valid = now
                            self.last_clear_frame = None
                        else:
                            reason = "abort_latched"
                    elif reason is None:
                        applied = self.core.apply_intent(result["intent"], 2.5, now)
                        if not applied:
                            reason = "abort_latched"
                        else:
                            self.gate.accept(request["request_seq"])
                            self.last_valid = now
                            self.last_clear_frame = request["frame_id"] if result["intent"] == "CLEAR" else None
                            if self.core.hold == "HOLD_STOP":
                                self.core.hold_since = now
                            if result["intent"] == "STOP":
                                self.stop_release.note_stop(
                                    "stop_gesture_with_person" in (result.get("stop_evidence") or [])
                                )
                    if reason is not None:
                        self.core.hold_for_uncertainty(now)
                self.policy.note_response(
                    now,
                    adopted=(reason is None),
                    person_count=result.get("person_count"),
                    clip_top1=result.get("clip_top1"),
                    intent=result.get("intent"),
                    cache_gate=result.get("cache_gate"),
                )
                details = {k: v for k, v in result.items() if k not in identity}
                if self.budget and projection_refresh_required and reason is not None:
                    with self.lock:
                        if (self.gate.episode_id,self.gate.epoch_id)==(episode,epoch):
                            self.budget.fail(request["request_seq"])
                self.record(
                    "adopted" if reason is None else "drop",
                    **identity,
                    drop_reason=reason,
                    static_context=static_context,
                    mono_limit_s=(
                        self.gate.static_mono_age if static_context else self.gate.max_mono_age
                    ),
                    response=details,
                )
                if reason is None and result.get("intent") in {"STOP", "SLOW_DOWN"}:
                    deferred = self.project_adopted(request, frame, depth, camera_info, result)
                    if not deferred:
                        self.open_window(identity, result["intent"], now_mono=now,
                                         direction=result.get("direction"), heading_yaw=request["pose"][2])
                elif reason is None and result.get("intent") == "CLEAR":
                    self.project_adopted(request, frame, depth, camera_info, result)
                    self.settle_window("intent_clear", now_mono=now)
                elif reason is not None and self.exec_window is not None:
                    # 新请求未采纳不影响既有窗口；仅记录
                    pass
            except urllib.error.HTTPError as exc:
                self.policy.note_response(time.monotonic(), adopted=False)
                if exc.code in (429, 503):
                    with self.lock:
                        if (self.gate.episode_id, self.gate.epoch_id) == (episode, epoch):
                            self.policy.note_busy(time.monotonic(), launch_reason)
                            self.core.clear_count = 0
                    self.record("drop", drop_reason="server_busy", **identity)
                    time.sleep(.4)
                else:
                    self.failure("http_%d" % exc.code, identity)
            except Exception as exc:
                self.policy.note_response(time.monotonic(), adopted=False)
                self.failure("request_" + type(exc).__name__, identity)
            time.sleep(max(0.0, 0.5 - (time.monotonic() - started)))
