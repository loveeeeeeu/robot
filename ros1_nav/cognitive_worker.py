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
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf.transformations import euler_from_quaternion

from attribution import ExecutionWindow, summarize_window
from decision_gate import DecisionGate
from stop_evidence import demote_stop_if_unproven
from stop_release import StopReleaseMonitor
from vlm_request_policy import VlmRequestPolicy
from arbiter_core import scan_sectors


def _param_bool(name, default=False):
    value = rospy.get_param(name, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


class CognitiveWorker:
    def __init__(self, core, data, lock):
        self.core, self.data, self.lock = core, data, lock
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
        self.core.hold_for_uncertainty(time.monotonic(), stop=True)
        rospy.Subscriber("/camera/rgb/image_raw", Image, self.on_frame, queue_size=1, buff_size=2**22)
        if self.test_enabled:
            rospy.Subscriber("/social_nav/test_cognition", String, self.on_test, queue_size=1)
        threading.Thread(target=self.log_loop, daemon=True).start()
        threading.Thread(target=self.run, daemon=True).start()
        self.record(
            "policy_config",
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

    def on_clock(self, sim):
        # Called by arbiter while holding the same lock used for response adoption.
        if self.gate.update_clock(sim):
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
                window = self.exec_window
                self.exec_window = None
                threading.Thread(
                    target=self._post_feedback,
                    args=(summarize_window(window, close_reason="clock_reset", now_mono=time.monotonic(),
                                           proxemics_m=self.anomaly_proxemics_m),),
                    daemon=True,
                ).start()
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
            self.core.hold_for_uncertainty(time.monotonic())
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
        self.exec_window.sample(
            mono=now,
            v=v,
            front_min_m=front,
            state=result.get("state"),
            substate=result.get("substate"),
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

    def open_window(self, identity, intent, now_mono=None):
        now_mono = time.monotonic() if now_mono is None else now_mono
        if intent not in {"STOP", "SLOW_DOWN"}:
            return
        if self.exec_window is not None:
            self.settle_window("intent_switch", now_mono=now_mono)
        self.exec_window = ExecutionWindow(
            episode_id=str(identity["episode_id"]),
            epoch_id=int(identity["epoch_id"]),
            request_seq=int(identity["request_seq"]),
            intent=intent,
            opened_mono=now_mono,
            stop_release=self.stop_release.active(now_mono),
        )
        self.record(
            "exec_window_open",
            episode_id=identity["episode_id"],
            epoch_id=identity["epoch_id"],
            request_seq=identity["request_seq"],
            intent=intent,
        )

    def settle_window(self, close_reason, now_mono=None):
        if self.exec_window is None:
            return
        now_mono = time.monotonic() if now_mono is None else now_mono
        window = self.exec_window
        self.exec_window = None
        summary = summarize_window(
            window, close_reason=close_reason, now_mono=now_mono,
            proxemics_m=self.anomaly_proxemics_m, min_window_s=self.min_window_s,
        )
        self.record("exec_window_close", **summary)
        if self.feedback_enabled and self.feedback_url:
            threading.Thread(target=self._post_feedback, args=(summary,), daemon=True).start()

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

    def update_liveness(self, now):
        # Called with the arbiter lock held, never performs I/O. A TCP timeout may
        # occur long after the last valid decision, so timeout detection is not the anchor.
        anchor = self.last_valid if self.last_valid is not None else self.epoch_started
        if (self.core.intent == "STOP" or self.core.hold == "HOLD_STOP") and now - anchor >= self.core.service_loss_s:
            self.core.hold_for_uncertainty(now, stop=True)
            self.core.abort_latched = True

    def run(self):
        while not rospy.is_shutdown():
            started = time.monotonic()
            with self.lock:
                frame, received = self.latest_frame, self.frame_received
                odom, sim = self.data.get("odom"), self.data.get("clock_sim")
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
                               "frame_id": str(frame.header.stamp.to_nsec()), "pose": self.pose(odom)}
            if frame is None:
                self.failure("frame_or_pose_unavailable")
                time.sleep(0.5)
                continue

            launch, launch_reason = self.policy.should_launch(started, front_min_m=self.front_min_range())
            if self.policy.want_preemptive_slow(launching=launch):
                self.apply_preemptive_slow(started, "pending_vlm" if launch else "persons_or_social_label")

            if not launch:
                if self.clear_on_no_social and self.policy.want_clear_on_skip(launch_reason):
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
                with self.opener.open(http, timeout=6.0) as response:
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
                    self.open_window(identity, result["intent"], now_mono=now)
                elif reason is None and result.get("intent") == "CLEAR":
                    self.settle_window("intent_clear", now_mono=now)
                elif reason is not None and self.exec_window is not None:
                    # 新请求未采纳不影响既有窗口；仅记录
                    pass
            except urllib.error.HTTPError as exc:
                self.policy.note_response(time.monotonic(), adopted=False)
                self.failure("server_busy" if exc.code in (429, 503) else "http_%d" % exc.code, identity)
            except Exception as exc:
                self.policy.note_response(time.monotonic(), adopted=False)
                self.failure("request_" + type(exc).__name__, identity)
            time.sleep(max(0.0, 0.5 - (time.monotonic() - started)))
