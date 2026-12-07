"""Simulation-only decision freshness gate. Times belong to the container clock domains."""
import math


class DecisionGate:
    def __init__(
        self,
        episode_id,
        max_mono_age=3.0,
        max_sim_age=3.0,
        max_distance=0.5,
        max_yaw=math.pi / 6,
        static_mono_age=7.0,
        static_sim_age=7.0,
    ):
        self.episode_id = episode_id
        self.epoch_id = 0
        self.latest_applied_seq = -1
        self.last_sim = None
        self.max_mono_age = max_mono_age
        self.max_sim_age = max_sim_age
        self.max_distance = max_distance
        self.max_yaw = max_yaw
        # 准静态（慢行/停车）下允许更长墙钟/仿真年龄，但仍受位移与航向门禁约束
        self.static_mono_age = static_mono_age
        self.static_sim_age = static_sim_age

    def update_clock(self, sim):
        reset = self.last_sim is not None and sim < self.last_sim - 1e-6
        if reset:
            self.epoch_id += 1
            self.latest_applied_seq = -1
        self.last_sim = sim
        return reset

    def age_limits(self, static_context=False):
        if static_context:
            return self.static_mono_age, self.static_sim_age
        return self.max_mono_age, self.max_sim_age

    def check(self, request, response, now_sim, now_mono, current_pose, static_context=False):
        """
        static_context=True：机器人处于慢行/停车等准静态执行时，
        墙钟/仿真年龄上限放宽到 static_*，但位移/航向仍按 max_distance / max_yaw 卡死。
        """
        keys = ("episode_id", "epoch_id", "request_seq", "frame_sim_ts", "frame_id")
        if any(response.get(k) != request.get(k) for k in keys):
            return "response_identity_mismatch"
        if request.get("episode_id") != self.episode_id:
            return "episode_mismatch"
        if request.get("epoch_id") != self.epoch_id:
            return "epoch_mismatch"
        seq = request.get("request_seq")
        if not isinstance(seq, int) or isinstance(seq, bool) or seq <= self.latest_applied_seq:
            return "sequence_stale_or_invalid"
        try:
            sent = float(request["sent_mono_ts"])
            frame = float(request["frame_sim_ts"])
            pose = request["pose"]
            vals = (sent, frame, now_sim, now_mono, *pose, *current_pose)
            if len(pose) != 3 or len(current_pose) != 3 or not all(math.isfinite(float(v)) for v in vals):
                return "invalid_time_or_pose"
            if frame <= 0 or now_sim <= 0:
                return "invalid_time_or_pose"
            mono_age = now_mono - sent
            sim_age = now_sim - frame
            mono_limit, sim_limit = self.age_limits(static_context)
            if mono_age < 0 or mono_age > mono_limit:
                return "mono_age"
            if sim_age < -0.2 or sim_age > sim_limit:
                return "sim_age"
            if math.hypot(current_pose[0] - pose[0], current_pose[1] - pose[1]) > self.max_distance:
                return "position_age"
            delta_yaw = (current_pose[2] - pose[2] + math.pi) % (2 * math.pi) - math.pi
            if abs(delta_yaw) > self.max_yaw:
                return "yaw_age"
        except (KeyError, TypeError, ValueError):
            return "invalid_time_or_pose"
        if response.get("intent") not in ("STOP", "SLOW_DOWN", "CLEAR"):
            return "invalid_intent"
        return None

    def accept(self, seq):
        self.latest_applied_seq = seq
