"""仿真用仲裁状态机；不依赖 ROS，参数均为试验值，不能直接用于实机。"""
import math


def sensor_stamp_reason(sim_now, stamp, max_age_s, future_tolerance_s=0.2):
    """只比较同一仿真时钟域中的时间；传感器接收超时另用单调时钟判断。"""
    if not all(math.isfinite(v) for v in (sim_now, stamp)) or sim_now <= 0 or stamp <= 0:
        return "invalid"
    age = sim_now - stamp
    if age < -future_tolerance_s:
        return "future"
    if age > max_age_s:
        return "stale"
    return None


class ArbiterCore:
    def __init__(self, linear_accel=0.5, angular_accel=1.5, slow_cap=0.08,
                 cautious_cap=0.04, angular_cap=0.35, clear_required=2,
                 service_loss_s=10.0, release_cap=0.08):
        self.linear_accel = linear_accel
        self.angular_accel = angular_accel
        self.slow_cap = slow_cap
        self.cautious_cap = cautious_cap
        self.release_cap = release_cap
        self.active_release_cap = release_cap
        self.angular_cap = angular_cap
        self.clear_required = clear_required
        self.service_loss_s = service_loss_s
        self.intent = None
        self.intent_until = 0.0
        self.hold = None
        self.hold_since = None
        self.clear_count = 0
        self.last_v = 0.0
        self.last_w = 0.0
        self.abort_latched = False

    def apply_intent(self, kind, ttl, now):
        if kind not in {"STOP", "SLOW_DOWN", "CLEAR"} or not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("invalid intent")
        if self.abort_latched:
            return False  # 本轮已终止，只能新 episode 显式重置。
        if kind == "CLEAR":
            self.clear_count += 1
            if self.clear_count >= self.clear_required:
                self.intent = None
                self.hold = None
                self.hold_since = None
                self.clear_count = 0
        else:
            self.intent = kind
            self.intent_until = now + ttl
            self.hold = None
            self.hold_since = None
            self.clear_count = 0
        return True

    def release_stop(self, now, cap=None):
        """停等脱困：STOP/HOLD_STOP 降为低速绕行保持态；激光安全层仍在 tick 中优先生效。"""
        if self.abort_latched:
            return False
        self.active_release_cap = self.release_cap if cap is None else cap
        self.intent = None
        self.hold = "RELEASE_SLOW"
        self.hold_since = now
        self.clear_count = 0
        return True

    def hold_for_uncertainty(self, now, stop=False):
        """Invalidate a decision without accidentally releasing an existing STOP."""
        if self.abort_latched:
            return
        was_stop = stop or self.intent == "STOP" or self.hold == "HOLD_STOP"
        old_hold, old_since = self.hold, self.hold_since
        self.intent = None
        self.hold = "HOLD_STOP" if was_stop else "CAUTIOUS_SLOW"
        self.hold_since = old_since if old_hold == self.hold and old_since is not None else now
        self.clear_count = 0

    @staticmethod
    def _ramp(current, target, limit):
        return current + max(-limit, min(limit, target - current))

    def tick(self, now, dt, nav_v, nav_w, safety_reason=None):
        if self.intent and now >= self.intent_until:
            self.hold = "HOLD_STOP" if self.intent == "STOP" else "CAUTIOUS_SLOW"
            self.hold_since = self.intent_until
            self.intent = None
            self.clear_count = 0
        if self.hold == "HOLD_STOP" and now - self.hold_since >= self.service_loss_s:
            self.abort_latched = True
        if safety_reason or not all(math.isfinite(x) for x in (nav_v, nav_w)):
            self.last_v = self.last_w = 0.0
            return {"state": "SAFETY_OVERRIDE", "substate": safety_reason or "invalid_nav", "v": 0.0, "w": 0.0}
        if self.abort_latched:
            mode, substate, desired_v, desired_w = "CONSERVATIVE_HOLD", "ABORT_SERVICE_LOST", 0.0, 0.0
        elif self.intent == "STOP" or self.hold == "HOLD_STOP":
            mode = "ACTIVE_INTENT" if self.intent else "CONSERVATIVE_HOLD"
            substate = "STOP" if self.intent else "HOLD_STOP"
            desired_v = desired_w = 0.0
        elif self.hold == "RELEASE_SLOW":
            mode, substate = "CONSERVATIVE_HOLD", "RELEASE_SLOW"
            if abs(nav_v) > 1e-4:
                scale = min(1.0, self.active_release_cap / abs(nav_v))
                desired_v, desired_w = scale * nav_v, scale * nav_w
            else:
                desired_v = nav_v
                desired_w = max(-self.angular_cap, min(self.angular_cap, nav_w))
        elif self.intent == "SLOW_DOWN" or self.hold == "CAUTIOUS_SLOW":
            mode = "ACTIVE_INTENT" if self.intent else "CONSERVATIVE_HOLD"
            substate = "SLOW_DOWN" if self.intent else "CAUTIOUS_SLOW"
            cap = self.slow_cap if self.intent else self.cautious_cap
            if abs(nav_v) > 1e-4:
                scale = min(1.0, cap / abs(nav_v))
                desired_v, desired_w = scale * nav_v, scale * nav_w
            else:
                desired_v = nav_v
                desired_w = max(-self.angular_cap, min(self.angular_cap, nav_w))
        else:
            mode, substate, desired_v, desired_w = "NORMAL_NAV", "", nav_v, nav_w
        dt = max(0.0, min(dt, 0.2))
        self.last_v = self._ramp(self.last_v, desired_v, self.linear_accel * dt)
        self.last_w = self._ramp(self.last_w, desired_w, self.angular_accel * dt)
        return {"state": mode, "substate": substate, "v": self.last_v, "w": self.last_w}


def scan_sectors(scan, half_angle=0.4, min_coverage=0.20, tx=0.0, ty=0.0, yaw=0.0, side_half_angle=0.5):
    """有限且在量程内的点；+inf 一律作为未验证覆盖，不能当成空旷。"""
    sectors = {"front": [], "rear": [], "left": [], "right": []}
    totals = {"front": 0, "rear": 0, "left": 0, "right": 0}
    valid_all = []
    for i, value in enumerate(scan.ranges):
        angle = (scan.angle_min + i * scan.angle_increment + yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(angle) <= half_angle:
            sector = "front"
        elif abs(abs(angle) - math.pi) <= half_angle:
            sector = "rear"
        elif abs(angle - math.pi / 2) <= side_half_angle:
            sector = "left"
        elif abs(angle + math.pi / 2) <= side_half_angle:
            sector = "right"
        else:
            sector = None
        if sector:
            totals[sector] += 1
        if math.isfinite(value) and scan.range_min <= value <= scan.range_max:
            px = tx + value * math.cos(angle)
            py = ty + value * math.sin(angle)
            distance = math.hypot(px, py)
            valid_all.append(distance)
            if sector:
                sectors[sector].append(distance)
    result = {"all_min": min(valid_all) if valid_all else None,
              "all_coverage": len(valid_all) / len(scan.ranges) if scan.ranges else 0.0}
    for name in sectors:
        coverage = len(sectors[name]) / totals[name] if totals[name] else 0.0
        result[name + "_coverage"] = coverage
        result[name + "_min"] = min(sectors[name]) if sectors[name] and coverage >= min_coverage else None
    return result
