# -*- coding: utf-8 -*-
"""执行归因窗口与最小社交裁判（纯逻辑，无 ROS）。

attributable 红线：
- 未被采纳 / 安全层覆盖 / 时钟重置 → 只记日志，不写缓存不淘汰
- 完整窗口内由该社交意图主导，且传感器完整 → 可送 A4
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
try:
    from .social_judge import judge_corridor_path, judge_photo_path
except ImportError:
    from social_judge import judge_corridor_path, judge_photo_path


SOCIAL_MIN_DIST_M = 0.65


@dataclass
class ExecutionWindow:
    episode_id: str
    epoch_id: int
    request_seq: int
    intent: str
    opened_mono: float
    samples: List[Dict[str, Any]] = field(default_factory=list)
    safety_override: bool = False
    clock_reset: bool = False
    stop_release: bool = False  # 停等脱困期间：可淘汰，不得回填缓存
    direction: Optional[str] = None
    heading_yaw: float = 0.0

    def sample(
        self,
        *,
        mono: float,
        v: float,
        front_min_m: Optional[float],
        person_count: Optional[int] = None,
        state: Optional[str] = None,
        substate: Optional[str] = None,
        simulation_geometry: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.samples.append(
            {
                "mono": mono,
                "v": v,
                "front_min_m": front_min_m,
                "person_count": person_count,
                "state": state,
                "substate": substate,
                "simulation_geometry": simulation_geometry,
            }
        )
        if state == "SAFETY_OVERRIDE":
            self.safety_override = True


INTENT_SUBSTATES = {
    "SLOW_DOWN": {"SLOW_DOWN", "CAUTIOUS_SLOW"},
    "STOP": {"STOP", "HOLD_STOP"},
}
MIN_INTENT_SHARE = 0.6


def social_compliance_static_corridor(
    *,
    min_front_m: Optional[float],
    anomaly_type: Optional[str],
    social_min_dist_m: float = SOCIAL_MIN_DIST_M,
    front_clear: bool = False,
) -> str:
    """当前静态走廊临时裁判：近距红线 + 无物理异常。

    front_clear：窗口有采样但前方扇区始终无量程内回波（人不在前方近处）；
    传感器失效另由 SAFETY_OVERRIDE 判不可归因，不会走到这里。
    """
    if anomaly_type:
        return "violation"
    if min_front_m is None:
        return "compliant" if front_clear else "unknown"
    if min_front_m < social_min_dist_m:
        return "violation"
    return "compliant"


def detect_anomaly(
    *,
    intent: str,
    min_front_m: Optional[float],
    v_prev: float,
    v_curr: float,
    dt: float,
    zero_vel_duration: float,
    proxemics_m: float = 0.55,
    brake_accel: float = -0.8,
    freeze_vel: float = 0.05,
    freeze_time: float = 3.0,
) -> Optional[str]:
    if min_front_m is not None and min_front_m < proxemics_m:
        # A laser return can be a wall or any obstacle; it is not a human identity.
        return "Obstacle_Too_Close"
    if dt > 1e-3:
        accel = (v_curr - v_prev) / dt
        if accel < brake_accel:
            return "Sudden_Braking"
    if (
        intent != "STOP"
        and abs(v_curr) < freeze_vel
        and zero_vel_duration >= freeze_time
    ):
        return "Freezing_Deadlock"
    return None


def summarize_window(
    window: ExecutionWindow,
    *,
    close_reason: str,
    now_mono: float,
    proxemics_m: float = 0.55,
    min_window_s: float = 2.0,
) -> Dict[str, Any]:
    fronts = [s["front_min_m"] for s in window.samples if s.get("front_min_m") is not None]
    velocities = [float(s["v"]) for s in window.samples if s.get("v") is not None]
    min_front = min(fronts) if fronts else None
    v_curr = velocities[-1] if velocities else 0.0
    v_prev = velocities[-2] if len(velocities) >= 2 else v_curr
    if len(window.samples) >= 2:
        dt = max(1e-3, window.samples[-1]["mono"] - window.samples[-2]["mono"])
    else:
        dt = 0.05
    zero_dur = 0.0
    for sample in reversed(window.samples):
        if abs(float(sample.get("v") or 0.0)) < 0.05:
            zero_dur += 0.05
        else:
            break
    anomaly = detect_anomaly(
        intent=window.intent,
        min_front_m=min_front,
        v_prev=v_prev,
        v_curr=v_curr,
        dt=dt,
        zero_vel_duration=zero_dur,
        proxemics_m=proxemics_m,
    )
    front_distance_proxy = social_compliance_static_corridor(
        min_front_m=min_front,
        anomaly_type=anomaly,
        front_clear=bool(window.samples) and not fronts,
    )
    expected = INTENT_SUBSTATES.get(window.intent, set())
    intent_share = (
        sum(1 for s in window.samples if s.get("substate") in expected) / len(window.samples)
        if window.samples else 0.0
    )
    duration = max(0.0, now_mono - window.opened_mono)
    # 「完整执行」：持续够久且大部分时间确由该意图主导（未被 CLEAR 推进 / 安全层抢走）。
    completed = duration >= min_window_s and intent_share >= MIN_INTENT_SHARE
    attributable = (
        not window.safety_override
        and not window.clock_reset
        and bool(window.samples)
        and close_reason not in {"not_adopted", "clock_reset", "safety_override"}
    )
    if window.safety_override:
        close_reason = "safety_override"
        attributable = False
    if window.clock_reset:
        close_reason = "clock_reset"
        attributable = False
    physical_ok = anomaly is None
    result = {
        "episode_id": window.episode_id,
        "epoch_id": window.epoch_id,
        "request_seq": window.request_seq,
        "intent": window.intent,
        "close_reason": close_reason,
        "attributable": attributable,
        "safety_override": window.safety_override,
        "clock_reset": window.clock_reset,
        "stop_release": window.stop_release,
        "min_front_laser_m": min_front,
        # A laser return is an obstacle, not an identified person.
        "min_human_dist_m": None,
        "v_prev": v_prev,
        "v_curr": v_curr,
        "dt": dt,
        "zero_vel_duration": zero_dur,
        "anomaly_type": anomaly,
        "physical_ok": physical_ok,
        # This window has no independent scene-level social judge.
        "social_compliance": "unknown",
        "social_judge": None,
        "front_distance_proxy": front_distance_proxy,
        "sample_count": len(window.samples),
        "intent_share": round(intent_share, 3),
        "completed": completed,
        "front_clear": bool(window.samples) and not fronts,
        "opened_mono": window.opened_mono,
        "closed_mono": now_mono,
        "duration_s": duration,
    }
    # This explicitly enabled simulator judge uses independent, time-fresh Gazebo
    # ground truth; absent/partial/dynamic geometry remains unknown.
    geometry = [s.get("simulation_geometry") for s in window.samples]
    if geometry and all(isinstance(g, dict) for g in geometry):
        try:
            path = [g["robot"] for g in geometry]
            people = [g["person"] for g in geometry]
            anchor = people[0]
            if any(math.hypot(p[0] - anchor[0], p[1] - anchor[1]) > .05 for p in people):
                raise ValueError("dynamic person")
            if all(g.get("subject") is not None for g in geometry):
                subjects = [g["subject"] for g in geometry]
                subject = subjects[0]
                if any(math.hypot(p[0] - subject[0], p[1] - subject[1]) > .05 for p in subjects):
                    raise ValueError("dynamic subject")
                verdict = judge_photo_path(path, anchor, subject)
                evidence = {"source": "simulation_ground_truth", "path": path,
                            "photographer": anchor, "subject": subject}
            elif all(g.get("subject") is None for g in geometry):
                heading = geometry[0]["heading_yaw"]
                verdict = judge_corridor_path(path, anchor, window.direction, heading_yaw=heading)
                evidence = {"source": "simulation_ground_truth", "path": path, "person": anchor,
                            "heading_yaw": heading}
            else:
                raise ValueError("inconsistent roles")
            result.update(social_compliance=verdict["social_compliance"], social_judge=verdict["social_judge"],
                          social_evidence=evidence, min_human_dist_m=verdict.get("min_person_center_m"),
                          social_judge_detail=verdict)
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
    return result
