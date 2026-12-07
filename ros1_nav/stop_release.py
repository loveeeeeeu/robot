# -*- coding: utf-8 -*-
"""停等脱困（防 Freezing Robot）：纯逻辑，无 ROS。

STOP 持续等待阈值且机器人静止、前方距离稳定（对方静止）、一侧有净空时，
建议降级为低速绕行。按 STOP 来源分两档：
- 明确举手手势（本轮停等中出现过 stop_gesture_with_person）：长等 gesture_wait_s，之后极低速试探；
- 其他 STOP（站立挡路、拍照停等、门洞让行）：wait_s 后低速绕行。
激光安全层不受影响；脱困期间的执行窗口不得回填缓存。参数均为仿真试验值。
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional, Tuple


class StopReleaseMonitor:
    def __init__(
        self,
        wait_s: float = 3.5,
        gesture_wait_s: float = 12.0,
        static_window_s: float = 2.0,
        static_tol_m: float = 0.05,
        robot_still_v: float = 0.02,
        side_clear_m: float = 0.45,
        min_front_m: float = 0.65,
        hold_s: float = 15.0,
    ):
        self.wait_s = wait_s
        self.gesture_wait_s = gesture_wait_s
        self.static_window_s = static_window_s
        self.static_tol_m = static_tol_m
        self.robot_still_v = robot_still_v
        self.side_clear_m = side_clear_m
        self.min_front_m = min_front_m
        self.hold_s = hold_s
        self.reset()

    def reset(self) -> None:
        self.stop_since: Optional[float] = None
        self.gesture_seen = False
        self.fronts: Deque[Tuple[float, float]] = deque()
        self.release_until: Optional[float] = None
        self.release_kind: Optional[str] = None
        self.release_count = 0

    def note_stop(self, gesture: bool) -> None:
        """每次采纳 STOP 时调用；同一轮停等中出现过手势即按手势档处理。"""
        if gesture:
            self.gesture_seen = True

    def active(self, now: float) -> bool:
        return self.release_until is not None and now < self.release_until

    def refresh(self, now: float) -> None:
        if self.active(now):
            self.release_until = now + self.hold_s

    def update(
        self,
        now: float,
        *,
        stopped: bool,
        v: float,
        front_min: Optional[float],
        left_min: Optional[float],
        right_min: Optional[float],
    ) -> Optional[Dict[str, object]]:
        """每个 20 Hz 周期调用；满足脱困条件时返回一次事件，否则 None。"""
        if not stopped or self.active(now):
            self.stop_since = None
            self.gesture_seen = False
            self.fronts.clear()
            return None
        if self.stop_since is None:
            self.stop_since = now
        if front_min is not None:
            self.fronts.append((now, float(front_min)))
        while self.fronts and now - self.fronts[0][0] > self.static_window_s:
            self.fronts.popleft()
        waited = now - self.stop_since
        kind = "gesture" if self.gesture_seen else "ordinary"
        threshold = self.gesture_wait_s if kind == "gesture" else self.wait_s
        if waited < threshold or abs(v) > self.robot_still_v:
            return None
        if not self.fronts or self.fronts[-1][0] - self.fronts[0][0] < 0.8 * self.static_window_s:
            return None
        values = [f for _, f in self.fronts]
        spread = max(values) - min(values)
        if spread > self.static_tol_m or min(values) < self.min_front_m:
            return None
        sides = {k: d for k, d in (("LEFT", left_min), ("RIGHT", right_min)) if d is not None}
        clear = {k: d for k, d in sides.items() if d >= self.side_clear_m}
        if not clear:
            return None
        side = max(clear, key=clear.get)
        self.release_until = now + self.hold_s
        self.release_kind = kind
        self.release_count += 1
        self.stop_since = None
        self.gesture_seen = False
        self.fronts.clear()
        return {
            "kind": kind,
            "waited_s": round(waited, 3),
            "front_min_m": round(min(values), 3),
            "front_spread_m": round(spread, 3),
            "left_min_m": left_min,
            "right_min_m": right_min,
            "clear_side": side,
            "release_count": self.release_count,
            "hold_s": self.hold_s,
        }
