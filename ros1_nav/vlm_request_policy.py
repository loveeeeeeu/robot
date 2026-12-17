# -*- coding: utf-8 -*-
"""VLM 发请求策略（办法三）：少打 / 打对 / 打热 + 待决策慢行。

纯逻辑，不依赖 ROS，便于单测与离线对比。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


SOCIAL_LABELS = {
    "双人拍照",
    "双人拍照空旷",
    "双人拍照贴墙",
    "狭窄门洞迎面",
    "狭窄门洞单人",
    "狭窄门洞多人",
    "十字路口交汇",
    "行人举手停止",
    "走廊单人迎面",
    "走廊多人迎面",
    "行人交谈",
    "行人横穿",
    "多人聚集",
}


@dataclass
class VlmRequestPolicy:
    """控制何时向认知服务发起 /decide。"""

    mode: str = "combo"  # naive | warmup | less | targeted | combo
    min_interval_s: float = 2.0
    reuse_fresh_s: float = 2.0
    # 方法2：默认不复用 STOP，避免误停被放大
    reuse_stop: bool = False
    # 方法3：无人且非社交标签时视为无社交需求（可 skip + CLEAR）
    strict_social_need: bool = True
    # 无社交需求时仍周期性复探，降低 YOLO 漏检后一直放行的风险
    empty_reprobe_s: float = 6.0
    # 上一观测 YOLO=0 且 CLIP 标签不可信（cache_gate）时不做定时复探：这类帧结果既不可缓存，
    # 本地也会立即推进 CLEAR；改为前方激光出现近物时才复探。
    skip_untrusted_empty_reprobe: bool = True
    laser_reprobe_m: float = 1.2
    warmup_done: bool = False
    last_cache_gate: Optional[str] = None
    last_launch_mono: Optional[float] = None
    last_accept_mono: Optional[float] = None
    last_person_count: Optional[int] = None
    last_clip_top1: Optional[str] = None
    last_intent: Optional[str] = None
    busy_retry_at: Optional[float] = None

    def reset_episode(self) -> None:
        """新 episode / clock reset：需要重新打热，清空复用状态。"""
        self.warmup_done = False
        self.last_launch_mono = None
        self.last_accept_mono = None
        self.last_person_count = None
        self.last_clip_top1 = None
        self.last_intent = None
        self.last_cache_gate = None
        self.busy_retry_at = None

    def note_busy(self, now: float, launch_reason: str) -> None:
        """One early retry, then return to normal rate limits. Never a valid heartbeat."""
        self.busy_retry_at = None if launch_reason == "busy_retry" else now + .4

    def note_launch(self, now: float) -> None:
        self.last_launch_mono = float(now)
        self.busy_retry_at = None

    def note_response(
        self,
        now: float,
        *,
        adopted: bool,
        person_count: Optional[int] = None,
        clip_top1: Optional[str] = None,
        intent: Optional[str] = None,
        cache_gate: Optional[str] = None,
    ) -> None:
        self.warmup_done = True
        if person_count is not None:
            self.last_person_count = int(person_count)
        if clip_top1 is not None:
            self.last_clip_top1 = str(clip_top1)
            self.last_cache_gate = cache_gate
        if intent is not None:
            self.last_intent = str(intent)
        if adopted:
            self.last_accept_mono = now

    def _social_needed(self) -> bool:
        """打对：有人，或标签像社交场景，或尚无任何观测时需要首探。"""
        if self.last_person_count is None and self.last_clip_top1 is None:
            return True  # 冷启动首探
        if self.last_person_count is not None and self.last_person_count > 0:
            return True
        if self.last_clip_top1 in SOCIAL_LABELS:
            # 严格模式下：YOLO=0 且仅为「暗示有人」标签时，不视为必须再打 VLM
            # （避免 CLIP 误标把车钉死）；举手停止除外，需复检。
            if self.strict_social_need and (self.last_person_count or 0) == 0:
                if self.last_clip_top1 == "行人举手停止":
                    return True
                return False
            return True
        if self.last_clip_top1 == "空走廊" and (self.last_person_count or 0) == 0:
            return False
        # 非严格：不确定标签仍允许打；严格：无人则不打
        if self.strict_social_need and (self.last_person_count or 0) == 0:
            return False
        return True

    def _reuse_intents(self) -> set:
        intents = {"SLOW_DOWN", "CLEAR"}
        if self.reuse_stop:
            intents.add("STOP")
        return intents

    def should_launch(self, now: float, front_min_m: Optional[float] = None,
                      suppress_static_alignment_reprobe: bool = False,
                      projection_refresh_required: bool = False) -> Tuple[bool, str]:
        mode = self.mode
        if self.busy_retry_at is not None:
            return (True, "busy_retry") if now >= self.busy_retry_at else (False, "busy_backoff")
        if mode not in {"naive", "warmup", "less", "targeted", "combo"}:
            mode = "combo"

        if projection_refresh_required:
            if self.last_launch_mono is not None and now - self.last_launch_mono < self.min_interval_s:
                return False, "min_interval"
            return True, "projection_refresh"

        if mode == "naive":
            return True, "naive_always"

        # warmup 模式在首包前强制允许一次（与 naive 相同频率，但调用方会先打热）
        if mode == "warmup":
            if not self.warmup_done:
                return True, "warmup_first"
            return True, "warmup_steady"

        if mode in {"less", "combo"}:
            if self.last_launch_mono is not None and now - self.last_launch_mono < self.min_interval_s:
                return False, "min_interval"

        if mode in {"targeted", "combo"}:
            if not self._social_needed():
                if (
                    self.empty_reprobe_s > 0
                    and self.last_launch_mono is not None
                    and (now - self.last_launch_mono) >= self.empty_reprobe_s
                ):
                    untrusted_empty = (
                        self.skip_untrusted_empty_reprobe
                        and (self.last_person_count or 0) == 0
                        and self.last_cache_gate is not None
                    )
                    if not untrusted_empty:
                        return True, "empty_reprobe"
                    if front_min_m is not None and front_min_m < self.laser_reprobe_m:
                        if suppress_static_alignment_reprobe:
                            return False, "goal_static_wall_alignment"
                        return True, "laser_reprobe"
                    return False, "no_social_need_untrusted"
                return False, "no_social_need"
            if (
                mode == "combo"
                and self.reuse_fresh_s > 0
                and self.last_accept_mono is not None
                and (now - self.last_accept_mono) < self.reuse_fresh_s
                and self.last_intent in self._reuse_intents()
            ):
                # 已有新鲜采纳：默认只复用 SLOW/CLEAR；STOP 需重看帧
                if self.last_intent != "CLEAR" or not self._social_needed():
                    return False, "reuse_fresh"

        if not self.warmup_done:
            return True, "bootstrap"
        return True, "policy_ok"

    def want_preemptive_slow(self, launching: bool) -> bool:
        """待 VLM 返回前，或上一帧仍检出人时，本地先慢行。"""
        if launching:
            return True
        if self.last_person_count is not None and self.last_person_count > 0:
            return True
        if self.last_clip_top1 in SOCIAL_LABELS and not (
            self.strict_social_need and (self.last_person_count or 0) == 0
            and self.last_clip_top1 != "行人举手停止"
        ):
            return True
        return False

    def want_clear_on_skip(self, skip_reason: str) -> bool:
        """无社交需求跳过时，允许本地推进 CLEAR，避免卡在旧 STOP。"""
        return skip_reason in {"no_social_need", "no_social_need_untrusted"}
