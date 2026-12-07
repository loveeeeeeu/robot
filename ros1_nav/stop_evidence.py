# -*- coding: utf-8 -*-
"""STOP 证据门禁：无足够证据时把 STOP 降为 SLOW_DOWN。

纯逻辑，供宿主机服务与 ROS 客户端共用；不替代激光安全层。
YOLO 有人只支持减速；STOP 需要近障，或「举手标签+有人+分差过门」。
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

STOP_GESTURE_LABELS = {"行人举手停止"}
PERSON_IMPLIED_LABELS = {
    "双人拍照空旷",
    "双人拍照贴墙",
    "走廊单人迎面",
    "走廊多人迎面",
    "狭窄门洞单人",
    "狭窄门洞多人",
    "行人举手停止",
    "行人交谈",
    "行人横穿",
    "双人拍照",
    "狭窄门洞迎面",
    "多人聚集",
}
# 举手标签作停车证据时的最低 CLIP 分差（试验值，高于默认路由门控）
STOP_GESTURE_MIN_MARGIN = 0.05


def has_yolo_person(person_count: Optional[int], persons: Optional[Sequence[Any]] = None) -> bool:
    if person_count is not None and int(person_count) > 0:
        return True
    if persons is not None and len(persons) > 0:
        return True
    return False


def perception_conflict(person_count: Optional[int], clip_top1: Optional[str],
                        persons: Optional[Sequence[Any]] = None) -> bool:
    if has_yolo_person(person_count, persons):
        return False
    return bool(clip_top1) and clip_top1 in PERSON_IMPLIED_LABELS


def stop_evidence(
    *,
    person_count: Optional[int] = None,
    persons: Optional[Sequence[Any]] = None,
    clip_top1: Optional[str] = None,
    clip_margin: Optional[float] = None,
    cache_gate: Optional[str] = None,
    front_min_m: Optional[float] = None,
    near_m: float = 1.2,
    gesture_min_margin: float = STOP_GESTURE_MIN_MARGIN,
) -> List[str]:
    evidence: List[str] = []
    yolo = has_yolo_person(person_count, persons)
    if front_min_m is not None and front_min_m == front_min_m and front_min_m < near_m:
        evidence.append("laser_near")
    gesture_ok = (
        clip_top1 in STOP_GESTURE_LABELS
        and yolo
        and not cache_gate
        and clip_margin is not None
        and clip_margin >= gesture_min_margin
    )
    if gesture_ok:
        evidence.append("stop_gesture_with_person")
    return evidence


def refine_clip_stop_label(
    clip_top1: Optional[str],
    clip_top2: Optional[str],
    *,
    person_count: Optional[int] = None,
    persons: Optional[Sequence[Any]] = None,
    clip_margin: Optional[float] = None,
    gesture_min_margin: float = STOP_GESTURE_MIN_MARGIN,
) -> Tuple[Optional[str], Optional[str]]:
    """举手二级门槛：未过门则降级标签，避免描述符把假举手送进 VLM。

    返回 (effective_label, demote_reason_or_None)。
    """
    if clip_top1 not in STOP_GESTURE_LABELS:
        return clip_top1, None
    yolo = has_yolo_person(person_count, persons)
    margin_ok = clip_margin is not None and clip_margin >= gesture_min_margin
    if yolo and margin_ok:
        return clip_top1, None
    if clip_top2 and clip_top2 not in STOP_GESTURE_LABELS:
        replacement = clip_top2
    elif yolo:
        replacement = "走廊单人迎面"
    else:
        replacement = "空走廊"
    if not yolo:
        reason = "stop_gesture_no_person"
    elif not margin_ok:
        reason = "stop_gesture_low_margin"
    else:
        reason = "stop_gesture_unproven"
    return replacement, reason


def demote_stop_if_unproven(
    intent: str,
    *,
    person_count: Optional[int] = None,
    persons: Optional[Sequence[Any]] = None,
    clip_top1: Optional[str] = None,
    clip_margin: Optional[float] = None,
    cache_gate: Optional[str] = None,
    front_min_m: Optional[float] = None,
    near_m: float = 1.2,
) -> Tuple[str, Optional[str], List[str]]:
    if intent != "STOP":
        return intent, None, []
    evidence = stop_evidence(
        person_count=person_count,
        persons=persons,
        clip_top1=clip_top1,
        clip_margin=clip_margin,
        cache_gate=cache_gate,
        front_min_m=front_min_m,
        near_m=near_m,
    )
    if evidence:
        return "STOP", None, evidence
    if perception_conflict(person_count, clip_top1, persons):
        reason = "perception_conflict"
    elif has_yolo_person(person_count, persons):
        reason = "person_without_stop_cue"
    else:
        reason = "no_stop_evidence"
    return "SLOW_DOWN", reason, evidence
