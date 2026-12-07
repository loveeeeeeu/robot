# -*- coding: utf-8 -*-
"""逐一验证 STOP 缓解方法：离线回放 Stage2B 日志 + 可选真 API 提示词对照。"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from ros1_nav.stop_evidence import demote_stop_if_unproven, perception_conflict
from ros1_nav.vlm_request_policy import VlmRequestPolicy


def load_jsonl(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def method1_replay(service_rows):
    raw_stop = demoted = kept = 0
    reasons = Counter()
    for r in service_rows:
        if r.get("intent") != "STOP" and r.get("raw_intent") != "STOP":
            # 历史日志只有落地 intent；用 intent==STOP 计
            if r.get("intent") != "STOP":
                continue
        raw = "STOP"
        raw_stop += 1
        final, reason, _ = demote_stop_if_unproven(
            raw,
            person_count=r.get("person_count"),
            persons=r.get("persons"),
            clip_top1=r.get("clip_top1"),
        )
        if final != "STOP":
            demoted += 1
            reasons[reason or "demoted"] += 1
        else:
            kept += 1
    return {
        "method": 1,
        "name": "STOP证据门禁",
        "raw_stop": raw_stop,
        "demoted_to_slow": demoted,
        "kept_stop": kept,
        "demote_reasons": dict(reasons),
        "verdict": "有效" if demoted > kept else ("部分有效" if demoted else "无效"),
    }


def method2_replay(service_rows, horizon_s=90.0, dt=0.5):
    """对比 reuse_stop True/False 下，STOP 采纳后被 reuse 跳过的次数。"""
    # 用服务决策序列近似：每次决策后 2s 内的 tick
    def simulate(reuse_stop: bool):
        p = VlmRequestPolicy(
            mode="combo", min_interval_s=2.0, reuse_fresh_s=2.0, reuse_stop=reuse_stop, strict_social_need=False
        )
        t = 0.0
        launches = skips_reuse = stops_noted = 0
        idx = 0
        # 按 server 顺序在时间轴上投放决策
        events = []
        for i, r in enumerate(service_rows):
            events.append((2.0 + i * 2.5, r))
        while t < horizon_s and idx <= len(events):
            while events and events[0][0] <= t:
                _, r = events.pop(0)
                intent = r.get("intent")
                p.note_launch(t)
                launches += 1
                p.note_response(
                    t + float(r.get("server_elapsed_s") or 2.5),
                    adopted=True,
                    person_count=r.get("person_count"),
                    clip_top1=r.get("clip_top1"),
                    intent=intent,
                )
                if intent == "STOP":
                    stops_noted += 1
            ok, reason = p.should_launch(t)
            if not ok and reason == "reuse_fresh" and p.last_intent == "STOP":
                skips_reuse += 1
            elif not ok and reason == "reuse_fresh":
                pass
            t += dt
        return {"launches": launches, "stop_reuse_skips": skips_reuse, "stops_noted": stops_noted}

    with_reuse = simulate(True)
    no_reuse = simulate(False)
    return {
        "method": 2,
        "name": "STOP不进reuse_fresh",
        "with_reuse_stop": with_reuse,
        "without_reuse_stop": no_reuse,
        "reuse_skips_reduced": with_reuse["stop_reuse_skips"] - no_reuse["stop_reuse_skips"],
        "verdict": "有效" if no_reuse["stop_reuse_skips"] < with_reuse["stop_reuse_skips"] else "无效",
    }


def method3_replay(service_rows):
    p_strict = VlmRequestPolicy(mode="combo", min_interval_s=0.0, reuse_fresh_s=0.0, strict_social_need=True)
    p_loose = VlmRequestPolicy(mode="combo", min_interval_s=0.0, reuse_fresh_s=0.0, strict_social_need=False)
    strict_skip = loose_skip = 0
    clear_nudges = 0
    for r in service_rows:
        for p, counter_name in ((p_strict, "strict"), (p_loose, "loose")):
            p.note_response(
                1.0,
                adopted=True,
                person_count=r.get("person_count"),
                clip_top1=r.get("clip_top1"),
                intent=r.get("intent"),
            )
            ok, reason = p.should_launch(10.0)
            if not ok and reason == "no_social_need":
                if counter_name == "strict":
                    strict_skip += 1
                    if p.want_clear_on_skip(reason):
                        clear_nudges += 1
                else:
                    loose_skip += 1
        # reset between rows to isolate label effect
        p_strict.reset_episode()
        p_loose.reset_episode()
    return {
        "method": 3,
        "name": "无社交需求skip+CLEAR",
        "rows": len(service_rows),
        "strict_no_social_skips": strict_skip,
        "loose_no_social_skips": loose_skip,
        "clear_nudge_eligible": clear_nudges,
        "verdict": "有效" if strict_skip > loose_skip else "无效",
    }


def method4_frames(frame_dir: Path, service_rows):
    conflicts = sum(
        1
        for r in service_rows
        if perception_conflict(r.get("person_count"), r.get("clip_top1"), r.get("persons"))
    )
    yolo_stats = {"frames": 0, "with_person": 0, "zero_person": 0}
    details = []
    if frame_dir.is_dir():
        try:
            from perception_a1 import PerceptionA1

            eng = PerceptionA1(device="cpu")
            paths = sorted(frame_dir.glob("*.png"))[:12]
            for path in paths:
                p = eng.process(path, {"source": "verify", "topology_desc": "未知"})
                yolo_stats["frames"] += 1
                n = len(p.persons)
                if n > 0:
                    yolo_stats["with_person"] += 1
                else:
                    yolo_stats["zero_person"] += 1
                details.append(
                    {
                        "file": path.name,
                        "person_count": n,
                        "clip_top1": p.clip_top1_label,
                        "conflict": perception_conflict(n, p.clip_top1_label, p.persons),
                    }
                )
        except Exception as exc:
            details.append({"error": type(exc).__name__, "msg": str(exc)[:200]})
    return {
        "method": 4,
        "name": "感知对齐/冲突不驱动STOP",
        "service_perception_conflicts": conflicts,
        "service_rows": len(service_rows),
        "offline_yolo": yolo_stats,
        "frame_details": details,
        "verdict": (
            "确认域偏移"
            if yolo_stats.get("zero_person", 0) >= max(1, yolo_stats.get("frames", 1) // 2)
            else "需更多帧"
        ),
    }


def method5_prompt_ab(frame_paths, limit=3):
    """真 API：旧提示 vs 新提示（当前 adapters 已是新提示；旧提示本地复现）。"""
    from adapters import QwenVLClient, load_local_env

    load_local_env(override=True)
    client = QwenVLClient(strict_vision=True, max_retries=0, timeout_sec=45)
    if client._client is None:
        return {"method": 5, "name": "提示词收紧", "verdict": "跳过", "error": "no_client"}

    old_system = (
        "你是社交导航决策器。只输出一个 JSON 对象，不要 Markdown。"
        '格式: {"direction":"LEFT|STRAIGHT|RIGHT","speed":"STOP|SLOW_DOWN|CONSTANT","reason":"..."}'
        "direction 只能为 LEFT、STRAIGHT、RIGHT 之一；停车时 direction 使用 STRAIGHT，speed 使用 STOP。"
        "若提供了现场图像，请结合图像判断行人朝向、拍照视线、通道宽窄等。"
    )
    new_system = (
        old_system
        + "速度选择：仅在看见明确停车手势、近距阻挡通行的行人、或必须停等的社交活动时使用 STOP；"
        "图像模糊或看不清时禁止因不确定而 STOP，应选 SLOW_DOWN；迎面礼让优先 SLOW_DOWN。"
    )
    l1 = "走廊或门洞遇迎面行人遵循靠右通行规范，主动减速礼让。"
    results = []
    for path in frame_paths[:limit]:
        descriptor = "Gazebo走廊帧 | 注意:A1活动标签来自自动分类，并非已核实事实。"
        user = f"场景描述符: {descriptor}\nL1 静态礼仪: {l1}\nL2 动态避坑: 无\n请给出离散社交动作。"
        user_new = user + "不要把「不确定」写成 STOP。"
        try:
            raw_old = client._chat(old_system, user, image_path=str(path))
            raw_new = client._chat(new_system, user_new, image_path=str(path))
            obj_old = client._extract_json_obj(raw_old) or {}
            obj_new = client._extract_json_obj(raw_new) or {}
            results.append(
                {
                    "file": Path(path).name,
                    "old_speed": str(obj_old.get("speed", "")).upper(),
                    "new_speed": str(obj_new.get("speed", "")).upper(),
                    "old_reason": str(obj_old.get("reason", ""))[:80],
                    "new_reason": str(obj_new.get("reason", ""))[:80],
                }
            )
        except Exception as exc:
            results.append({"file": Path(path).name, "error": type(exc).__name__, "msg": str(exc)[:160]})
    stop_old = sum(1 for r in results if r.get("old_speed") == "STOP")
    stop_new = sum(1 for r in results if r.get("new_speed") == "STOP")
    return {
        "method": 5,
        "name": "提示词收紧不确定≠STOP",
        "pairs": results,
        "stop_old": stop_old,
        "stop_new": stop_new,
        "verdict": "有效" if stop_new < stop_old else ("中性/不稳定" if results else "跳过"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/stage2b_static_gate")
    parser.add_argument("--prompt-ab", action="store_true")
    parser.add_argument("--skip-yolo", action="store_true")
    parser.add_argument("--out", default="runs/stop_mitigation_verify/summary.json")
    args = parser.parse_args()
    root = Path(args.run)
    service = load_jsonl(root / "service.jsonl")
    service = [r for r in service if r.get("event") == "decision"]
    out = {
        "source_run": str(root),
        "n_decisions": len(service),
        "baseline_intents": dict(Counter(r.get("intent") for r in service)),
        "methods": [],
    }
    out["methods"].append(method1_replay(service))
    out["methods"].append(method2_replay(service))
    out["methods"].append(method3_replay(service))
    if args.skip_yolo:
        out["methods"].append(
            {
                "method": 4,
                "name": "感知对齐/冲突不驱动STOP",
                "service_perception_conflicts": sum(
                    1 for r in service if perception_conflict(r.get("person_count"), r.get("clip_top1"))
                ),
                "verdict": "仅日志冲突统计",
            }
        )
    else:
        out["methods"].append(method4_frames(root / "frames", service))
    if args.prompt_ab:
        frames = sorted((root / "frames").glob("*.png"))
        # 选早期有内容的帧
        pick = [p for p in frames if p.stat().st_size > 2500][:3] or frames[:3]
        out["methods"].append(method5_prompt_ab(pick, limit=3))
    else:
        out["methods"].append(
            {"method": 5, "name": "提示词收紧不确定≠STOP", "verdict": "未跑真API", "note": "加 --prompt-ab"}
        )

    # 组合效应：方法1后再看意图分布
    combo_intents = []
    for r in service:
        final, _, _ = demote_stop_if_unproven(
            r.get("intent"),
            person_count=r.get("person_count"),
            persons=r.get("persons"),
            clip_top1=r.get("clip_top1"),
        )
        combo_intents.append(final)
    out["after_method1_intents"] = dict(Counter(combo_intents))
    out["analysis"] = {
        "baseline_stop_rate": (out["baseline_intents"].get("STOP") or 0) / max(1, len(service)),
        "after_m1_stop_rate": (out["after_method1_intents"].get("STOP") or 0) / max(1, len(service)),
    }
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print("wrote", dest)


if __name__ == "__main__":
    main()
