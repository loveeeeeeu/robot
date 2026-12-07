# -*- coding: utf-8 -*-
"""
办法三落地小样本对比：naive vs combo（真 API 可选）。

对同一图片序列按 10Hz、hold 静态帧推进；用 VlmRequestPolicy 决定是否调用 VLM；
响应墙钟时延 > gate 视为门禁丢弃。默认 Mock 时延；--real 走 Qwen 视觉。

  python compare_vlm_policy_live.py --output runs/policy_live_mock.json
  python compare_vlm_policy_live.py --real --frames 30 --output runs/policy_live_real.json
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ros1_nav.vlm_request_policy import VlmRequestPolicy


def load_paths(folder: Path) -> List[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})


def mock_infer(path: Path, warmed: List[bool]) -> Tuple[float, Dict[str, Any]]:
    # 热启动约 4s：严格 3s 门禁会丢，静态 7s 门禁可收——用来验证空间新鲜度放宽
    latency = 5.0 if not warmed[0] else 4.0
    warmed[0] = True
    persons = 0 if "empty" in path.name.lower() else 1
    label = "空走廊" if persons == 0 else ("行人举手停止" if "stop" in path.name.lower() else "双人拍照")
    intent = "CLEAR" if persons == 0 else ("STOP" if "stop" in path.name.lower() else "SLOW_DOWN")
    return latency, {
        "intent": intent,
        "person_count": persons,
        "clip_top1": label,
        "source": "mock",
    }


def real_factory():
    from adapters import QwenVLClient, load_local_env
    from perception_a1 import PerceptionA1

    load_local_env()
    perception = PerceptionA1(device="cpu")
    vlm = QwenVLClient(strict_vision=True, max_retries=0, timeout_sec=45)
    if vlm._client is None:
        raise RuntimeError("真实 VLM 客户端不可用")

    def infer(path: Path, _warmed: List[bool]) -> Tuple[float, Dict[str, Any]]:
        t0 = time.perf_counter()
        p = perception.process(path)
        descriptor = (
            f"社交活动:{p.snapshot.activity_tag} | 布局:{p.snapshot.layout_desc} | "
            f"物理拓扑:{p.snapshot.topology_desc}"
        )
        direction, speed, reason = vlm.decide_social_action(
            descriptor, "保持安全礼貌通行。", None, image_path=str(path)
        )
        latency = time.perf_counter() - t0
        intent = "CLEAR" if speed == "CONSTANT" and p.snapshot.person_count == 0 else (
            "STOP" if speed == "STOP" else "SLOW_DOWN" if speed == "SLOW_DOWN" else "SLOW_DOWN"
        )
        return latency, {
            "intent": intent,
            "person_count": p.snapshot.person_count,
            "clip_top1": p.clip_top1_label,
            "direction": direction,
            "speed": speed,
            "reason": reason,
            "source": "qwen_vl",
            "model": vlm.model,
        }

    return infer


def adopt_with_gate(age: float, *, static_context: bool, gate_s: float, static_gate_s: float) -> Tuple[bool, str, float]:
    """返回 (是否采纳, 原因, 实际使用的时限)。静态慢行时用 static_gate_s。"""
    limit = static_gate_s if static_context else gate_s
    if age <= limit:
        return True, "ok_static" if static_context and age > gate_s else "ok", limit
    return False, "mono_age", limit


def run_policy(
    name: str,
    paths: List[Path],
    infer,
    *,
    frames: int,
    hz: float,
    hold_frames: int,
    gate_s: float,
    static_gate_s: float,
    min_interval_s: float,
    reuse_fresh_s: float,
    sleep_latency: bool,
) -> Dict[str, Any]:
    policy = VlmRequestPolicy(
        mode="naive" if name == "naive" else "combo",
        min_interval_s=min_interval_s,
        reuse_fresh_s=reuse_fresh_s,
    )
    warmed = [False]
    dt = 1.0 / hz
    now = 0.0
    calls = 0
    accepted = 0
    discarded = 0
    accepted_via_static = 0
    skips = 0
    preemptive_slow = 0
    first_accepted = None
    usable = 0
    warmup_calls = 0
    events = []

    # combo：先打热（不计入门禁采纳统计），避免首包冷启动必丢
    if policy.mode == "combo":
        wlat, wres = infer(paths[0], warmed)
        warmup_calls = 1
        policy.note_response(
            now,
            adopted=False,
            person_count=wres.get("person_count"),
            clip_top1=wres.get("clip_top1"),
            intent=wres.get("intent"),
        )
        events.append({"t": 0.0, "event": "warmup", "latency_s": round(wlat, 3), "image": paths[0].name})

    for i in range(frames):
        path = paths[(i // max(1, hold_frames)) % len(paths)]
        launch, reason = policy.should_launch(now)
        static_context = policy.want_preemptive_slow(launch)
        if static_context:
            preemptive_slow += 1
        if not launch:
            skips += 1
            events.append({"t": round(now, 3), "event": "skip", "reason": reason, "image": path.name})
            keep = static_gate_s if static_context else gate_s
            if policy.last_accept_mono is not None and (now - policy.last_accept_mono) <= keep:
                usable += 1
            now += dt
            continue

        calls += 1
        policy.note_launch(now)
        latency, result = infer(path, warmed)
        if sleep_latency:
            time.sleep(latency)
        age = latency
        adopted, adopt_reason, limit = adopt_with_gate(
            age, static_context=static_context, gate_s=gate_s, static_gate_s=static_gate_s
        )
        if adopted:
            accepted += 1
            if adopt_reason == "ok_static":
                accepted_via_static += 1
            if first_accepted is None:
                first_accepted = now + age
        else:
            discarded += 1
        finish = now + age
        policy.note_response(
            finish,
            adopted=adopted,
            person_count=result.get("person_count"),
            clip_top1=result.get("clip_top1"),
            intent=result.get("intent"),
        )
        events.append({
            "t": round(now, 3),
            "event": "call",
            "image": path.name,
            "latency_s": round(age, 3),
            "adopted": adopted,
            "adopt_reason": adopt_reason,
            "age_limit_s": limit,
            "static_context": static_context,
            "intent": result.get("intent"),
            "person_count": result.get("person_count"),
            "clip_top1": result.get("clip_top1"),
        })
        keep = static_gate_s if static_context else gate_s
        if adopted and policy.last_accept_mono is not None and (finish - policy.last_accept_mono) <= keep:
            usable += 1
        now = finish if sleep_latency else now + dt

    total = accepted + discarded
    return {
        "policy": name,
        "frames": frames,
        "warmup_calls": warmup_calls,
        "calls": calls,
        "skips": skips,
        "accepted": accepted,
        "accepted_via_static_extension": accepted_via_static,
        "discarded_over_gate": discarded,
        "acceptance_rate": round(accepted / total, 4) if total else 0.0,
        "first_accepted_at_s": None if first_accepted is None else round(first_accepted, 3),
        "preemptive_slow_ticks": preemptive_slow,
        "usable_frame_hits": usable,
        "usable_ratio_approx": round(usable / frames, 4) if frames else 0.0,
        "gate_s": gate_s,
        "static_gate_s": static_gate_s,
        "events": events,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="test_images")
    parser.add_argument("--output", default="runs/policy_live_compare.json")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--hold-frames", type=int, default=20)
    parser.add_argument("--gate-s", type=float, default=3.0, help="动态/非慢行时的墙钟上限")
    parser.add_argument("--static-gate-s", type=float, default=7.0, help="慢行/停车准静态时的墙钟上限")
    parser.add_argument("--min-interval-s", type=float, default=2.0)
    parser.add_argument("--reuse-fresh-s", type=float, default=2.0)
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()

    paths = load_paths(Path(args.images))
    if not paths:
        raise SystemExit("无图片")
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"输出已存在: {out}")

    if args.real:
        infer = real_factory()
        sleep_latency = False  # 真调用已耗时
        mode = "real"
    else:
        infer = mock_infer
        sleep_latency = False
        mode = "mock"

    results = []
    for name in ("naive", "combo"):
        print(f"运行 {name} ...", flush=True)
        # 每个策略独立 warmup 状态
        if args.real:
            infer = real_factory()
        row = run_policy(
            name,
            paths,
            infer,
            frames=args.frames,
            hz=args.hz,
            hold_frames=args.hold_frames,
            gate_s=args.gate_s,
            static_gate_s=args.static_gate_s,
            min_interval_s=args.min_interval_s,
            reuse_fresh_s=args.reuse_fresh_s,
            sleep_latency=sleep_latency,
        )
        summary = {k: v for k, v in row.items() if k != "events"}
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        results.append(row)

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "gate_s": args.gate_s,
        "static_gate_s": args.static_gate_s,
        "frames": args.frames,
        "hold_frames": args.hold_frames,
        "note": (
            "combo=打热/少打/打对/复用+待决策慢行；"
            "慢行/停车时采用 static_gate_s 墙钟上限（仍假设位移很小）；"
            "naive=几乎每空闲帧都打"
        ),
        "results": results,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = out.with_suffix(".csv")
    flat = [{k: v for k, v in r.items() if k != "events"} for r in results]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        writer.writeheader()
        writer.writerows(flat)
    print(f"报告: {out}\nCSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
