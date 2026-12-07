# -*- coding: utf-8 -*-
"""
办法三对比实验：少打 / 打对 / 打热 对「有效时延」与 3s 门禁采纳率的影响。

默认使用可控 Mock 时延（含冷启动），不消耗 API；可用 --real 打真模型（很慢且费额度）。

实验假设（对齐项目门禁口径）:
  - 相机 10 Hz 回放 test_images
  - 响应墙钟年龄 > --gate-s（默认 3.0）则丢弃
  - 同一时刻最多 1 个在途 VLM（与 CognitiveWorker 单槽一致）

策略:
  A_naive     : 无预热；空闲就对每帧发起（受单槽限制）
  B_warmup    : 先 warmup，再同 A
  C_less      : warmup + 最低间隔 --min-interval-s（少打）
  D_targeted  : warmup + 仅「需要社交精决策」的帧才打（打对）
  E_combo     : warmup + 打对 + 最低间隔 + 若已有新鲜采纳则跳过

运行:
  python benchmark_vlm_policy.py --output runs/vlm_policy_mock.json
  python benchmark_vlm_policy.py --real --frames 30 --output runs/vlm_policy_real.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


def needs_vlm_by_name(path: Path) -> bool:
    """打对：空走廊等可先不走 VLM；社交语义帧才打。文件名启发式，非真值标签。"""
    name = path.name.lower()
    if "empty" in name:
        return False
    return True


def scene_key(path: Path) -> str:
    return path.stem.split("_", 1)[-1] if "_" in path.stem else path.stem


@dataclass
class MockVLM:
    cold_s: float = 4.5
    warm_s: float = 2.2
    calls: int = 0
    warmed: bool = False

    def reset(self) -> None:
        self.calls = 0
        self.warmed = False

    def infer(self, _image: Path, warmup: bool = False) -> Tuple[float, str]:
        self.calls += 1
        latency = self.cold_s if not self.warmed else self.warm_s
        # 真实 sleep 便于 --real 对照外的墙钟体感；对比实验用虚拟时钟时不 sleep
        if warmup:
            self.warmed = True
        else:
            self.warmed = True
        return latency, "STOP" if "stop" in _image.name.lower() else "SLOW_DOWN"


@dataclass
class RealVLM:
    client: object
    calls: int = 0
    warmed: bool = False

    def reset(self) -> None:
        self.calls = 0
        self.warmed = False

    def infer(self, image: Path, warmup: bool = False) -> Tuple[float, str]:
        self.calls += 1
        t0 = time.perf_counter()
        direction, speed, _ = self.client.decide_social_action(
            descriptor=f"image:{image.name}",
            l1_rule="保持安全礼貌通行。",
            l2_lesson=None,
            image_path=str(image),
        )
        latency = time.perf_counter() - t0
        self.warmed = True
        return latency, speed


@dataclass
class Pending:
    start_t: float
    finish_t: float
    image: Path
    is_warmup: bool


@dataclass
class PolicyConfig:
    name: str
    do_warmup: bool
    min_interval_s: float
    targeted: bool
    reuse_fresh_s: float  # >0 时：已有采纳且年龄小于该值则不再打


@dataclass
class RunMetrics:
    policy: str
    frames: int
    duration_s: float
    calls_started: int
    warmup_calls: int
    decision_calls: int
    accepted: int
    discarded_over_gate: int
    acceptance_rate: float
    first_accepted_at_s: Optional[float]
    frames_with_usable: int
    usable_frame_ratio: float
    mean_decision_latency_s: float
    p50_decision_latency_s: float
    latencies_s: List[float] = field(default_factory=list)


def frame_path(paths: List[Path], index: int, hold_frames: int) -> Path:
    """连续 hold_frames 帧使用同一张图，模拟准静态社交场景。"""
    hold = max(1, hold_frames)
    return paths[(index // hold) % len(paths)]


def simulate_policy(
    paths: List[Path],
    policy: PolicyConfig,
    backend: object,
    *,
    hz: float,
    frames: int,
    gate_s: float,
    sleep_real: bool,
    hold_frames: int = 20,
) -> RunMetrics:
    backend.reset()
    dt = 1.0 / hz
    now = 0.0
    pending: Optional[Pending] = None
    last_launch_t = -1e9
    last_scene: Optional[str] = None
    accepted_at: Optional[float] = None
    accepted_intent: Optional[str] = None
    first_accepted: Optional[float] = None
    usable_frames = 0
    accepted = 0
    discarded = 0
    warmup_calls = 0
    decision_calls = 0
    latencies: List[float] = []
    calls_started = 0

    # 预热：在 t=0 前完成（不计入门禁丢弃，只为打热）
    if policy.do_warmup:
        lat, _ = backend.infer(paths[0], warmup=True)
        if sleep_real:
            time.sleep(lat)
        warmup_calls += 1
        calls_started += 1

    for i in range(frames):
        path = frame_path(paths, i, hold_frames)
        # 完成到期请求
        if pending is not None and now >= pending.finish_t:
            age = pending.finish_t - pending.start_t  # 发出到完成的时延；采纳时年龄≈时延（立即处理）
            latencies.append(age)
            if pending.is_warmup:
                pass
            elif age > gate_s:
                discarded += 1
            else:
                accepted += 1
                accepted_at = pending.finish_t
                accepted_intent = "OK"
                if first_accepted is None:
                    first_accepted = pending.finish_t
            pending = None

        # 可用性：采纳后在 gate_s 内视为仍可用（简化墙钟新鲜度）
        usable = (
            accepted_at is not None
            and accepted_intent is not None
            and (now - accepted_at) <= gate_s
        )
        if usable:
            usable_frames += 1

        # 是否发起新请求
        can_launch = pending is None
        interval_ok = (now - last_launch_t) >= policy.min_interval_s
        need = True
        if policy.targeted:
            changed = scene_key(path) != last_scene
            need = needs_vlm_by_name(path) and (changed or accepted_at is None or not usable)
        if policy.reuse_fresh_s > 0 and accepted_at is not None and (now - accepted_at) < policy.reuse_fresh_s:
            need = False

        if can_launch and interval_ok and need:
            lat, _intent = backend.infer(path, warmup=False)
            if sleep_real:
                # 真实模式下同步等待，推进逻辑时间与墙钟对齐
                time.sleep(lat)
                finish = now + lat
            else:
                finish = now + lat
            pending = Pending(start_t=now, finish_t=finish, image=path, is_warmup=False)
            last_launch_t = now
            decision_calls += 1
            calls_started += 1
            if sleep_real:
                # 同步完成后立刻结算
                age = lat
                latencies.append(age)
                if age > gate_s:
                    discarded += 1
                else:
                    accepted += 1
                    accepted_at = finish
                    accepted_intent = "OK"
                    if first_accepted is None:
                        first_accepted = finish
                pending = None
                now = finish
                last_scene = scene_key(path)
                continue

        last_scene = scene_key(path)
        now += dt

    # flush trailing pending at end of timeline
    if pending is not None:
        age = pending.finish_t - pending.start_t
        latencies.append(age)
        decision_calls = max(decision_calls, 1)
        if age > gate_s:
            discarded += 1
        else:
            accepted += 1
            if first_accepted is None:
                first_accepted = pending.finish_t
        # count remaining usable frames roughly
        pending = None

    decision_latencies = latencies[warmup_calls:] if policy.do_warmup and latencies else latencies
    # latencies list includes only decision completions in our accounting when warmup separate
    # Actually warmup latency not appended in virtual mode - good.
    if not decision_latencies and latencies:
        decision_latencies = latencies

    def pct(xs: List[float], p: float) -> float:
        if not xs:
            return 0.0
        xs = sorted(xs)
        k = int(round((p / 100.0) * (len(xs) - 1)))
        return xs[k]

    total_decisions = accepted + discarded
    return RunMetrics(
        policy=policy.name,
        frames=frames,
        duration_s=frames * dt if not sleep_real else now,
        calls_started=calls_started,
        warmup_calls=warmup_calls,
        decision_calls=decision_calls,
        accepted=accepted,
        discarded_over_gate=discarded,
        acceptance_rate=(accepted / total_decisions) if total_decisions else 0.0,
        first_accepted_at_s=first_accepted,
        frames_with_usable=usable_frames,
        usable_frame_ratio=usable_frames / frames if frames else 0.0,
        mean_decision_latency_s=statistics.mean(decision_latencies) if decision_latencies else 0.0,
        p50_decision_latency_s=pct(decision_latencies, 50),
        latencies_s=decision_latencies,
    )


POLICIES = [
    PolicyConfig("A_naive", do_warmup=False, min_interval_s=0.0, targeted=False, reuse_fresh_s=0.0),
    PolicyConfig("B_warmup", do_warmup=True, min_interval_s=0.0, targeted=False, reuse_fresh_s=0.0),
    PolicyConfig("C_less", do_warmup=True, min_interval_s=1.0, targeted=False, reuse_fresh_s=0.0),
    PolicyConfig("D_targeted", do_warmup=True, min_interval_s=0.0, targeted=True, reuse_fresh_s=0.0),
    PolicyConfig("E_combo", do_warmup=True, min_interval_s=1.0, targeted=True, reuse_fresh_s=2.0),
]


def metrics_to_dict(m: RunMetrics) -> dict:
    return {
        "policy": m.policy,
        "frames": m.frames,
        "duration_s": round(m.duration_s, 3),
        "calls_started": m.calls_started,
        "warmup_calls": m.warmup_calls,
        "decision_calls": m.decision_calls,
        "accepted": m.accepted,
        "discarded_over_gate": m.discarded_over_gate,
        "acceptance_rate": round(m.acceptance_rate, 4),
        "first_accepted_at_s": None if m.first_accepted_at_s is None else round(m.first_accepted_at_s, 3),
        "frames_with_usable": m.frames_with_usable,
        "usable_frame_ratio": round(m.usable_frame_ratio, 4),
        "mean_decision_latency_s": round(m.mean_decision_latency_s, 3),
        "p50_decision_latency_s": round(m.p50_decision_latency_s, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="办法三：VLM 调用策略对比实验")
    parser.add_argument("--images", default="test_images")
    parser.add_argument("--output", default="runs/vlm_policy_compare.json")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--hz", type=float, default=10.0)
    parser.add_argument("--gate-s", type=float, default=3.0)
    parser.add_argument("--cold-s", type=float, default=4.5, help="Mock 冷启动时延（>gate 以突出打热）")
    parser.add_argument("--warm-s", type=float, default=1.0, help="Mock 稳态时延（<gate；较短以便少打差异可见）")
    parser.add_argument("--real", action="store_true", help="调用真实 Qwen（费额度，建议减小 --frames）")
    parser.add_argument("--min-interval-s", type=float, default=2.0, help="C/E 少打间隔")
    parser.add_argument(
        "--hold-frames",
        type=int,
        default=20,
        help="同一图片连续占用帧数（10Hz*20=2s，模拟静态场景）",
    )
    args = parser.parse_args()

    paths = sorted(
        p for p in Path(args.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not paths:
        raise SystemExit("未找到图片")
    out = Path(args.output)
    if out.exists():
        raise SystemExit(f"输出已存在，请换路径: {out}")

    policies = []
    for p in POLICIES:
        if p.name in {"C_less", "E_combo"}:
            policies.append(
                PolicyConfig(p.name, p.do_warmup, args.min_interval_s, p.targeted, p.reuse_fresh_s)
            )
        else:
            policies.append(p)

    if args.real:
        from adapters import QwenVLClient, load_local_env

        load_local_env()
        backend: object = RealVLM(client=QwenVLClient(fallback_latency_sec=0.0, max_retries=1))
        sleep_real = True
        mode = "real_api"
    else:
        backend = MockVLM(cold_s=args.cold_s, warm_s=args.warm_s)
        sleep_real = False
        mode = "mock_latency"

    rows = []
    for policy in policies:
        print(f"运行策略 {policy.name} ...", flush=True)
        # 每个策略独立 backend 状态
        if args.real:
            from adapters import QwenVLClient

            b: object = RealVLM(client=QwenVLClient(fallback_latency_sec=0.0, max_retries=1))
        else:
            b = MockVLM(cold_s=args.cold_s, warm_s=args.warm_s)
        m = simulate_policy(
            paths,
            policy,
            b,
            hz=args.hz,
            frames=args.frames,
            gate_s=args.gate_s,
            sleep_real=sleep_real,
            hold_frames=args.hold_frames,
        )
        rows.append(m)
        d = metrics_to_dict(m)
        print(
            f"  calls={d['calls_started']} accepted={d['accepted']} "
            f"discarded={d['discarded_over_gate']} accept_rate={d['acceptance_rate']:.2%} "
            f"usable={d['usable_frame_ratio']:.2%} first_ok={d['first_accepted_at_s']}",
            flush=True,
        )

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "gate_s": args.gate_s,
        "hz": args.hz,
        "frames": args.frames,
        "hold_frames": args.hold_frames,
        "cold_s": None if args.real else args.cold_s,
        "warm_s": None if args.real else args.warm_s,
        "images": [p.name for p in paths],
        "definitions": {
            "acceptance_rate": "完成决策中墙钟时延<=gate_s 的比例",
            "usable_frame_ratio": "拥有未过期采纳结果的帧占比（简化新鲜度）",
            "hold_frames": "同一场景连续帧数，用于模拟准静态社交场景",
            "A_naive": "无预热，空闲即打",
            "B_warmup": "先打热再空闲即打",
            "C_less": "打热+最低调用间隔（少打）",
            "D_targeted": "打热+仅社交相关/场景变化才打（打对）",
            "E_combo": "打热+打对+少打+新鲜结果复用",
        },
        "results": [metrics_to_dict(m) for m in rows],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_path = out.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(report["results"][0].keys()))
        writer.writeheader()
        writer.writerows(report["results"])
    print(f"\n报告: {out}")
    print(f"CSV:   {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
