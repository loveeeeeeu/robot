"""合成图离线联调；严格视觉模式默认不回退。请勿将模拟验真缓存用于实机。"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from adapters import (BgeFaissEmbedder, DecisionCsvLogger, FaissDualLayerMemoryStore,
                      FaissSemanticCacheStore, MemoryPersistence, QwenVLClient, calibrate_hit_threshold, load_local_env)
from perception_a1 import PerceptionA1
from social_nav_mvp import (AsyncReflectionAgent, ExecutionMonitorAgent, PerceptionRouterAgent,
                            SocialDecisionAgent, TelemetrySample)


class PhotoLogger(DecisionCsvLogger):
    FIELDNAMES = DecisionCsvLogger.FIELDNAMES + [
        "image", "image_source", "sensor_source", "perception_ms", "routing_ms",
        "vlm_mode", "requested_model", "actual_model", "status", "error", "telemetry_source",
        "prompt_mode", "clip_top1_label", "clip_top1_score", "clip_top2_label", "clip_top2_score",
        "clip_margin", "clip_margin_threshold", "confidence_gate", "cache_gate_reason", "yolo_person_count"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="test_images")
    ap.add_argument("--output", default="runs/synthetic_photo_e2e")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--prompt-mode", choices=["single", "ensemble"], default="ensemble")
    ap.add_argument("--min-clip-margin", type=float, default=0.02,
                    help="试验性 Top-1/Top-2 余弦分差门限，非经过标定的概率")
    ap.add_argument("--disable-confidence-gate", action="store_true", help="关闭门控，仅用于消融实验")
    ap.add_argument("--vision-model", help="显式指定已开通的视觉模型")
    ap.add_argument("--env-prefer-file", action="store_true", help="让本进程的项目 .env 覆盖同名环境变量")
    ap.add_argument("--image-source", choices=["generated", "camera", "unknown"], default="generated")
    ap.add_argument("--text-only", action="store_true", help="明确使用纯文本 Qwen；不视为多模态通过")
    ap.add_argument("--simulate-execution", action="store_true", help="使用模拟遥测演示 A3/A4 和缓存；不得用于实机")
    ap.add_argument("--simulate-anomaly", action="store_true", help="第一帧注入模拟近距异常以演示带图反思和 L2")
    args = ap.parse_args()
    if args.simulate_anomaly and not args.simulate_execution:
        ap.error("--simulate-anomaly 需要 --simulate-execution")
    if args.text_only and not args.disable_confidence_gate:
        ap.error("置信度门控要求低置信度时发送原图；--text-only 需显式 --disable-confidence-gate")
    if args.env_prefer_file:
        load_local_env(override=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "decision_metrics.csv"
    if csv_path.exists() or (output / "memory_store.json").exists():
        raise SystemExit("输出目录已有运行结果；请选择新的 --output，避免覆盖。")
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise SystemExit("没有找到图片")

    embedder = BgeFaissEmbedder(device=args.device)
    calibration = calibrate_hit_threshold(embedder)
    if calibration["suggested_theta_hit"] is None:
        raise RuntimeError("标定样本无法分离；请补充人工标注样本后设定阈值")
    theta = calibration["suggested_theta_hit"]
    cache = FaissSemanticCacheStore(embedder, hit_threshold=theta, require_same_activity=True)
    if cache._index.backend != "faiss.IndexFlatIP":
        raise RuntimeError("真实测试要求 FAISS 后端")
    memory = FaissDualLayerMemoryStore(embedder)
    vlm = QwenVLClient(strict_vision=True, max_retries=0, timeout_sec=45, vision_model=args.vision_model)
    router = PerceptionRouterAgent(embedder, cache,
                                  min_clip_margin=None if args.disable_confidence_gate else args.min_clip_margin)
    a2 = SocialDecisionAgent(memory, vlm)
    a3 = ExecutionMonitorAgent()
    a4 = AsyncReflectionAgent(cache, memory, vlm)
    logger = PhotoLogger(csv_path)
    perception = PerceptionA1(device=args.device, prompt_mode=args.prompt_mode)
    snapshots = []
    errors = 0
    # 重复第一张，仅在启用模拟执行时演示回填后的缓存命中。
    frames = paths + ([paths[0]] if args.simulate_execution else [])
    try:
        for frame_no, path in enumerate(frames):
            near_dist = 0.35 if args.simulate_anomaly and frame_no == 0 else 1.5
            sensors = {"source": "模拟", "min_human_dist_m": near_dist,
                       "topology_desc": "未知，未模拟拓扑"}
            p = perception.process(path, sensors)
            snapshots.append({"image": str(path), **asdict(p)})
            desc, vec, hit, sim, routing_ms = router.perceive_and_route(p.snapshot)
            gate_reason = router.cache_gate_reason(p.snapshot)
            gate_status = "force_miss" if gate_reason else "disabled" if args.disable_confidence_gate else "pass"
            action = None
            feedback = None
            error = ""
            a2_ms = 0.0
            vlm.model = ""
            decision_start = time.perf_counter()
            try:
                if hit:
                    action = hit.action
                else:
                    if gate_reason and args.text_only:
                        raise RuntimeError("检测器冲突或低置信度时必须使用带原图的视觉模型")
                    decision_desc = desc
                    if gate_reason:
                        decision_desc += f" | 注意:A1活动标签不确定或检测器冲突({gate_reason})，请优先根据图片判断，勿把标签当作事实。"
                    action, _, _, a2_ms = a2.decide(decision_desc, vec, image_path=None if args.text_only else str(path))
                if args.simulate_execution:
                    telemetry = TelemetrySample(0.2, 0.2, 0.5, near_dist, 0.0)
                    feedback = a3.execute_and_monitor(desc, vec, action, telemetry,
                                                      cache_entry_id=hit.entry_id if hit else None,
                                                      image_ref=str(path))
                    feedback.cacheable = gate_reason is None
                    a4.submit_feedback(feedback)
                    a4.wait_until_idle()
                    if a4.errors:
                        raise RuntimeError(f"A4 反思失败: {a4.errors[-1]}")
            except Exception as exc:
                a2_ms = (time.perf_counter() - decision_start) * 1000
                errors += 1
                error = str(exc)[:500]
                print(f"FAILED {path.name}: {error}")
            logger.log({"timestamp": datetime.now(timezone.utc).isoformat(), "descriptor": desc,
                        "hit_miss": "HIT" if hit else "MISS", "max_sim": f"{sim:.4f}",
                        "action_source": action.source if action else "", "direction": action.direction if action else "",
                        "speed": action.speed if action else "", "total_ms": f"{p.elapsed_ms + routing_ms + a2_ms:.2f}",
                        "is_anomaly": feedback.is_anomaly if feedback else "", "anomaly_type": feedback.anomaly_type if feedback else "",
                        "cache_size": cache.size(), "l2_count": memory.l2_count(), "image": str(path),
                        "image_source": args.image_source, "sensor_source": p.sensor_source,
                        "perception_ms": f"{p.elapsed_ms:.2f}", "routing_ms": f"{routing_ms:.2f}",
                        "vlm_mode": "cache" if hit else "text" if args.text_only else "vision",
                        "requested_model": "" if hit else vlm.text_model if args.text_only else vlm.vision_model,
                        "actual_model": vlm.model if not error and not hit else "", "status": "error" if error else "ok", "error": error,
                        "telemetry_source": "simulated" if args.simulate_execution else "not_provided",
                        "prompt_mode": p.prompt_mode, "clip_top1_label": p.clip_top1_label,
                        "clip_top1_score": p.clip_top1_score, "clip_top2_label": p.clip_top2_label,
                        "clip_top2_score": p.clip_top2_score, "clip_margin": p.clip_margin,
                        "clip_margin_threshold": "" if args.disable_confidence_gate else args.min_clip_margin,
                        "confidence_gate": gate_status, "cache_gate_reason": gate_reason or "",
                        "yolo_person_count": p.snapshot.person_count})
            print(f"{path.name}: people={len(p.persons)} tag={p.snapshot.activity_tag} perception={p.elapsed_ms:.1f}ms status={'error' if error else 'ok'}")
    finally:
        a4.shutdown()
        MemoryPersistence(output / "memory_store.json").save(cache, memory, metadata={
            "simulated_execution": args.simulate_execution, "image_source": args.image_source,
            "simulated_anomaly": args.simulate_anomaly,
            "sensor_source": "simulated", "embedding": embedder.backend, "theta_hit": theta,
            "vlm_mode": "text_only" if args.text_only else "strict_vision",
            "prompt_mode": args.prompt_mode, "min_clip_margin": None if args.disable_confidence_gate else args.min_clip_margin})
        (output / "perception_results.json").write_text(json.dumps(snapshots, ensure_ascii=False, indent=2), encoding="utf-8")
        times = [x["elapsed_ms"] for x in snapshots]
        report = {"image_source": args.image_source, "sensor_source": "simulated", "telemetry_source": "simulated" if args.simulate_execution else "not provided",
                  "cache_verification": "simulated, not real-world verified", "embedding": embedder.backend,
                  "cache_backend": cache._index.backend, "calibration": calibration,
                  "mode": "text_only" if args.text_only else "strict_vision", "errors": errors,
                  "prompt_mode": args.prompt_mode, "min_clip_margin": None if args.disable_confidence_gate else args.min_clip_margin,
                  "threshold_note": "未标定的试验值，分数差不是概率",
                  "device": args.device, "perception_ms": {"count": len(times), "mean": statistics.mean(times) if times else None,
                  "median": statistics.median(times) if times else None, "max": max(times) if times else None}}
        (output / "run_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
