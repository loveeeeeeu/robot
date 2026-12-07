"""A1 图片基准：排除加载和预热，分别记录读取、推理与端到端时间。"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from perception_a1 import PerceptionA1


def describe(values: list[float]) -> dict:
    return {"count": len(values), "mean_ms": statistics.mean(values),
            "p50_ms": float(np.percentile(values, 50)), "p95_ms": float(np.percentile(values, 95)),
            "max_ms": max(values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="test_images")
    parser.add_argument("--output", default="runs/a1_benchmark.json")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--prompt-mode", choices=["single", "ensemble"], default="ensemble")
    args = parser.parse_args()
    if args.warmup < 0 or args.frames < 1:
        parser.error("预热帧数不得为负；测量帧数必须大于 0")
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not paths:
        parser.error("没有找到图片")
    output = Path(args.output)
    if output.exists():
        parser.error("输出文件已存在；请选择新路径")
    start = time.perf_counter()
    perception = PerceptionA1(device=args.device, prompt_mode=args.prompt_mode)
    model_load_ms = (time.perf_counter() - start) * 1000
    for i in range(args.warmup):
        perception.process(paths[i % len(paths)])
    rows = []
    for i in range(args.frames):
        path = paths[i % len(paths)]
        p = perception.process(path)
        if p.yolo_inference_ms is None:
            raise RuntimeError("YOLO 未返回 inference 时长，无法报告推理统计")
        rows.append({"image": str(path), "a1_total_ms": p.elapsed_ms,
                     "image_read_ms": p.image_read_ms, "yolo_pipeline_ms": p.yolo_pipeline_ms,
                     "yolo_inference_ms": p.yolo_inference_ms, "clip_preprocess_ms": p.clip_preprocess_ms,
                     "clip_inference_ms": p.clip_inference_ms, "assembly_ms": p.assembly_ms,
                     "combined_model_inference_ms": p.yolo_inference_ms + p.clip_inference_ms})
        if (i + 1) % 10 == 0:
            print(f"测量帧 {i + 1}/{args.frames}", flush=True)
    keys = [key for key in rows[0] if key != "image"]
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "image_source": "caller-supplied; default is AI-generated", "device": args.device,
              "platform": platform.platform(), "python": platform.python_version(),
              "torch": perception.torch.__version__, "prompt_mode": args.prompt_mode,
              "unique_images": len(paths), "warmup_frames": args.warmup, "measured_frames": args.frames,
              "model_load_ms": model_load_ms,
              "definitions": {"a1_total_ms": "read/decode + YOLO pipeline + box assembly + CLIP preprocess/inference + snapshot; excludes BGE/FAISS/VLM",
                              "yolo_inference_ms": "Ultralytics inference timer only; excludes its preprocess and postprocess",
                              "clip_inference_ms": "CLIP image encoder, normalization, text scoring and transfer to CPU; CUDA synchronized",
                              "combined_model_inference_ms": "YOLO inference timer + CLIP image encoder/scoring timer",
                              "workload": "same finite image set repeated; does not prove stability under other load"},
              "summary": {key: describe([row[key] for row in rows]) for key in keys}, "samples": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"报告: {output}")


if __name__ == "__main__":
    main()
