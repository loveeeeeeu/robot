#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐项验证 CLIP 优化思路（基于现有仿真帧与测试图）。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from PIL import Image, ImageOps

from perception_a1 import LABELS, PerceptionA1
from ros1_nav.stop_evidence import demote_stop_if_unproven


def sample_paths(pattern: str, limit: int) -> List[Path]:
    paths = sorted(Path().glob(pattern))
    if not paths:
        return []
    if len(paths) <= limit:
        return paths
    idx = np.linspace(0, len(paths) - 1, limit, dtype=int)
    return [paths[i] for i in idx]


def run_baseline(engine: PerceptionA1, paths: Sequence[Path]) -> List[Dict]:
    rows = []
    for path in paths:
        p = engine.process(path, {"source": "verify", "topology_desc": "未知"})
        rows.append(
            {
                "file": str(path),
                "top1": p.clip_top1_label,
                "margin": p.clip_margin,
                "person_count": len(p.persons),
            }
        )
    return rows


def strict_gesture_prompt_labels() -> Dict[str, Sequence[str]]:
    tuned = dict(LABELS)
    tuned["行人举手停止"] = (
        "A person facing the camera with one hand raised above shoulder, open palm clearly visible toward camera.",
        "A clear stop gesture: palm facing camera, arm lifted, explicit stopping signal.",
        "Pedestrian explicitly signaling STOP with raised open hand and visible palm.",
    )
    tuned["行人站立手臂下垂"] = (
        "A standing person with both arms down, no stop gesture.",
        "Pedestrian standing naturally, hands not raised, no open palm signal.",
        "A person facing or side-on without any raised-hand stop sign.",
    )
    return tuned


def run_tuned_clip(paths: Sequence[Path], prompt_mode: str = "ensemble") -> List[Dict]:
    import torch
    import open_clip

    labels = strict_gesture_prompt_labels()
    model_name = "ViT-B-32"
    pretrained = "laion2b_s34b_b79k"
    device = torch.device("cpu")
    clip, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=device)
    clip.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    with torch.inference_mode():
        prompts = [p for variants in labels.values() for p in (variants[:1] if prompt_mode == "single" else variants)]
        text = clip.encode_text(tokenizer(prompts).to(device))
        text = text / text.norm(dim=-1, keepdim=True)
        count = 1 if prompt_mode == "single" else 3
        text = text.reshape(len(labels), count, -1).mean(dim=1)
        text_features = text / text.norm(dim=-1, keepdim=True)
    names = list(labels.keys())

    out = []
    for path in paths:
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        x = preprocess(rgb).unsqueeze(0).to(device)
        with torch.inference_mode():
            feat = clip.encode_image(x)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            scores = (feat @ text_features.T)[0].float().cpu().tolist()
        ranked = sorted(zip(names, scores), key=lambda it: it[1], reverse=True)
        out.append({"file": str(path), "top1": ranked[0][0], "margin": ranked[0][1] - ranked[1][1]})
    return out


def count_hand(rows: Sequence[Dict], hand_label: str = "行人举手停止") -> int:
    return sum(1 for r in rows if r["top1"] == hand_label)


def sweep_margin(rows: Sequence[Dict], thresholds: Sequence[float]) -> Dict[str, int]:
    out = {}
    for t in thresholds:
        out[f"{t:.2f}"] = sum(1 for r in rows if r["top1"] == "行人举手停止" and r["person_count"] > 0 and r["margin"] >= t)
    return out


def method4_no_auto_stop(service_jsonl: Path) -> Dict:
    rows = [json.loads(l) for l in service_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    dec = [r for r in rows if r.get("event") == "decision"]
    raw = Counter(r.get("raw_intent", r.get("intent")) for r in dec)
    after = Counter()
    reasons = Counter()
    for r in dec:
        final, reason, _ = demote_stop_if_unproven(
            r.get("raw_intent", r.get("intent")),
            person_count=r.get("person_count"),
            persons=r.get("persons"),
            clip_top1=r.get("clip_top1"),
            clip_margin=r.get("clip_margin"),
            cache_gate=r.get("cache_gate"),
        )
        after[final] += 1
        if reason:
            reasons[reason] += 1
    return {"raw_intents": dict(raw), "after_gate": dict(after), "demote_reasons": dict(reasons)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neg-glob", default="runs/stage2b_reprobe_mesh/frames/*.png")
    parser.add_argument("--neg-limit", type=int, default=24)
    parser.add_argument("--pos-list", nargs="*", default=["test_images/07_stop_corridor.png", "test_images/08_stop_door.png"])
    parser.add_argument("--service-log", default="runs/stage2b_reprobe_mesh/service.jsonl")
    parser.add_argument("--out", default="runs/clip_verify/summary.json")
    args = parser.parse_args()

    neg = sample_paths(args.neg_glob, args.neg_limit)
    pos = [Path(p) for p in args.pos_list if Path(p).is_file()]
    engine = PerceptionA1(device="cpu")
    neg_base = run_baseline(engine, neg)
    pos_base = run_baseline(engine, pos)

    all_paths = neg + pos
    tuned = run_tuned_clip(all_paths)
    tuned_by_file = {r["file"]: r for r in tuned}
    neg_tuned = [tuned_by_file[str(p)] for p in neg]
    pos_tuned = [tuned_by_file[str(p)] for p in pos]

    result = {
        "dataset": {"neg_count": len(neg), "pos_proxy_count": len(pos)},
        "method1_secondary_gate": {
            "desc": "举手二级门控（需yolo>0且margin过门）",
            "neg_hand_top1_baseline": count_hand(neg_base),
            "pos_hand_top1_baseline": count_hand(pos_base),
            "hand_accept_at_0.05_neg": sweep_margin(neg_base, [0.05])["0.05"],
            "hand_accept_at_0.05_pos": sweep_margin(pos_base, [0.05])["0.05"],
        },
        "method2_prompt_tuning": {
            "desc": "严格举手提示 + 站立手臂下垂负类",
            "neg_hand_top1_baseline": count_hand(neg_base),
            "neg_hand_top1_tuned": count_hand(neg_tuned),
            "pos_hand_top1_baseline": count_hand(pos_base),
            "pos_hand_top1_tuned": count_hand(pos_tuned),
            "neg_top1_dist_tuned": dict(Counter(r["top1"] for r in neg_tuned)),
        },
        "method3_margin_sweep": {
            "neg": sweep_margin(neg_base, [0.02, 0.03, 0.05, 0.08, 0.10]),
            "pos_proxy": sweep_margin(pos_base, [0.02, 0.03, 0.05, 0.08, 0.10]),
        },
        "method4_no_auto_stop": method4_no_auto_stop(Path(args.service_log)),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
