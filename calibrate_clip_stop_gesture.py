#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对 labels.csv 跑 CLIP/YOLO，扫描举手分差门槛并给出建议。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from perception_a1 import PerceptionA1


def load_labels(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def metrics_at(rows, thr: float):
    # predicted stop if top1==举手 and margin>=thr and person_count>0
    tp = fp = tn = fn = 0
    for r in rows:
        gt = int(r["gt_stop"])
        pred = int(r["clip_top1"] == "行人举手停止" and r["person_count"] > 0 and r["margin"] >= thr)
        if pred and gt:
            tp += 1
        elif pred and not gt:
            fp += 1
        elif (not pred) and (not gt):
            tn += 1
        else:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * prec * rec / (prec + rec)) if prec is not None and rec is not None and (prec + rec) else None
    return {
        "threshold": thr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": None if prec is None else round(prec, 4),
        "recall": None if rec is None else round(rec, 4),
        "f1": None if f1 is None else round(f1, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="runs/clip_calibration/labels.csv")
    parser.add_argument("--out", default="runs/clip_calibration/report.json")
    parser.add_argument("--thresholds", default="0.02,0.03,0.05,0.08,0.10")
    args = parser.parse_args()

    labels = load_labels(Path(args.labels))
    engine = PerceptionA1(device="cpu")
    scored = []
    for row in labels:
        path = Path(row["image"])
        p = engine.process(path, {"source": "calibration", "topology_desc": "未知"})
        scored.append(
            {
                "image": row["image"],
                "source": row.get("source", ""),
                "gt_person": int(row["has_person"]),
                "gt_stop": int(row["is_stop_gesture"]),
                "person_count": len(p.persons),
                "clip_top1": p.clip_top1_label,
                "clip_top2": p.clip_top2_label,
                "margin": round(float(p.clip_margin), 6),
                "notes": row.get("notes", ""),
            }
        )

    thresholds = [float(x) for x in args.thresholds.split(",")]
    sweep = [metrics_at(scored, t) for t in thresholds]

    # 先尽量少假阳；同分差时偏向更保守的 0.05（仿真假举手分差常擦 0.03）
    def key(m):
        f1 = m["f1"] if m["f1"] is not None else -1
        rec = m["recall"] if m["recall"] is not None else -1
        prefer05 = 1 if abs(m["threshold"] - 0.05) < 1e-9 else 0
        return (-m["fp"], f1, rec, prefer05)

    best = sorted(sweep, key=key, reverse=True)[0]

    # domain split
    by_domain = {}
    for domain in sorted({r["source"] for r in scored}):
        subset = [r for r in scored if r["source"] == domain]
        by_domain[domain] = {
            "n": len(subset),
            "gt_stop": sum(r["gt_stop"] for r in subset),
            "hand_top1": sum(1 for r in subset if r["clip_top1"] == "行人举手停止"),
            "at_best": metrics_at(subset, best["threshold"]),
        }

    report = {
        "n": len(scored),
        "positives": sum(r["gt_stop"] for r in scored),
        "negatives": sum(1 - r["gt_stop"] for r in scored),
        "baseline_hand_top1": sum(1 for r in scored if r["clip_top1"] == "行人举手停止"),
        "baseline_hand_top1_on_neg": sum(
            1 for r in scored if r["clip_top1"] == "行人举手停止" and r["gt_stop"] == 0
        ),
        "sweep": sweep,
        "recommended_threshold": best["threshold"],
        "recommended_metrics": best,
        "by_source": by_domain,
        "caveats": [
            "HaGRID stop 是近景手势，不是走廊全身行人；只能作正样本代理。",
            "仿真负样本与开源正样本域不同，门槛只能当试验值。",
            "建议后续补走廊场景真举手图后重标定。",
        ],
        "samples": scored,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # also write compact csv predictions
    pred_csv = out.with_name("predictions.csv")
    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        fields = [
            "image",
            "source",
            "gt_stop",
            "person_count",
            "clip_top1",
            "margin",
            "pred_at_recommended",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in scored:
            pred = int(
                r["clip_top1"] == "行人举手停止"
                and r["person_count"] > 0
                and r["margin"] >= best["threshold"]
            )
            w.writerow(
                {
                    "image": r["image"],
                    "source": r["source"],
                    "gt_stop": r["gt_stop"],
                    "person_count": r["person_count"],
                    "clip_top1": r["clip_top1"],
                    "margin": r["margin"],
                    "pred_at_recommended": pred,
                }
            )

    print(json.dumps({k: report[k] for k in report if k != "samples"}, ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
