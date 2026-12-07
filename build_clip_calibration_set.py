#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""组装 CLIP 举手小标定集：仿真负样本 + 本地正样本 + HaGRID 开源样本。"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np


def copy_local(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def sample_paths(paths, limit: int):
    paths = list(paths)
    if len(paths) <= limit:
        return paths
    idx = np.linspace(0, len(paths) - 1, limit, dtype=int)
    return [paths[i] for i in idx]


def add_row(rows, *, rel, has_person, is_stop, source, note):
    rows.append(
        {
            "image": rel.replace("\\", "/"),
            "has_person": int(has_person),
            "is_stop_gesture": int(is_stop),
            "source": source,
            "notes": note,
        }
    )


def fetch_hagrid(out_dir: Path, n_stop: int, n_neg: int):
    from datasets import load_dataset
    from PIL import Image

    ds = load_dataset("cj-mills/hagrid-sample-30k-384p", split="train", streaming=True)
    stop_dir = out_dir / "hagrid_stop"
    neg_dir = out_dir / "hagrid_nonstop"
    stop_dir.mkdir(parents=True, exist_ok=True)
    neg_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    n_s = n_n = 0
    # label names may be int or str depending on dataset version
    for i, item in enumerate(ds):
        label = item.get("label")
        if hasattr(label, "item"):
            label = label.item()
        # class names often available via feature
        name = None
        try:
            names = ds.features["label"].names
            name = names[int(label)]
        except Exception:
            name = str(label)

        img = item["image"]
        if not isinstance(img, Image.Image):
            continue

        if name == "stop" and n_s < n_stop:
            fname = f"stop_{n_s:02d}.jpg"
            path = stop_dir / fname
            img.convert("RGB").save(path, quality=90)
            add_row(
                rows,
                rel=str(path.relative_to(out_dir.parent.parent) if False else path),
                has_person=1,
                is_stop=1,
                source="hagrid_sample_30k",
                note="HaGRID stop class; open palm stop gesture (CC-BY-SA)",
            )
            # fix relative later
            rows[-1]["image"] = str(path)
            n_s += 1
        elif name in {"no_gesture", "fist", "like", "ok", "peace"} and n_n < n_neg:
            fname = f"nonstop_{n_n:02d}_{name}.jpg"
            path = neg_dir / fname
            img.convert("RGB").save(path, quality=90)
            rows.append(
                {
                    "image": str(path),
                    "has_person": 1,
                    "is_stop_gesture": 0,
                    "source": "hagrid_sample_30k",
                    "notes": f"HaGRID {name}; not corridor stop (CC-BY-SA)",
                }
            )
            n_n += 1

        if n_s >= n_stop and n_n >= n_neg:
            break
        if i > 20000:
            break
    return rows, {"hagrid_stop": n_s, "hagrid_nonstop": n_n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/clip_calibration")
    parser.add_argument("--sim-neg", default="runs/stage2b_reprobe_mesh/frames")
    parser.add_argument("--sim-limit", type=int, default=20)
    parser.add_argument("--hagrid-stop", type=int, default=12)
    parser.add_argument("--hagrid-neg", type=int, default=12)
    parser.add_argument("--skip-hagrid", action="store_true")
    args = parser.parse_args()

    root = Path(args.out)
    img_root = root / "images"
    if root.exists():
        # keep idempotent-ish: wipe images/labels for clean rebuild
        pass
    img_root.mkdir(parents=True, exist_ok=True)

    rows = []

    # 1) local synthetic stop proxies already in repo
    for name, note in (
        ("test_images/07_stop_corridor.png", "repo synthetic corridor stop"),
        ("test_images/08_stop_door.png", "repo synthetic door stop"),
    ):
        src = Path(name)
        if not src.is_file():
            continue
        dst = img_root / "repo_pos" / src.name
        copy_local(src, dst)
        add_row(rows, rel=str(dst), has_person=1, is_stop=1, source="repo_synth", note=note)

    # 2) other local non-stop corridor scenes
    for name, note in (
        ("test_images/03_approaching.png", "approaching, not stop gesture"),
        ("test_images/05_narrow_door_single.png", "doorway stand, not stop"),
        ("test_images/09_empty_corridor.png", "empty corridor proxy"),
        ("test_images/10_two_talking.png", "talking, not stop"),
    ):
        src = Path(name)
        if not src.is_file():
            continue
        dst = img_root / "repo_neg" / src.name
        copy_local(src, dst)
        has_person = 0 if "empty" in name else 1
        # 09 may still contain a person in generated image; keep as uncertain-ish but label by prompt intent
        add_row(rows, rel=str(dst), has_person=has_person, is_stop=0, source="repo_synth", note=note)

    # 3) Stage2 mesh standing frames = strong negatives for false stop
    sim_dir = Path(args.sim_neg)
    if sim_dir.is_dir():
        sims = sample_paths(sorted(sim_dir.glob("*.png")), args.sim_limit)
        for i, src in enumerate(sims):
            dst = img_root / "sim_neg" / f"sim_{i:02d}_{src.name}"
            copy_local(src, dst)
            add_row(
                rows,
                rel=str(dst),
                has_person=1,
                is_stop=0,
                source="stage2_mesh_sim",
                note="Gazebo mesh standing; labeled NOT stop gesture",
            )

    hagrid_stats = {}
    if not args.skip_hagrid:
        hagrid_rows, hagrid_stats = fetch_hagrid(img_root, args.hagrid_stop, args.hagrid_neg)
        # rewrite paths relative-friendly absolute ok for script
        for r in hagrid_rows:
            # move already saved under img_root/hagrid_*
            rows.append(r)

    # normalize image paths to relative from project root when possible
    project = Path(".").resolve()
    for r in rows:
        p = Path(r["image"]).resolve()
        try:
            r["image"] = str(p.relative_to(project)).replace("\\", "/")
        except ValueError:
            r["image"] = str(p).replace("\\", "/")

    labels = root / "labels.csv"
    with labels.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "has_person", "is_stop_gesture", "source", "notes"])
        w.writeheader()
        w.writerows(rows)

    meta = {
        "n_images": len(rows),
        "positives": sum(int(r["is_stop_gesture"]) for r in rows),
        "negatives": sum(1 - int(r["is_stop_gesture"]) for r in rows),
        "by_source": {},
        "hagrid": hagrid_stats,
        "license_notes": [
            "HaGRID sample via cj-mills/hagrid-sample-30k-384p (derived from HaGRID, CC-BY-SA).",
            "repo_synth images are project synthetic test images, not real captures.",
            "sim_neg are Gazebo renders from this project.",
        ],
    }
    for r in rows:
        meta["by_source"][r["source"]] = meta["by_source"].get(r["source"], 0) + 1
    (root / "dataset_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("wrote", labels)


if __name__ == "__main__":
    main()
