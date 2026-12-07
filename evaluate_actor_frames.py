"""Evaluate repeated frames of one simulated actor; not an independent accuracy dataset."""
import argparse
import collections
import json
from dataclasses import asdict
from pathlib import Path

from perception_a1 import PerceptionA1
from social_nav_mvp import PerceptionRouterAgent

parser = argparse.ArgumentParser()
parser.add_argument("--directory", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
folder, out = Path(args.directory), Path(args.output)
if out.exists():
    raise SystemExit("Refusing to overwrite actor evaluation")
paths = [folder / "mesh_rgb.png"] + sorted(folder.glob("frame_*.png"))
if not all(p.is_file() for p in paths):
    raise SystemExit("Missing input frame")
model = PerceptionA1(device="cpu", prompt_mode="ensemble")
gate = PerceptionRouterAgent(None, None, min_clip_margin=.02)
frames = []
for path in paths:
    p = model.process(path, {"source": "Gazebo", "topology_desc": "未知（未推断拓扑）"})
    frames.append({"image": str(path), "person_count": len(p.persons), "persons": p.persons,
                   "clip_top1": p.clip_top1_label, "clip_top2": p.clip_top2_label,
                   "clip_margin": p.clip_margin, "cache_gate_reason": gate.cache_gate_reason(p.snapshot),
                   "perception_ms": p.elapsed_ms})
summary = {"sim_only": True, "frame_count": len(frames),
           "detected_at_least_one": sum(x["person_count"] > 0 for x in frames),
           "clip_top1_counts": dict(collections.Counter(x["clip_top1"] for x in frames)),
           "cache_gate_counts": dict(collections.Counter(str(x["cache_gate_reason"]) for x in frames)),
           "note": "Consecutive frames of one actor; not an independent dataset or real-world accuracy estimate.",
           "frames": frames}
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "frames"}, ensure_ascii=False, indent=2))
