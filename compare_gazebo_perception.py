"""Compare existing simulator frames through the real local YOLO/CLIP pipeline."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from perception_a1 import PerceptionA1
from social_nav_mvp import PerceptionRouterAgent

parser = argparse.ArgumentParser()
parser.add_argument("--original", required=True)
parser.add_argument("--actor", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
out = Path(args.output)
if out.exists():
    raise SystemExit("Refusing to overwrite perception comparison")
engine = PerceptionA1(device="cpu", prompt_mode="ensemble")
router = PerceptionRouterAgent(None, None, min_clip_margin=.02)
result = {"sim_only": True, "samples": {}}
for name, path in (("simplified", args.original), ("actor", args.actor)):
    p = engine.process(path, {"source": "Gazebo", "topology_desc": "未知（未推断拓扑）"})
    item = asdict(p)
    item["cache_gate_reason"] = router.cache_gate_reason(p.snapshot)
    item["image_path"] = str(Path(path).resolve())
    result["samples"][name] = item
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
for name, item in result["samples"].items():
    print(json.dumps({"sample": name, "person_count": len(item["persons"]), "persons": item["persons"],
                      "clip_top1": item["clip_top1_label"], "clip_margin": item["clip_margin"],
                      "cache_gate_reason": item["cache_gate_reason"]}, ensure_ascii=False))
