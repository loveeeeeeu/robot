"""Controlled, one-image exploratory probe; does not write memory or operate ROS."""
import argparse
import json
import time
from pathlib import Path

from adapters import QwenVLClient, load_local_env

parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
output = Path(args.output)
if output.exists():
    raise SystemExit("Refusing to overwrite descriptor probe")
load_local_env(override=True)
vlm = QwenVLClient(strict_vision=True, max_retries=0, timeout_sec=45)
if vlm._client is None:
    raise RuntimeError("strict VLM client unavailable")
layout = "布局:检测人数1;图像位置:右;行人距离未知 | 物理拓扑:未知（未推断拓扑）"
variants = {"clip_label": "社交活动:行人举手停止 | " + layout,
            "unconfirmed": "社交活动:未知，手势未确认，请结合原图判断 | " + layout}
rows = []
for name, descriptor in variants.items():
    started = time.monotonic()
    direction, speed, reason = vlm.decide_social_action(
        descriptor, l1_rule="结合现场礼貌让行，确保安全，必要时停等。", l2_lesson=None,
        image_path=str(Path(args.image).resolve()))
    rows.append({"variant": name, "descriptor": descriptor, "direction": direction, "speed": speed,
                 "reason": reason, "elapsed_s": time.monotonic() - started, "model": vlm.model})
result = {"sim_only": True, "image": str(Path(args.image).resolve()), "results": rows,
          "note": "One image and one response per variant, fixed L1 rule; not evidence of a general bias rate."}
output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
