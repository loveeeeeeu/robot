"""One real-model read-only decision on a Gazebo actor frame; no feedback or memory writes."""
import argparse
import base64
import json
import time
from pathlib import Path

from cognitive_service import ReadOnlyEngine

parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
path, output = Path(args.image), Path(args.output)
if output.exists():
    raise SystemExit("Refusing to overwrite real-model smoke result")
engine = ReadOnlyEngine()
started = time.monotonic()
decision = engine.decide({"image_b64": base64.b64encode(path.read_bytes()).decode("ascii")})
duration = time.monotonic() - started
result = {"sim_only": True, "image": str(path.resolve()), "elapsed_s": duration,
          "over_3s": duration > 3, "decision": decision,
          "note": "One image only; standalone host timing excludes ROS and network transfer."}
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
