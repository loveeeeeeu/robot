#!/usr/bin/env python3
"""向本地认知服务发一帧预热，降低首请求超时/429 导致的 ABORT_SERVICE_LOST。"""
from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18767/decide")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=90.0)
    args = parser.parse_args()
    raw = args.image.read_bytes()
    body = json.dumps(
        {
            "episode_id": "warmup",
            "epoch_id": 0,
            "request_seq": 1,
            "frame_sim_ts": 0.0,
            "frame_id": "warmup",
            "image_b64": base64.b64encode(raw).decode("ascii"),
        }
    ).encode("utf-8")
    req = urllib.request.Request(args.url, data=body, headers={"Content-Type": "application/json"})
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise SystemExit("warmup HTTP %s" % exc.code) from exc
    print(
        json.dumps(
            {
                "ok": True,
                "elapsed_s": round(time.time() - started, 3),
                "intent": payload.get("intent"),
                "a2_ms": payload.get("a2_ms"),
                "clip_top1": payload.get("clip_top1"),
                "clip_refine_reason": payload.get("clip_refine_reason"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
