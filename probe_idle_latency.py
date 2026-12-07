#!/usr/bin/env python3
"""Probe whether the first /decide after an idle gap is slow (stage3a episode-2 abort_service_lost)."""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def decide(url: str, raw: bytes, seq: int) -> dict:
    body = json.dumps(
        {
            "episode_id": "idle-probe",
            "epoch_id": 0,
            "request_seq": seq,
            "frame_sim_ts": float(seq),
            "frame_id": "probe-%d" % seq,
            "image_b64": base64.b64encode(raw).decode("ascii"),
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=90) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return {
        "seq": seq,
        "wall_s": round(time.perf_counter() - started, 2),
        "a2_ms": round(payload.get("a2_ms") or 0.0),
        "source": payload.get("source"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18790)
    parser.add_argument("--image", type=Path, default=Path("runs/stage2_mesh_yolo/rgb.png"))
    parser.add_argument("--gaps", default="0,0,10,25,40,25")
    parser.add_argument("--log", type=Path, default=Path("runs/idle_probe/service.jsonl"))
    args = parser.parse_args()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    service = subprocess.Popen(
        [
            sys.executable, "-u", "cognitive_service.py", "--mode", "real",
            "--bind", "127.0.0.1", "--port", str(args.port), "--log", str(args.log),
            "--warmup-image", str(args.image),
        ],
        env=env,
    )
    try:
        deadline = time.time() + 420
        while time.time() < deadline:
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/health" % args.port, timeout=3) as r:
                    if json.loads(r.read().decode("utf-8")).get("status") == "ready":
                        break
            except Exception:
                pass
            time.sleep(1.0)
        raw = args.image.read_bytes()
        url = "http://127.0.0.1:%d/decide" % args.port
        for seq, gap in enumerate([float(g) for g in args.gaps.split(",")], start=1):
            time.sleep(gap)
            row = decide(url, raw, seq)
            row["idle_before_s"] = gap
            print(json.dumps(row), flush=True)
    finally:
        service.terminate()
        try:
            service.wait(timeout=20)
        except subprocess.TimeoutExpired:
            service.kill()


if __name__ == "__main__":
    main()
