#!/usr/bin/env python3
"""Host-side Stage3A loop: one writable cognition service + N serial Gazebo episodes."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path


def wait_health(url: str, timeout_s: float = 300.0) -> dict:
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                last = json.loads(response.read().decode("utf-8"))
                if last.get("status") == "ready":
                    return last
        except Exception as exc:
            last = {"error": str(exc)}
        time.sleep(1.0)
    raise TimeoutError("health not ready: %s" % last)


def wait_idle(url: str, timeout_s: float = 60.0) -> dict:
    """Block until the service has no in-flight decide, A4 backlog or pending persist."""
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                last = json.loads(response.read().decode("utf-8"))
            if not last.get("busy") and not last.get("a4_backlog") and not last.get("persist_inflight"):
                return last
        except Exception as exc:
            last = {"error": str(exc)}
        time.sleep(0.5)
    raise TimeoutError("service not idle: %s" % last)


def summarize_episode(run_dir: Path, service_rows: list) -> dict:
    result_path = run_dir / "stage2b_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    client_path = run_dir / "client.jsonl"
    adopted = []
    feedback_acks = []
    control_mono = []
    releases = []
    if client_path.is_file():
        for line in client_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("event") == "adopted":
                adopted.append(item.get("response") or {})
            if item.get("event") == "feedback_ack":
                feedback_acks.append(item)
            if item.get("event") == "control":
                control_mono.append(item["mono"])
            if item.get("event") == "stop_release":
                releases.append({k: item.get(k) for k in ("kind", "waited_s", "front_min_m", "clear_side")})
    periods = sorted(b - a for a, b in zip(control_mono, control_mono[1:]))

    def pct(q):
        return round(periods[min(len(periods) - 1, int(q * len(periods)))] * 1000, 1) if periods else None
    ep_decisions = [
        r for r in service_rows
        if r.get("event") == "decision" and str(r.get("episode_id", "")).startswith("stage2-")
    ]
    return {
        "dir": run_dir.name,
        "outcome": result.get("outcome"),
        "passed": result.get("passed"),
        "elapsed_s": result.get("elapsed_s"),
        "adopted_intents": result.get("adopted_intents"),
        "sources": dict(Counter(r.get("source") for r in adopted)),
        "a2_ms": [r.get("a2_ms") for r in adopted if r.get("a2_ms") is not None],
        "cache_hits_adopted": sum(1 for r in adopted if r.get("source") == "cache"),
        "vlm_adopted": sum(1 for r in adopted if r.get("source") == "qwen_vl"),
        "feedback_acks": len(feedback_acks),
        "a4_queued": sum(1 for r in feedback_acks if r.get("a4_queued")),
        "cacheable_acks": sum(1 for r in feedback_acks if r.get("cacheable")),
        "service_decisions": len(ep_decisions),
        "stop_releases": releases,
        "control_period_ms": {"p50": pct(0.50), "p95": pct(0.95), "max": pct(1.0), "n": len(periods)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/stage3a_exp01"))
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--port", type=int, default=18768)
    parser.add_argument("--warmup-image", type=Path, default=Path("runs/stage2_mesh_yolo/rgb.png"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--person-pose", choices=("arms_down", "hand_up"), default="arms_down")
    parser.add_argument("--inject-episode", type=int, default=0,
                        help="1-based episode from which runs use a widened proxemics red line (anomaly injection)")
    parser.add_argument("--inject-proxemics-m", type=float, default=1.5)
    parser.add_argument("--seed-memory", type=Path, help="Copy an earlier sandbox memory_store.json as the starting state")
    args = parser.parse_args()
    root: Path = args.root
    root.mkdir(parents=True, exist_ok=True)
    memory_out = root / "memory_store.json"
    service_log = root / "service.jsonl"
    if memory_out.exists() or service_log.exists():
        raise SystemExit("refusing to overwrite existing sandbox under %s" % root)

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [
        args.python,
        "-u",
        "cognitive_service.py",
        "--mode",
        "real",
        "--bind",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--log",
        str(service_log),
        "--writable",
        "--memory-out",
        str(memory_out),
        "--warmup-image",
        str(args.warmup_image),
        "--net-trace",
    ]
    if args.seed_memory:
        seed = root / "memory_seed.json"
        shutil.copyfile(args.seed_memory, seed)
        cmd += ["--memory", str(seed)]
    console = (root / "service_console.log").open("w", encoding="utf-8")
    service = subprocess.Popen(cmd, cwd=str(Path.cwd()), env=env, stdout=console, stderr=subprocess.STDOUT)
    decide_url = "http://127.0.0.1:%d/decide" % args.port
    health_url = "http://127.0.0.1:%d/health" % args.port
    try:
        health = wait_health(health_url, timeout_s=420)
        print(json.dumps({"health": health}, ensure_ascii=False), flush=True)
        episode_summaries = []
        for index in range(1, args.episodes + 1):
            run_dir = root / ("episode_%02d" % index)
            run_dir.mkdir(parents=True, exist_ok=False)
            docker = [
                "docker", "run", "--rm",
                "--name", "stage3a_ep%02d" % index,
                "--network", "bridge",
                "--add-host=host.docker.internal:host-gateway",
                "-e", "STAGE2_TEST_ENABLED=false",
                "-e", "STAGE2_ACCEPT=real",
                "-e", "STAGE2_VLM_POLICY=combo",
                "-e", "STAGE2_GATE_STATIC_MONO_AGE=7.0",
                "-e", "STAGE2_GATE_STATIC_SIM_AGE=7.0",
                "-e", "STAGE2_VLM_EMPTY_REPROBE_S=6.0",
                "-e", "STAGE2_FEEDBACK_ENABLED=true",
                "-e", "STAGE2_PERSON_POSE=%s" % args.person_pose,
                "-e", "STAGE2_ANOMALY_PROXEMICS_M=%s" % (
                    args.inject_proxemics_m if 0 < args.inject_episode <= index else 0.55),
                "-e", "STAGE2_URL=http://host.docker.internal:%d/decide" % args.port,
                "-e", "STAGE2_FRAME_DIR=/workspace/output/frames",
                "--mount", "type=bind,source=%s,target=/workspace/ros1_nav,readonly" % (Path.cwd() / "ros1_nav"),
                "--mount", "type=bind,source=%s,target=/workspace/output" % run_dir.resolve(),
                "social-nav-noetic:dev",
                "bash", "/workspace/ros1_nav/run_stage2.sh",
            ]
            idle_before = wait_idle(health_url)
            print("starting", run_dir.name, json.dumps(idle_before), flush=True)
            started_mono = time.monotonic()
            completed = subprocess.run(docker, cwd=str(Path.cwd()))
            ended_mono = time.monotonic()
            idle_after = wait_idle(health_url)
            rows = []
            if service_log.is_file():
                rows = [json.loads(line) for line in service_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            summary = summarize_episode(run_dir, rows)
            summary["docker_exit"] = completed.returncode
            summary["anomaly_injected"] = 0 < args.inject_episode <= index
            summary["cache_size_after"] = idle_after.get("cache_size")
            summary["host_mono_start"] = started_mono
            summary["host_mono_end"] = ended_mono
            summary["idle_before"] = idle_before
            summary["idle_after"] = idle_after
            episode_summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        report = {
            "root": str(root),
            "health": health,
            "memory_exists": memory_out.is_file(),
            "episodes": episode_summaries,
            "reach_rate": (
                sum(1 for e in episode_summaries if e.get("outcome") == "goal_reached")
                / max(1, len(episode_summaries))
            ),
        }
        if memory_out.is_file():
            mem = json.loads(memory_out.read_text(encoding="utf-8"))
            report["cache_entries"] = len((mem.get("cache") or {}).get("entries") or [])
            report["l2_lessons"] = len(mem.get("l2_lessons") or [])
        (root / "stage3a_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    finally:
        service.terminate()
        try:
            service.wait(timeout=20)
        except subprocess.TimeoutExpired:
            service.kill()
        console.close()


if __name__ == "__main__":
    main()
