#!/usr/bin/env python3
"""汇总 Stage2「站得住」包：制动诊断 + 多局 Stage2B + STOP 证据拆分。"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional


def _group(name: str) -> str:
    if name.startswith("straight"):
        return "straight"
    if name.startswith("curve_right"):
        return "curve_right"
    if name.startswith("curve_left"):
        return "curve_left"
    return "other"


def summarize_braking(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases") or []
    by: Dict[str, List[Optional[float]]] = {}
    for case in cases:
        by.setdefault(_group(case["case"]), []).append(case.get("stable_odom_start_s"))
    groups = {}
    over_total = 0
    missing_total = 0
    for key, values in by.items():
        times = [v for v in values if v is not None]
        over = sum(1 for v in times if v > 0.5)
        missing = sum(1 for v in values if v is None)
        over_total += over
        missing_total += missing
        groups[key] = {
            "n": len(values),
            "not_stopped": missing,
            "over_0_5s": over,
            "median_s": sorted(times)[len(times) // 2] if times else None,
            "max_s": max(times) if times else None,
            "pass_0_5s": missing == 0 and over == 0,
        }
    return {
        "profile": data.get("profile"),
        "target_v": data.get("target_v"),
        "target_turn_w": data.get("target_turn_w"),
        "groups": groups,
        "all_pass_0_5s": missing_total == 0 and over_total == 0,
        "over_0_5s_total": over_total,
        "not_stopped_total": missing_total,
        "n_cases": len(cases),
    }


def _evidence_bucket(response: Dict[str, Any]) -> str:
    evidence = list(response.get("stop_evidence") or [])
    has_laser = "laser_near" in evidence
    has_gesture = "stop_gesture_with_person" in evidence
    if has_laser and has_gesture:
        return "laser_and_gesture"
    if has_laser:
        return "laser_only"
    if has_gesture:
        return "gesture_only"
    demote = response.get("stop_demote_reason")
    if demote:
        return "demoted:" + str(demote)
    if response.get("intent") == "STOP":
        return "stop_without_listed_evidence"
    return "non_stop"


def summarize_episode(run_dir: Path) -> Dict[str, Any]:
    result_path = run_dir / "stage2b_result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    service_path = run_dir / "service.jsonl"
    client_path = run_dir / "client.jsonl"
    decisions = []
    if service_path.is_file():
        for line in service_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                decisions.append(json.loads(line))
    adopted = []
    if client_path.is_file():
        for line in client_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") == "adopted":
                adopted.append(event.get("response") or {})
    raise_raw = sum(1 for d in decisions if d.get("clip_top1_raw") == "行人举手停止")
    raise_refined = sum(1 for d in decisions if d.get("clip_refine_reason"))
    raise_kept = sum(
        1
        for d in decisions
        if d.get("clip_top1_raw") == "行人举手停止" and d.get("clip_top1") == "行人举手停止"
    )
    return {
        "dir": run_dir.name,
        "outcome": result.get("outcome"),
        "passed": result.get("passed"),
        "elapsed_s": result.get("elapsed_s"),
        "end_xy": result.get("end_xy"),
        "adopted_intents": result.get("adopted_intents"),
        "drop_reasons": result.get("drop_reasons"),
        "skip_reasons": result.get("skip_reasons"),
        "service_decisions": len(decisions),
        "raise_raw": raise_raw,
        "raise_refined": raise_refined,
        "raise_kept": raise_kept,
        "final_intents": dict(Counter(d.get("intent") for d in decisions if d.get("intent") is not None)),
        "adopted_stop_evidence": dict(Counter(_evidence_bucket(r) for r in adopted if r.get("intent") == "STOP")),
        "adopted_all_evidence": dict(Counter(_evidence_bucket(r) for r in adopted)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    root: Path = args.root
    report: Dict[str, Any] = {"root": str(root)}
    braking = root / "braking_low_default" / "braking_cases.json"
    if braking.is_file():
        report["braking_low_default"] = summarize_braking(braking)
    high = root / "braking_high_default" / "braking_cases.json"
    if high.is_file():
        report["braking_high_default"] = summarize_braking(high)
    episodes = []
    for child in sorted(root.glob("episode_*")):
        if (child / "stage2b_result.json").is_file():
            episodes.append(summarize_episode(child))
    report["episodes"] = episodes
    warmed = [e for e in episodes if e["dir"] in {"episode_02", "episode_03b", "episode_04"}]
    report["episode_reach_rate"] = (
        None
        if not episodes
        else sum(1 for e in episodes if e.get("outcome") == "goal_reached") / len(episodes)
    )
    report["warmed_episode_reach_rate"] = (
        None
        if not warmed
        else sum(1 for e in warmed if e.get("outcome") == "goal_reached") / len(warmed)
    )
    sigkill_path = root / "stage1_sigkill" / "acceptance.json"
    if sigkill_path.is_file():
        sig = json.loads(sigkill_path.read_text(encoding="utf-8"))
        trials = sig.get("sigkill_trials") or []
        parsed = []
        for trial in trials:
            stopped = trial.get("odom_stopped_after_s")
            if stopped is None:
                stopped = trial.get("stable_odom_start_s")
            zero = trial.get("zero_command_after_s")
            if zero is None:
                zero = trial.get("zero_cmd_after_s")
            explicit = trial.get("physical_stop_within_0_5s")
            passed = bool(explicit) if explicit is not None else (
                stopped is not None and stopped <= 0.5
            )
            parsed.append(
                {
                    "odom_stopped_after_s": stopped,
                    "zero_command_after_s": zero,
                    "pass_0_5s": passed,
                }
            )
        report["stage1_sigkill"] = {
            "n": len(parsed),
            "failures": sig.get("failures") or [],
            "trials": parsed,
            "all_pass_0_5s": bool(parsed) and all(t["pass_0_5s"] for t in parsed),
        }
    report["stand_firm"] = {
        "braking_low_pass": bool((report.get("braking_low_default") or {}).get("all_pass_0_5s")),
        "braking_high_pass": (
            None
            if "braking_high_default" not in report
            else bool(report["braking_high_default"].get("all_pass_0_5s"))
        ),
        "sigkill_pass": (
            None if "stage1_sigkill" not in report else bool(report["stage1_sigkill"].get("all_pass_0_5s"))
        ),
        "warmed_episodes_all_reached": bool(warmed)
        and all(e.get("outcome") == "goal_reached" for e in warmed),
        "n_episodes": len(episodes),
        "n_warmed_episodes": len(warmed),
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    out = args.output or (root / "stand_firm_report.json")
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
