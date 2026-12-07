"""Split host records by episode and summarize real-model smoke without relabeling outcomes."""
import argparse
import collections
import json
import statistics
from pathlib import Path


def load(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


parser = argparse.ArgumentParser()
parser.add_argument("--service", required=True)
parser.add_argument("--client", required=True)
parser.add_argument("--episode", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
host = [x for x in load(args.service) if x.get("episode_id") == args.episode]
client = [x for x in load(args.client) if x.get("episode_id") == args.episode]
decisions = [x for x in host if x.get("event") == "decision"]
responses = [x for x in client if x.get("event") in ("adopted", "drop") and "response" in x]
timed_out = [x for x in client if x.get("event") == "drop" and x.get("drop_reason") == "request_timeout"]
ages = [x for x in responses if x.get("drop_reason") == "mono_age"]
summary = {
    "episode_id": args.episode,
    "host_decisions": len(decisions),
    "host_server_busy": sum(x.get("event") == "server_busy" for x in host),
    "yolo_person_count_distribution": dict(collections.Counter(str(x.get("person_count")) for x in decisions)),
    "clip_top1_distribution": dict(collections.Counter(x.get("clip_top1") for x in decisions)),
    "gate_reasons": dict(collections.Counter(str(x.get("cache_gate")) for x in decisions)),
    "a2_ms": {"median": statistics.median(x["a2_ms"] for x in decisions),
              "max": max(x["a2_ms"] for x in decisions)} if decisions else None,
    "received_decision_responses": len(responses),
    "client_adopted": sum(x.get("event") == "adopted" for x in responses),
    "client_mono_age_drops": len(ages),
    "mono_age_drop_fraction_of_received_responses": len(ages) / len(responses) if responses else None,
    "client_http_timeouts": len(timed_out),
    "note": "Client log may include shutdown-tail events after the episode result snapshot; timed-out requests and host replies after shutdown are separate from received-response drop fraction."
}
(output / "service_episode.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in host), encoding="utf-8")
(output / "perception_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
