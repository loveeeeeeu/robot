"""Stage2/3A cognition HTTP service: /decide + optional /feedback write path."""
import argparse
import base64
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


KEYS = ("episode_id", "epoch_id", "request_seq", "frame_sim_ts", "frame_id")
FEEDBACK_KEYS = ("episode_id", "epoch_id", "request_seq")


def decision_descriptor_for_vlm(descriptor, gate_reason):
    # A model-generated label is not ground truth even when the margin gate passes.
    warning = "注意:A1活动标签来自自动分类，并非已核实事实；请结合原图独立判断。"
    if gate_reason:
        warning += " 当前标签不确定或检测器冲突(%s)，勿把该标签当作事实。" % gate_reason
    return descriptor + " | " + warning


def _pending_key(identity):
    return (str(identity["episode_id"]), int(identity["epoch_id"]), int(identity["request_seq"]))


class ReadOnlyEngine:
    def __init__(self, memory_path=None, writable=False, memory_out=None, min_verified_to_hit=1):
        from adapters import (BgeFaissEmbedder, FaissDualLayerMemoryStore, FaissSemanticCacheStore,
                              MemoryPersistence, QwenVLClient, load_local_env)
        from perception_a1 import PerceptionA1
        from social_nav_mvp import AsyncReflectionAgent, PerceptionRouterAgent, SocialDecisionAgent
        load_local_env(override=True)
        embedder = BgeFaissEmbedder(device="cpu")
        self.cache = FaissSemanticCacheStore(
            embedder, hit_threshold=0.9731, dim=embedder.dim, require_same_activity=True
        )
        self.cache.min_verified_to_hit = int(min_verified_to_hit)
        self.memory = FaissDualLayerMemoryStore(embedder, dim=embedder.dim)
        if self.cache._index.backend != "faiss.IndexFlatIP":
            raise RuntimeError("FAISS is required")
        self.persistence = None
        self.writable = bool(writable)
        if memory_path:
            if not Path(memory_path).is_file():
                raise FileNotFoundError(memory_path)
            MemoryPersistence(memory_path).load(self.cache, self.memory)
        if self.writable:
            out = memory_out or memory_path
            if not out:
                raise ValueError("writable mode requires --memory-out or existing --memory")
            self.persistence = MemoryPersistence(out)
        self.router = PerceptionRouterAgent(embedder, self.cache, min_clip_margin=0.02)
        vlm = QwenVLClient(strict_vision=True, max_retries=0, timeout_sec=45)
        if vlm._client is None:
            raise RuntimeError("Strict visual Qwen client unavailable")
        self.a2 = SocialDecisionAgent(self.memory, vlm)
        self.a4 = AsyncReflectionAgent(self.cache, self.memory, vlm) if self.writable else None
        self.perception = PerceptionA1(device="cpu")
        self.model = vlm.vision_model
        self.pending = {}
        self.pending_lock = threading.Lock()
        self.persist_inflight = 0

    def decide(self, payload):
        from dataclasses import replace
        from social_nav_mvp import SocialAction
        from ros1_nav.stop_evidence import demote_stop_if_unproven, refine_clip_stop_label

        raw = base64.b64decode(payload["image_b64"], validate=True)
        if not raw or len(raw) > 4_000_000:
            raise ValueError("invalid image size")
        with tempfile.TemporaryDirectory(prefix="social_nav_frame_") as temp:
            path = Path(temp) / "frame.png"
            path.write_bytes(raw)
            p = self.perception.process(path, {"source": "Gazebo", "topology_desc": "未知（未推断拓扑）"})
            raw_clip_top1 = p.clip_top1_label
            effective_clip, clip_refine_reason = refine_clip_stop_label(
                p.clip_top1_label,
                p.clip_top2_label,
                person_count=len(p.persons),
                persons=p.persons,
                clip_margin=p.clip_margin,
            )
            if clip_refine_reason:
                p.clip_top1_label = effective_clip
                p.snapshot = replace(p.snapshot, activity_tag=effective_clip)
            descriptor, vec, hit, similarity, route_ms = self.router.perceive_and_route(p.snapshot)
            gate = self.router.cache_gate_reason(p.snapshot)
            # 3A 红线：语义缓存不得直接落地 STOP（易在近人激光下把停车意图放大成死锁）。
            if hit is not None and getattr(hit.action, "speed", None) == "STOP":
                hit = None
            l2_rule_id = l2_status = None
            if hit is None:
                action, _, l2_lesson, a2_ms = self.a2.decide(
                    decision_descriptor_for_vlm(descriptor, gate), vec, image_path=str(path)
                )
                source = "qwen_vl"
                cache_entry_id = None
                if l2_lesson is not None:
                    l2_rule_id, l2_status = l2_lesson.rule_id, getattr(l2_lesson, "status", "VERIFIED")
            else:
                action, a2_ms = hit.action, 0.0
                source = "cache"
                cache_entry_id = hit.entry_id
        if action.speed == "CONSTANT":
            intent = (
                "CLEAR"
                if p.snapshot.person_count == 0 and p.clip_top1_label == "空走廊" and gate is None
                else "SLOW_DOWN"
            )
        else:
            intent = action.speed
        final_intent, demote_reason, evidence = demote_stop_if_unproven(
            intent,
            person_count=len(p.persons),
            persons=p.persons,
            clip_top1=p.clip_top1_label,
            clip_margin=p.clip_margin,
            cache_gate=gate,
        )
        # Keep a SocialAction aligned with the intent actually returned to the client.
        stored_action = SocialAction(
            direction=getattr(action, "direction", "STRAIGHT"),
            speed=final_intent if final_intent in {"STOP", "SLOW_DOWN", "CONSTANT"} else getattr(action, "speed", "SLOW_DOWN"),
            target_v=float(getattr(action, "target_v", 0.0) or 0.0),
            target_w=float(getattr(action, "target_w", 0.0) or 0.0),
            source=getattr(action, "source", "SLOW_VLM_RAG"),
            reason=getattr(action, "reason", ""),
        )
        result = {
            "intent": final_intent,
            "action_speed": action.speed,
            "direction": action.direction,
            "reason": action.reason,
            "source": source,
            "model": self.model if source != "cache" else None,
            "person_count": len(p.persons),
            "persons": p.persons,
            "clip_top1": p.clip_top1_label,
            "clip_top1_raw": raw_clip_top1,
            "clip_refine_reason": clip_refine_reason,
            "clip_top2": p.clip_top2_label,
            "clip_margin": p.clip_margin,
            "cache_gate": gate,
            "cache_similarity": similarity,
            "cache_entry_id": cache_entry_id,
            "descriptor": descriptor,
            "perception_ms": p.elapsed_ms,
            "routing_ms": route_ms,
            "a2_ms": a2_ms,
            "raw_intent": intent,
            "l2_rule_id": l2_rule_id,
            "l2_status": l2_status,
            "stop_demote_reason": demote_reason,
            "stop_evidence": evidence,
        }
        identity = {key: payload[key] for key in KEYS if key in payload}
        if all(k in identity for k in FEEDBACK_KEYS):
            with self.pending_lock:
                self.pending[_pending_key(identity)] = {
                    "descriptor": descriptor,
                    "vector": vec,
                    "action": stored_action,
                    "cache_entry_id": cache_entry_id,
                    "cache_gate": gate,
                    "source": source,
                    "raw_source": action.source,
                    "l2_rule_id": l2_rule_id,
                    "l2_status": l2_status,
                }
        return result

    def ingest_feedback(self, payload):
        """Non-blocking attribution intake. Never waits on A4 VLM reflection."""
        from social_nav_mvp import ExecutionFeedback

        identity = {key: payload[key] for key in FEEDBACK_KEYS}
        key = _pending_key(identity)
        with self.pending_lock:
            pending = self.pending.pop(key, None)
        attributable = bool(payload.get("attributable"))
        record = {
            "event": "feedback",
            **identity,
            "attributable": attributable,
            "close_reason": payload.get("close_reason"),
            "physical_ok": payload.get("physical_ok"),
            "social_compliance": payload.get("social_compliance"),
            "anomaly_type": payload.get("anomaly_type"),
            "safety_override": payload.get("safety_override"),
            "min_front_laser_m": payload.get("min_front_laser_m"),
            "stop_release": bool(payload.get("stop_release")),
            "completed": payload.get("completed"),
            "intent_share": payload.get("intent_share"),
            "pending_found": pending is not None,
            "a4_queued": False,
            "write_skipped_reason": None,
        }
        if not self.writable or self.a4 is None:
            record["write_skipped_reason"] = "read_only_engine"
            return record
        if not attributable:
            record["write_skipped_reason"] = "not_attributable"
            return record
        if pending is None:
            record["write_skipped_reason"] = "pending_missing"
            return record
        physical_ok = bool(payload.get("physical_ok"))
        compliance = payload.get("social_compliance")
        anomaly = payload.get("anomaly_type")
        is_anomaly = bool(anomaly) or not physical_ok
        stop_release = bool(payload.get("stop_release"))
        if stop_release and not is_anomaly:
            # 停等脱困是兜底动作而非 VLM 一次做对：不回填，也无需 A4 复盘。
            record["write_skipped_reason"] = "stop_release_window"
            return record
        l2_rule_id = pending.get("l2_rule_id")
        if l2_rule_id and pending.get("l2_status") == "CANDIDATE":
            if is_anomaly:
                self.memory.set_l2_status(l2_rule_id, "REJECTED")
                record["l2_trial"] = "rejected"
            elif bool(payload.get("completed")) and compliance == "compliant" and physical_ok:
                self.memory.set_l2_status(l2_rule_id, "VERIFIED")
                record["l2_trial"] = "promoted"
            record["l2_rule_id"] = l2_rule_id
        intent_speed = getattr(pending["action"], "speed", None)
        label_certain = pending.get("cache_gate") is None
        if is_anomaly:
            # A4 异常路径中 cacheable 表示「标签可信、反思可写入 L2」；淘汰不受此限。
            cacheable = label_certain and not stop_release
        else:
            cacheable = (
                not stop_release
                and label_certain
                and bool(payload.get("completed"))
                and compliance == "compliant"
                and physical_ok
                and intent_speed == "SLOW_DOWN"
            )
        feedback = ExecutionFeedback(
            descriptor=pending["descriptor"],
            vector=pending["vector"],
            action=pending["action"],
            is_anomaly=is_anomaly,
            anomaly_type=anomaly,
            cache_entry_id=pending.get("cache_entry_id"),
            image_ref=None,
            cacheable=cacheable,
        )
        # Force slow-path provenance so A4 can upsert on clean verify.
        if pending.get("raw_source") == "SLOW_VLM_RAG" or pending.get("source") == "qwen_vl":
            feedback.action.source = "SLOW_VLM_RAG"
        self.a4.submit_feedback(feedback)
        record["a4_queued"] = True
        record["cacheable"] = cacheable
        record["cache_entry_id"] = pending.get("cache_entry_id")
        if self.persistence is not None:
            record["memory_out"] = str(self.persistence.path)
            threading.Thread(target=self._persist_after_a4, daemon=True).start()
        return record

    def _persist_after_a4(self):
        with self.pending_lock:
            self.persist_inflight += 1
        try:
            if self.a4 is not None:
                self.a4.wait_until_idle()
            if self.persistence is not None:
                self.persistence.save(
                    self.cache,
                    self.memory,
                    metadata={"stage": "3a", "writable": True, "simulated_execution": False},
                )
        except Exception as exc:
            print("[cognition] memory persist failed: %s" % exc, flush=True)
        finally:
            with self.pending_lock:
                self.persist_inflight -= 1


class Service(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, mode, log_path, engine=None, warm=True):
        super().__init__(address, Handler)
        self.mode, self.engine, self.log_path = mode, engine, Path(log_path)
        self.busy = threading.Lock()
        self.log_lock = threading.Lock()
        self.warm = bool(warm)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, item):
        with self.log_lock, self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps({"host_mono": time.monotonic(), **item}, ensure_ascii=False, allow_nan=False)
                + "\n"
            )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, value):
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.path != "/health":
            return self.reply(404, {})
        status = "ready" if self.server.warm else "warming"
        code = 200 if self.server.warm else 503
        body = {"status": status, "mode": self.server.mode}
        body["busy"] = self.server.busy.locked()
        if self.server.engine is not None:
            body["writable"] = bool(getattr(self.server.engine, "writable", False))
            body["cache_size"] = len(getattr(self.server.engine.cache, "_entries", {}))
            a4 = getattr(self.server.engine, "a4", None)
            body["a4_backlog"] = a4._queue.unfinished_tasks if a4 is not None else 0
            body["persist_inflight"] = getattr(self.server.engine, "persist_inflight", 0)
        self.reply(code, body)

    def do_POST(self):
        if self.path == "/feedback":
            return self.handle_feedback()
        if self.path != "/decide":
            return self.reply(404, {})
        if not self.server.warm:
            return self.reply(503, {"error": "warming"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 6_000_000:
                return self.reply(413, {"error": "invalid_size"})
            payload = json.loads(self.rfile.read(size))
            identity = {key: payload[key] for key in KEYS}
        except (KeyError, ValueError, TypeError):
            return self.reply(400, {"error": "invalid_request"})
        if not self.server.busy.acquire(blocking=False):
            self.server.record({**identity, "event": "server_busy"})
            return self.reply(429, {**identity, "error": "server_busy"})
        started = time.monotonic()
        try:
            if self.server.mode == "mock":
                fault = payload.get("test_fault", {})
                time.sleep(min(30.0, max(0.0, float(fault.get("delay_s", 0)))))
                result = {"intent": fault.get("intent", "CLEAR"), "source": "mock"}
                identity.update(fault.get("response_override", {}))
            else:
                result = self.server.engine.decide(payload)
            response = {**identity, **result, "server_elapsed_s": time.monotonic() - started}
            # Do not log giant vectors.
            log_item = {k: v for k, v in response.items() if k != "vector"}
            self.server.record({"event": "decision", **log_item})
            self.reply(200, response)
        except Exception:
            self.server.record({**identity, "event": "error", "error_type": "decision_failed"})
            self.reply(500, {**identity, "error": "decision_failed"})
        finally:
            self.server.busy.release()

    def handle_feedback(self):
        if not self.server.warm:
            return self.reply(503, {"error": "warming"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 200_000:
                return self.reply(413, {"error": "invalid_size"})
            payload = json.loads(self.rfile.read(size))
            identity = {key: payload[key] for key in FEEDBACK_KEYS}
        except (KeyError, ValueError, TypeError):
            return self.reply(400, {"error": "invalid_feedback"})
        if self.server.mode == "mock" or self.server.engine is None:
            record = {"event": "feedback", **identity, "a4_queued": False, "write_skipped_reason": "mock"}
            self.server.record(record)
            return self.reply(200, record)
        # Feedback must not contend with decide lock for long; accept immediately then process.
        try:
            record = self.server.engine.ingest_feedback(payload)
        except Exception as exc:
            record = {**identity, "event": "feedback_error", "error_type": type(exc).__name__}
            self.server.record(record)
            return self.reply(500, record)
        self.server.record(record)
        return self.reply(200, record)


def _warmup_engine(engine, image_path):
    raw = Path(image_path).read_bytes()
    payload = {
        "episode_id": "warmup",
        "epoch_id": 0,
        "request_seq": 0,
        "frame_sim_ts": 0.0,
        "frame_id": "warmup",
        "image_b64": base64.b64encode(raw).decode("ascii"),
    }
    started = time.monotonic()
    result = engine.decide(payload)
    return {
        "ok": True,
        "elapsed_s": round(time.monotonic() - started, 3),
        "intent": result.get("intent"),
        "a2_ms": result.get("a2_ms"),
        "source": result.get("source"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("mock", "real"), required=True)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log", required=True)
    parser.add_argument("--memory", help="Optional existing memory file")
    parser.add_argument("--memory-out", help="Writable sandbox path for cache/L2 persistence")
    parser.add_argument("--writable", action="store_true", help="Enable /feedback A4 writes")
    parser.add_argument("--min-verified-to-hit", type=int, default=1)
    parser.add_argument("--warmup-image", help="Real-mode warmup frame")
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--net-trace", action="store_true", help="Log httpcore connect/TLS/response timings to stderr")
    args = parser.parse_args()
    if args.net_trace:
        import logging

        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(name)s %(message)s", "%H:%M:%S"))
        for name in ("httpcore.connection", "httpcore.http11", "openai._base_client"):
            logger = logging.getLogger(name)
            logger.setLevel(logging.DEBUG)
            logger.addHandler(handler)
    engine = None
    if args.mode == "real":
        engine = ReadOnlyEngine(
            memory_path=args.memory,
            writable=args.writable,
            memory_out=args.memory_out or args.memory,
            min_verified_to_hit=args.min_verified_to_hit,
        )
    need_warmup = args.mode == "real" and not args.skip_warmup
    if need_warmup and not args.warmup_image:
        raise SystemExit("real mode requires --warmup-image (or pass --skip-warmup)")
    server = Service((args.bind, args.port), args.mode, args.log, engine, warm=not need_warmup)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(
        "cognition service listening at %s:%d (%s, warm=%s, writable=%s)"
        % (args.bind, args.port, args.mode, server.warm, bool(args.writable)),
        flush=True,
    )
    if need_warmup:
        print("cognition warmup starting: %s" % args.warmup_image, flush=True)
        info = _warmup_engine(engine, args.warmup_image)
        server.record({"event": "warmup", **info})
        server.warm = True
        print("cognition warmup done: %s" % json.dumps(info, ensure_ascii=False), flush=True)
    print("cognition service ready at %s:%d (%s)" % (args.bind, args.port, args.mode), flush=True)
    thread.join()


if __name__ == "__main__":
    main()
