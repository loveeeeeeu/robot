"""Stage2/3A cognition HTTP service: /decide + optional /feedback write path."""
import argparse
import base64
import json
import math
import re
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


KEYS = ("episode_id", "epoch_id", "request_seq", "frame_sim_ts", "frame_id")
FEEDBACK_KEYS = ("episode_id", "epoch_id", "request_seq")


def error_metadata(exc):
    """Allowlist exception classes and integer status, never log provider text."""
    cause = exc.__cause__
    status = getattr(cause, "status_code", None)
    return dict(exception_class=type(exc).__name__,
                cause_class=type(cause).__name__ if cause is not None else None,
                upstream_status=status if type(status) is int and 100<=status<=599 else None)


def decision_descriptor_for_vlm(descriptor, gate_reason):
    # A model-generated label is not ground truth even when the margin gate passes.
    warning = "注意:A1活动标签来自自动分类，并非已核实事实；请结合原图独立判断。"
    if gate_reason:
        warning += " 当前标签不确定或检测器冲突(%s)，勿把该标签当作事实。" % gate_reason
    return descriptor + " | " + warning


def _pending_key(identity):
    return (str(identity["episode_id"]), int(identity["epoch_id"]), int(identity["request_seq"]))


def candidate_recommendation(content):
    """Only explicit structured A4 output can establish an action match; never infer from free text."""
    matches = re.findall(r"\[推荐动作:(LEFT|RIGHT|STRAIGHT)/(STOP|SLOW_DOWN|CONSTANT)\]", str(content))
    return matches[0] if len(matches) == 1 else None


def verified_social_evidence(payload, action):
    """Recompute a simulation-only geometry verdict; a claimed string alone is insufficient."""
    from ros1_nav.social_judge import judge_corridor_path, judge_photo_path
    evidence = payload.get("social_evidence")
    if not isinstance(evidence, dict) or evidence.get("source") != "simulation_ground_truth":
        return False
    path = evidence.get("path")
    if not isinstance(path, list) or len(path) < 2 or len(path) > 5000:
        return False
    if payload.get("social_judge") == "sim_photo_geometry_v1":
        result = judge_photo_path(path, evidence.get("photographer"), evidence.get("subject"))
    elif payload.get("social_judge") == "sim_corridor_geometry_v1":
        result = judge_corridor_path(path, evidence.get("person"), getattr(action, "direction", None),
                                     heading_yaw=evidence.get("heading_yaw", 0.0))
    else:
        return False
    return result.get("social_compliance") == "compliant"


class ReadOnlyEngine:
    def __init__(self, memory_path=None, writable=False, memory_out=None, min_verified_to_hit=1,
                 allow_simulated=False, vlm_timeout_s=45.0):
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
            MemoryPersistence(memory_path).load(self.cache, self.memory, allow_simulated=allow_simulated)
        if self.writable:
            out = memory_out or memory_path
            if not out:
                raise ValueError("writable mode requires --memory-out or existing --memory")
            self.persistence = MemoryPersistence(out)
        self.router = PerceptionRouterAgent(embedder, self.cache, min_clip_margin=0.02)
        vlm = QwenVLClient(strict_vision=True, max_retries=0, timeout_sec=vlm_timeout_s)
        if vlm._client is None:
            raise RuntimeError("Strict visual Qwen client unavailable")
        self.a2 = SocialDecisionAgent(self.memory, vlm)
        self.a4 = AsyncReflectionAgent(self.cache, self.memory, vlm) if self.writable else None
        self.perception = PerceptionA1(device="cpu")
        self.perception_lock = threading.Lock()
        self.model = vlm.vision_model
        self.cache_enabled = self.lessons_enabled = True
        self.pending = {}
        self.pending_lock = threading.Lock()
        self.persist_inflight = 0

    def decide(self, payload):
        if not hasattr(self,"cache_enabled"):
            return self._decide(payload)
        # Client budget covers A1/A2/backoff/transport. Door pilots keep ~5.5 s;
        # photo/static ablation may raise it so cold VL calls are not cut off.
        requested=float(payload.get("decision_budget_s",5.6))
        deadline=time.monotonic()+min(45.0,max(.25,requested))
        with self.a2.vlm_client.decision_budget(deadline) as budget:
            try:
                result=self._decide(payload)
            except Exception as exc:
                exc.vlm_attempts=budget["attempts"]
                exc.vlm_retry=budget["retry"]
                raise
            return dict(result,vlm_attempts=budget["attempts"],vlm_retry=budget["retry"])

    def _decide(self, payload):
        from dataclasses import replace
        from ros1_nav.agent_contract import compatible, descriptor_topology, CONDITIONAL
        from ros1_nav.door_policy import DOOR_KEY, trusted, WAIT
        from social_nav_mvp import SocialAction
        from ros1_nav.stop_evidence import demote_stop_if_unproven, refine_clip_stop_label

        raw = base64.b64decode(payload["image_b64"], validate=True)
        if not raw or len(raw) > 4_000_000:
            raise ValueError("invalid image size")
        with tempfile.TemporaryDirectory(prefix="social_nav_frame_") as temp:
            path = Path(temp) / "frame.png"
            path.write_bytes(raw)
            with self.perception_lock:
                p = self.perception.process(path, {"source": "Gazebo", "topology_desc": "未知（未推断拓扑）"})
            if len(p.persons) == 2:
                # Match the usual reading order, independently of YOLO confidence rank.
                p.persons.sort(key=lambda box: box["xyxy"][0] + box["xyxy"][2])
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
            track=payload.get("track")
            if track is not None:
                if len(p.persons)!=1 or p.persons[0]["confidence"]<.5:
                    raise ValueError("single person not confirmed")
                p.snapshot=replace(p.snapshot,topology_desc=descriptor_topology(track))
            raw_gate=self.router.cache_gate_reason(p.snapshot)
            geometry=bool(getattr(self,"door_study",False) and trusted(track)
                          and raw_gate in (None,"clip_margin_below_threshold")
                          and raw_clip_top1 not in ("空走廊","行人举手停止"))
            if geometry:
                p.snapshot=replace(p.snapshot,activity_tag="狭窄门洞迎面",layout_desc="检测人数1",
                                   topology_desc=DOOR_KEY)
                descriptor,vec,hit,similarity,route_ms=self.router.perceive_and_route(
                    p.snapshot,geometry_verified=True)
                gate=None
                if hit and hit.action.maneuver!=WAIT:
                    hit=None
            else:
                descriptor,vec,hit,similarity,route_ms=self.router.perceive_and_route(p.snapshot)
                gate=raw_gate
                if track and "doorway_conflict" in track:
                    gate=gate or "unverified_door_geometry"
                    hit=None
            if not getattr(self,"cache_enabled",True):
                hit=None
            if hit is not None and track is not None and not compatible(hit.action.maneuver,track):
                hit=None
            # 3A 红线：语义缓存不得直接落地 STOP（易在近人激光下把停车意图放大成死锁）。
            if hit is not None and getattr(hit.action, "speed", None) == "STOP" and not (
                    track is not None and hit.action.maneuver in CONDITIONAL):
                hit = None
            l2_rule_id = l2_status = None
            l2_trial_applied = False
            unmasked=bool(getattr(self,"door_study",False) and not getattr(self,"pre_mask",True)
                          and trusted(track))
            prompt_actions=None
            if hit is None:
                vlm_descriptor = decision_descriptor_for_vlm(descriptor, gate)
                if track is not None:
                    from ros1_nav.agent_contract import MANEUVERS
                    prompt_track=dict(track)
                    if unmasked:
                        prompt_track.pop("allowed_actions",None)
                        prompt_track.pop("insufficient_space",None)
                    prompt_actions=prompt_track.get("allowed_actions",list(MANEUVERS))
                    vlm_descriptor+=" | TRACK_STATE="+json.dumps(prompt_track,allow_nan=False,ensure_ascii=False)
                if len(p.persons) == 2:
                    vlm_descriptor += " | PERSON_1 是画面较左的人，PERSON_2 是较右的人。检测框（左上x,y,右下x,y，像素）: " + json.dumps(
                        [{"id": "PERSON_%d" % (i + 1), "xyxy": person["xyxy"]}
                         for i, person in enumerate(p.persons)], ensure_ascii=False)
                action, _, l2_lesson, a2_ms = self.a2.decide(
                    vlm_descriptor, vec, image_path=str(path),
                    lesson_scene=descriptor if gate is None and getattr(self,"lessons_enabled",True) else ""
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
        if track is not None and action.maneuver in CONDITIONAL and compatible(action.maneuver,track):
            final_intent,demote_reason,evidence="STOP",None,["conditional_tracked_wait"]
        if l2_status == "CANDIDATE" and getattr(action, "used_l2", None) is True:
            recommendation = candidate_recommendation(l2_lesson.content)
            l2_trial_applied = bool(recommendation and recommendation == (action.direction, action.speed)
                                    and final_intent == action.speed)
        # Keep a SocialAction aligned with the intent actually returned to the client.
        stored_action = SocialAction(
            direction=getattr(action, "direction", "STRAIGHT"),
            speed=final_intent if final_intent in {"STOP", "SLOW_DOWN", "CONSTANT"} else getattr(action, "speed", "SLOW_DOWN"),
            target_v=float(getattr(action, "target_v", 0.0) or 0.0),
            target_w=float(getattr(action, "target_w", 0.0) or 0.0),
            source=getattr(action, "source", "SLOW_VLM_RAG"),
            reason=getattr(action, "reason", ""),
            maneuver=getattr(action,"maneuver",None),
        )
        result = {
            "intent": final_intent,
            "maneuver": stored_action.maneuver or ("PHOTO_BYPASS" if getattr(action,"photo_scene",None)=="PHOTO" else
                "STOP_GESTURE" if final_intent=="STOP" and "stop_gesture_with_person" in (evidence or []) else None),
            "track": track,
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
            "raw_clip_gate": raw_gate,
            "geometry_verified": geometry,
            "prompt_actions":prompt_actions,
            "door_pre_mask":not unmasked if track and "doorway_conflict" in track else None,
            "cache_similarity": similarity,
            "cache_entry_id": cache_entry_id,
            "descriptor": descriptor,
            "perception_ms": p.elapsed_ms,
            "routing_ms": route_ms,
            "a2_ms": a2_ms,
            "raw_intent": intent,
            "l2_rule_id": l2_rule_id,
            "l2_status": l2_status,
            "l2_trial_applied": l2_trial_applied,
            "photo_scene": getattr(action, "photo_scene", None) if len(p.persons) == 2 and source == "qwen_vl" else None,
            "photographer_index": getattr(action, "photographer_index", None) if len(p.persons) == 2 and source == "qwen_vl" else None,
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
                    "l2_trial_applied": l2_trial_applied,
                    "track": track,
                }
        return result

    def observe(self, payload):
        """Fresh A1 observation; independent of slow VLM lock and never writes memory."""
        from dataclasses import replace
        from ros1_nav.stop_evidence import refine_clip_stop_label

        raw = base64.b64decode(payload["image_b64"], validate=True)
        if not raw or len(raw) > 4_000_000:
            raise ValueError("invalid image size")
        if not self.perception_lock.acquire(blocking=False):
            raise BlockingIOError("perception_busy")
        try:
            with tempfile.TemporaryDirectory(prefix="social_nav_observe_") as temp:
                path = Path(temp) / "frame.png"
                path.write_bytes(raw)
                p = self.perception.process(path, {"source": "Gazebo", "topology_desc": "未知（未推断拓扑）"})
            label, reason = refine_clip_stop_label(
                p.clip_top1_label, p.clip_top2_label, person_count=len(p.persons),
                persons=p.persons, clip_margin=p.clip_margin)
            snapshot = replace(p.snapshot, activity_tag=label)
            return {"person_count": len(p.persons), "persons": p.persons, "clip_top1": label,
                    "clip_margin": p.clip_margin, "cache_gate": self.router.cache_gate_reason(snapshot),
                    "clip_refine_reason": reason, "perception_ms": p.elapsed_ms}
        finally:
            self.perception_lock.release()

    def ingest_episode(self, folder, scene, assessment):
        """In-process Gazebo runner only. Re-score the files without trusting the HTTP client."""
        from ros1_nav.agent_evaluation import evaluate
        checked=evaluate(folder,scene)
        if checked!=assessment or "request_seq" not in checked:
            raise ValueError("mismatched local assessment")
        payload={k:checked[k] for k in FEEDBACK_KEYS}
        key=_pending_key(payload)
        with self.pending_lock:
            pending=self.pending.get(key)
            if (pending is None or not pending.get("track") or
                    pending["action"].maneuver!=checked.get("proposed_action",checked["maneuver"])):
                raise ValueError("tracked decision not found")
        if checked.get("override_reason"):
            from ros1_nav.door_policy import resolve, trusted
            from social_nav_mvp import ExecutionFeedback
            track=pending["track"]
            proposed=checked["proposed_action"]
            if not trusted(track) or resolve(proposed,track["allowed_actions"])!=(
                    checked["executed_action"],checked["override_reason"]):
                raise ValueError("unsupported intervention")
            with self.pending_lock:
                self.pending.pop(key,None)
            record=dict(payload,event="proposal_review",attributable=False,physical_ok=None,
                        proposed_action=proposed,executed_action=checked["executed_action"],
                        override_reason=checked["override_reason"],a4_queued=False,cacheable=False)
            if (checked["override_reason"]!="infeasible_proposal" or pending["cache_gate"]
                    or not self.writable or not self.a4):
                return dict(record,write_skipped_reason="abstention_or_unverified")
            executed=checked["executed_action"]
            self.a4.submit_feedback(ExecutionFeedback(
                descriptor=pending["descriptor"],vector=pending["vector"],action=pending["action"],
                is_anomaly=True,anomaly_type=(
                    "Infeasible_Proposal 模型建议"+proposed+"不可行，已被几何层降级为"+executed
                    +"并安全执行。下次同拓扑迎面门洞应直接选择"+executed
                    +"，不要再提出"+proposed+"。"),
                cache_entry_id=pending.get("cache_entry_id"),image_ref=None,cacheable=True))
            return dict(record,a4_queued=True,proposal_attributable=True)
        anomaly=checked["anomaly"]
        if anomaly:
            anomaly += "，实测单向通道宽度%.2fm，执行策略%s。结合通道约束评估下一次动作。" % (
                pending["track"]["min_width_m"],checked["maneuver"])
        payload.update(attributable=checked["attributable"],completed=checked["attributable"],
                       physical_ok=checked["physical_ok"],anomaly_type=anomaly,
                       social_judge="sim_tracked_geometry_v1", close_reason=checked["execution_issue"] or "passed",
                       social_compliance=("compliant" if checked["social_compliant"] is True else
                                          "violation" if checked["social_compliant"] is False else "unknown"))
        return self.ingest_feedback(payload,local_execution=checked["policy_executed"])

    def ingest_feedback(self, payload, *, local_execution=None):
        """Non-blocking attribution intake. Never waits on A4 VLM reflection."""
        from social_nav_mvp import ExecutionFeedback

        identity = {key: payload[key] for key in FEEDBACK_KEYS}
        key = _pending_key(identity)
        with self.pending_lock:
            pending = self.pending.pop(key, None)
        attributable = (payload.get("attributable") is True
                        and payload.get("safety_override") is not True
                        and payload.get("clock_reset") is not True)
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
        if pending.get("track") and local_execution is None:
            record["write_skipped_reason"]="local_evidence_required"
            return record
        if type(payload.get("physical_ok")) is not bool:
            record["write_skipped_reason"] = "physical_evidence_missing"
            return record
        physical_ok = payload["physical_ok"]
        compliance = payload.get("social_compliance")
        judge = payload.get("social_judge")
        anomaly = payload.get("anomaly_type")
        is_anomaly = bool(anomaly) or not physical_ok
        judged_compliant = compliance == "compliant" and (
            local_execution is True if pending.get("track") else verified_social_evidence(payload, pending["action"]))
        stop_release = bool(payload.get("stop_release"))
        if stop_release and not is_anomaly:
            # 停等脱困是兜底动作而非 VLM 一次做对：不回填，也无需 A4 复盘。
            record["write_skipped_reason"] = "stop_release_window"
            return record
        l2_rule_id = pending.get("l2_rule_id")
        if l2_rule_id and pending.get("l2_status") == "CANDIDATE":
            if not pending.get("l2_trial_applied"):
                record["l2_trial"] = "not_proven"
            elif is_anomaly:
                self.memory.set_l2_status(l2_rule_id, "REJECTED")
                record["l2_trial"] = "rejected"
            elif (payload.get("completed") is True and judged_compliant and physical_ok
                  and pending.get("cache_gate") is None):
                self.memory.set_l2_status(l2_rule_id, "VERIFIED")
                record["l2_trial"] = "promoted"
            else:
                record["l2_trial"] = "pending_verification"
            record["l2_rule_id"] = l2_rule_id
        intent_speed = getattr(pending["action"], "speed", None)
        label_certain = pending.get("cache_gate") is None
        if is_anomaly:
            # A4 异常路径中 cacheable 表示「标签可信、反思可写入 L2」；淘汰不受此限。
            cacheable = label_certain and not stop_release and payload.get("completed") is True
        else:
            cacheable = (
                not stop_release
                and label_certain
                and payload.get("completed") is True
                and judged_compliant
                and physical_ok
                and getattr(self,"cache_enabled",True)
                and (intent_speed == "SLOW_DOWN" or local_execution is True and
                     pending["action"].maneuver in ("YIELD_BEHIND","WAIT_OUTSIDE_DOOR"))
            )
        if is_anomaly and judge == "sim_corridor_geometry_v1":
            widths = [payload.get(k + "_map_clearance_m") for k in ("left", "right")]
            if all(type(w) in (float, int) and 0 < w <= 3 for w in widths):
                anomaly = ("%s，仿真复盘时人物中心至静态障碍横向净距左%.2fm、右%.2fm，"
                           "不含动态障碍。评估是否可在较宽侧减速绕行，切勿假定近障是人。"
                           % (anomaly, *widths))
                record["reflection_context"] = anomaly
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
        record["social_judge"] = judge
        record["cache_entry_id"] = pending.get("cache_entry_id")
        if self.persistence is not None:
            record["memory_out"] = str(self.persistence.path)
            with self.pending_lock:
                self.persist_inflight += 1
            threading.Thread(target=self._persist_after_a4, daemon=True).start()
        return record

    def _persist_after_a4(self):
        try:
            if self.a4 is not None:
                self.a4.wait_until_idle()
            if self.persistence is not None:
                self.persistence.save(
                    self.cache,
                    self.memory,
                    metadata={"stage": "ros_simulation", "writable": True, "simulated_execution": True},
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
        if self.path == "/observe":
            return self.handle_observe()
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
                # Deterministic mock only: permit explicit detection fields for ROS integration tests.
                supplied = fault.get("result_fields", {})
                for key in ("direction", "persons", "person_count", "clip_top1", "clip_margin", "cache_gate",
                            "photo_scene", "photographer_index"):
                    if key in supplied:
                        result[key] = supplied[key]
                identity.update(fault.get("response_override", {}))
            else:
                result = self.server.engine.decide(payload)
            response = {**identity, **result, "server_elapsed_s": time.monotonic() - started}
            # Do not log giant vectors.
            log_item = {k: v for k, v in response.items() if k != "vector"}
            self.server.record({"event": "decision", **log_item})
            self.reply(200, response)
        except Exception as exc:
            # Provider messages can contain request data or credentials.
            frames = [{"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
                      for frame in traceback.extract_tb(exc.__traceback__) if frame.name != "_chat"]
            self.server.record({**identity, "event": "error", "error_type": "decision_failed",
                                "vlm_attempts":getattr(exc,"vlm_attempts",0),
                                "vlm_retry":getattr(exc,"vlm_retry",None),
                                **error_metadata(exc), "server_elapsed_s":time.monotonic()-started,
                                "trace_frames": frames[-12:]})
            self.reply(500, {**identity, "error": "decision_failed"})
        finally:
            self.server.busy.release()

    def handle_observe(self):
        if not self.server.warm:
            return self.reply(503, {"error": "warming"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > 6_000_000:
                return self.reply(413, {"error": "invalid_size"})
            payload = json.loads(self.rfile.read(size))
            identity = {key: payload[key] for key in KEYS}
            if self.server.mode == "mock":
                result = payload.get("test_observation", {})
            else:
                result = self.server.engine.observe(payload)
            self.server.record({"event": "observation", **identity, **result})
            return self.reply(200, {**identity, **result})
        except BlockingIOError:
            return self.reply(429, {"error": "perception_busy"})
        except Exception as exc:
            frames = [{"file": Path(f.filename).name, "line": f.lineno, "function": f.name}
                      for f in traceback.extract_tb(exc.__traceback__)]
            self.server.record({"event": "observation_error", "exception_class": type(exc).__name__,
                                "trace_frames": frames[-12:]})
            return self.reply(400, {"error": "observation_failed"})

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
    parser.add_argument("--vlm-timeout-s", type=float, default=45.0,
                        help="Upstream VLM read timeout, independent of the ROS freshness checks")
    parser.add_argument("--log", required=True)
    parser.add_argument("--memory", help="Optional existing memory file")
    parser.add_argument("--memory-out", help="Writable sandbox path for cache/L2 persistence")
    parser.add_argument("--writable", action="store_true", help="Enable /feedback A4 writes")
    parser.add_argument("--allow-simulated-memory", action="store_true",
                        help="Gazebo experiments only: allow loading simulation-tagged memory")
    parser.add_argument("--min-verified-to-hit", type=int, default=1)
    parser.add_argument("--warmup-image", help="Real-mode warmup frame")
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--net-trace", action="store_true", help="Log httpcore connect/TLS/response timings to stderr")
    args = parser.parse_args()
    if not math.isfinite(args.vlm_timeout_s) or args.vlm_timeout_s <= 0:
        parser.error("--vlm-timeout-s must be finite and positive")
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
            allow_simulated=args.allow_simulated_memory,
            vlm_timeout_s=args.vlm_timeout_s,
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
