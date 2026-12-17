# -*- coding: utf-8 -*-
import unittest

from ros1_nav.arbiter_core import ArbiterCore
from ros1_nav.attribution import ExecutionWindow, summarize_window
from ros1_nav.stop_release import StopReleaseMonitor


def run(monitor, seconds, *, start=0.0, stopped=True, v=0.0, front=1.03, left=1.2, right=0.3, front_fn=None):
    event, t = None, start
    while t < start + seconds:
        f = front_fn(t) if front_fn else front
        out = monitor.update(t, stopped=stopped, v=v, front_min=f, left_min=left, right_min=right)
        event = event or out
        t += 0.05
    return event, t


class StopReleaseMonitorTests(unittest.TestCase):
    def test_releases_after_wait_when_static_with_side_space(self):
        monitor = StopReleaseMonitor(wait_s=3.5)
        event, _ = run(monitor, 3.4)
        self.assertIsNone(event)
        event, t = run(monitor, 0.3, start=3.4)
        self.assertIsNotNone(event)
        self.assertEqual(event["clear_side"], "LEFT")
        self.assertTrue(monitor.active(t))

    def test_no_release_when_pedestrian_moving(self):
        monitor = StopReleaseMonitor(wait_s=3.5)
        event, _ = run(monitor, 6.0, front_fn=lambda t: 1.0 + 0.1 * t)
        self.assertIsNone(event)

    def test_no_release_without_side_space(self):
        monitor = StopReleaseMonitor(wait_s=3.5, side_clear_m=0.45)
        event, _ = run(monitor, 6.0, left=0.3, right=0.2)
        self.assertIsNone(event)

    def test_no_release_when_too_close(self):
        monitor = StopReleaseMonitor(wait_s=3.5, min_front_m=0.65)
        event, _ = run(monitor, 6.0, front=0.5)
        self.assertIsNone(event)

    def test_no_release_while_robot_moving(self):
        monitor = StopReleaseMonitor(wait_s=3.5)
        event, _ = run(monitor, 6.0, v=0.05)
        self.assertIsNone(event)

    def test_gesture_stop_waits_longer(self):
        monitor = StopReleaseMonitor(wait_s=3.5, gesture_wait_s=12.0)
        monitor.note_stop(gesture=True)
        event, _ = run(monitor, 11.9)
        self.assertIsNone(event)
        event, _ = run(monitor, 0.3, start=11.9)
        self.assertIsNotNone(event)
        self.assertEqual(event["kind"], "gesture")

    def test_ordinary_stop_kind(self):
        monitor = StopReleaseMonitor(wait_s=3.5, gesture_wait_s=12.0)
        monitor.note_stop(gesture=False)
        event, _ = run(monitor, 3.8)
        self.assertEqual(event["kind"], "ordinary")

    def test_wait_restarts_when_stop_interrupted(self):
        monitor = StopReleaseMonitor(wait_s=3.5)
        run(monitor, 3.0)
        run(monitor, 0.1, start=3.0, stopped=False)
        event, _ = run(monitor, 3.0, start=3.1)
        self.assertIsNone(event)


class ArbiterReleaseTests(unittest.TestCase):
    def test_release_moves_slowly_from_stop(self):
        core = ArbiterCore()
        core.apply_intent("STOP", 2.5, 0.0)
        self.assertTrue(core.release_stop(1.0))
        out = core.tick(1.05, 0.05, 0.2, 0.0)
        self.assertEqual(out["substate"], "RELEASE_SLOW")
        for i in range(40):
            out = core.tick(1.1 + 0.05 * i, 0.05, 0.2, 0.0)
        self.assertAlmostEqual(out["v"], core.release_cap, places=3)

    def test_safety_still_overrides_release(self):
        core = ArbiterCore()
        core.release_stop(0.0)
        out = core.tick(0.05, 0.05, 0.2, 0.0, safety_reason="front_obstacle")
        self.assertEqual(out["state"], "SAFETY_OVERRIDE")
        self.assertEqual(out["v"], 0.0)

    def test_gesture_release_uses_lower_cap(self):
        core = ArbiterCore()
        core.release_stop(0.0, cap=0.04)
        out = None
        for i in range(60):
            out = core.tick(0.05 * (i + 1), 0.05, 0.2, 0.0)
        self.assertAlmostEqual(out["v"], 0.04, places=3)

    def test_release_refused_after_abort(self):
        core = ArbiterCore()
        core.abort_latched = True
        self.assertFalse(core.release_stop(0.0))


class ReleaseAttributionTests(unittest.TestCase):
    def test_release_window_flag_propagates(self):
        window = ExecutionWindow("e", 0, 3, "STOP", 0.0, stop_release=True)
        window.sample(mono=0.1, v=0.0, front_min_m=1.0, state="ACTIVE_INTENT")
        summary = summarize_window(window, close_reason="stop_release", now_mono=4.0)
        self.assertTrue(summary["stop_release"])


class ReleaseFeedbackTests(unittest.TestCase):
    def _engine(self):
        import threading
        from types import SimpleNamespace

        from cognitive_service import ReadOnlyEngine

        engine = object.__new__(ReadOnlyEngine)
        engine.writable = True
        engine.persistence = None
        engine.persist_inflight = 0
        engine.pending_lock = threading.Lock()
        engine.submitted = []
        engine.a4 = SimpleNamespace(submit_feedback=engine.submitted.append)
        engine.pending = {
            ("e", 0, 1): {
                "descriptor": "d",
                "vector": [0.0],
                "action": SimpleNamespace(direction="RIGHT", speed="SLOW_DOWN", source="SLOW_VLM_RAG", label=lambda: "x"),
                "cache_entry_id": None,
                "cache_gate": None,
                "source": "qwen_vl",
                "raw_source": "SLOW_VLM_RAG",
            }
        }
        return engine

    def _payload(self, **extra):
        payload = {
            "episode_id": "e", "epoch_id": 0, "request_seq": 1, "attributable": True,
            "physical_ok": True, "social_compliance": "compliant", "anomaly_type": None,
        }
        payload.update(extra)
        return payload

    def _corridor_evidence(self):
        return {"source": "simulation_ground_truth", "person": [1.0, 0.0],
                "heading_yaw": 0.0, "path": [[i / 20.0, -.8] for i in range(41)]}

    def test_release_window_skips_cache_backfill(self):
        engine = self._engine()
        record = engine.ingest_feedback(self._payload(stop_release=True))
        self.assertEqual(record["write_skipped_reason"], "stop_release_window")
        self.assertEqual(engine.submitted, [])

    def test_incomplete_window_not_cacheable(self):
        engine = self._engine()
        record = engine.ingest_feedback(self._payload(completed=False))
        self.assertTrue(record["a4_queued"])
        self.assertFalse(record["cacheable"])

    def test_missing_physical_evidence_and_override_cannot_change_memory(self):
        for payload, reason in ((self._payload(physical_ok=None), "physical_evidence_missing"),
                                (self._payload(physical_ok="false"), "physical_evidence_missing"),
                                (self._payload(safety_override=True), "not_attributable"),
                                (self._payload(clock_reset=True), "not_attributable")):
            engine = self._engine()
            record = engine.ingest_feedback(payload)
            self.assertEqual(record["write_skipped_reason"], reason)
            self.assertEqual(engine.submitted, [])

    def test_completed_compliant_window_cacheable(self):
        engine = self._engine()
        record = engine.ingest_feedback(self._payload(completed=True, social_judge="sim_corridor_geometry_v1",
                                                      social_evidence=self._corridor_evidence()))
        self.assertTrue(record["cacheable"])

    def test_unverified_compliance_is_not_cacheable(self):
        engine = self._engine()
        record = engine.ingest_feedback(self._payload(completed=True))
        self.assertFalse(record["cacheable"])
        engine = self._engine()
        record = engine.ingest_feedback(self._payload(completed=True, social_judge="sim_corridor_geometry_v1"))
        self.assertFalse(record["cacheable"])

    def test_anomaly_with_certain_label_allows_l2(self):
        engine = self._engine()
        engine.ingest_feedback(self._payload(completed=True, physical_ok=False, anomaly_type="Obstacle_Too_Close"))
        self.assertTrue(engine.submitted[0].is_anomaly)
        self.assertTrue(engine.submitted[0].cacheable)

    def test_partial_anomaly_allows_eviction_but_not_lesson_creation(self):
        engine = self._engine()
        engine.ingest_feedback(self._payload(completed=False, physical_ok=False, anomaly_type="Sudden_Braking"))
        self.assertTrue(engine.submitted[0].is_anomaly)
        self.assertFalse(engine.submitted[0].cacheable)

    def test_release_window_anomaly_still_reaches_a4_uncacheable(self):
        engine = self._engine()
        record = engine.ingest_feedback(
            self._payload(stop_release=True, physical_ok=False, anomaly_type="Proxemics_Violation")
        )
        self.assertTrue(record["a4_queued"])
        self.assertFalse(engine.submitted[0].cacheable)


class CandidateLessonTests(unittest.TestCase):
    def test_qwen_reports_candidate_use_only_when_l2_exists(self):
        from unittest.mock import patch
        from adapters import QwenVLClient
        with patch.object(QwenVLClient, "_init_client"):
            client = QwenVLClient(strict_vision=True)
        client._client = object()
        client._chat = lambda *args, **kwargs: '{"direction":"RIGHT","speed":"SLOW_DOWN","reason":"依据经验","used_l2":true}'
        client.decide_social_action("scene", "rule", "candidate", "image")
        self.assertIs(client.last_used_l2, True)
        client.decide_social_action("scene", "rule", None, "image")
        self.assertIsNone(client.last_used_l2)

    def test_explicit_candidate_recommendation_is_unambiguous(self):
        from cognitive_service import candidate_recommendation
        self.assertEqual(candidate_recommendation("绕右侧 [推荐动作:RIGHT/SLOW_DOWN]"), ("RIGHT", "SLOW_DOWN"))
        self.assertIsNone(candidate_recommendation("建议靠右减速"))
        self.assertIsNone(candidate_recommendation("[推荐动作:LEFT/SLOW_DOWN] [推荐动作:RIGHT/SLOW_DOWN]"))

    def _memory(self):
        from adapters import FaissDualLayerMemoryStore, LocalTopologyDenseEmbedder

        embedder = LocalTopologyDenseEmbedder(dim=384)
        return embedder, FaissDualLayerMemoryStore(embedder, dim=384)

    def test_verified_preferred_over_candidate_and_rejected_hidden(self):
        embedder, memory = self._memory()
        scene = "社交活动:走廊单人迎面 | 布局:检测人数1 | 物理拓扑:未知"
        cand = memory.add_l2_lesson(scene, "待验证教训")
        _, lesson = memory.retrieve_top1_each(embedder.encode(scene))
        self.assertEqual(lesson.rule_id, cand)
        ver = memory.add_l2_lesson(scene + " ", "已验证教训", status="VERIFIED")
        _, lesson = memory.retrieve_top1_each(embedder.encode(scene))
        self.assertEqual(lesson.rule_id, ver)
        memory.set_l2_status(ver, "REJECTED")
        memory.set_l2_status(cand, "REJECTED")
        _, lesson = memory.retrieve_top1_each(embedder.encode(scene))
        self.assertIsNone(lesson)

    def test_lesson_scope_filters_before_ranking(self):
        embedder, memory = self._memory()
        scene = "社交活动:走廊单人迎面 | 布局:检测人数1 | 物理拓扑:走廊"
        vec = embedder.encode(scene)
        memory.add_l2_lesson(scene, "较宽一侧减速", status="VERIFIED")
        self.assertIsNotNone(memory.retrieve_top1_each(vec, scene=scene)[1])
        for mismatch in ("", scene.replace("人数1", "人数0"), scene.replace("迎面", "停等"),
                         scene.replace("拓扑:走廊", "拓扑:门洞")):
            self.assertIsNone(memory.retrieve_top1_each(vec, scene=mismatch)[1])

    def test_feedback_promotes_or_rejects_candidate(self):
        _, memory = self._memory()
        rid = memory.add_l2_lesson("社交活动:走廊单人迎面", "教训")
        feedback = ReleaseFeedbackTests()
        engine = feedback._engine()
        engine.memory = memory
        engine.pending[("e", 0, 1)].update(l2_rule_id=rid, l2_status="CANDIDATE", l2_trial_applied=True)
        record = engine.ingest_feedback(feedback._payload(completed=True, social_judge="sim_corridor_geometry_v1",
                                                          social_evidence=feedback._corridor_evidence()))
        self.assertEqual(record["l2_trial"], "promoted")
        self.assertEqual(memory._l2_lessons[0].status, "VERIFIED")

        engine = feedback._engine()
        engine.memory = memory
        memory.set_l2_status(rid, "CANDIDATE")
        engine.pending[("e", 0, 1)].update(l2_rule_id=rid, l2_status="CANDIDATE", l2_trial_applied=True)
        record = engine.ingest_feedback(feedback._payload(physical_ok=False, anomaly_type="Freezing_Deadlock"))
        self.assertEqual(record["l2_trial"], "rejected")
        self.assertEqual(memory._l2_lessons[0].status, "REJECTED")

    def test_candidate_without_adoption_or_judge_remains_candidate(self):
        _, memory = self._memory()
        rid = memory.add_l2_lesson("scene", "rule")
        feedback = ReleaseFeedbackTests()
        engine = feedback._engine()
        engine.memory = memory
        engine.pending[("e", 0, 1)].update(l2_rule_id=rid, l2_status="CANDIDATE", l2_trial_applied=False)
        record = engine.ingest_feedback(feedback._payload(completed=True, social_judge="sim_corridor_geometry_v1"))
        self.assertEqual(record["l2_trial"], "not_proven")
        self.assertEqual(memory._l2_lessons[0].status, "CANDIDATE")
        engine = feedback._engine()
        engine.memory = memory
        engine.pending[("e", 0, 1)].update(l2_rule_id=rid, l2_status="CANDIDATE", l2_trial_applied=True)
        record = engine.ingest_feedback(feedback._payload(completed=True))
        self.assertEqual(record["l2_trial"], "pending_verification")
        self.assertEqual(memory._l2_lessons[0].status, "CANDIDATE")


if __name__ == "__main__":
    unittest.main()
