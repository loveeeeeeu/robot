"""不下载权重的边界测试；真实模型通过 run_photo_e2e.py 单独验证。"""
import tempfile
import unittest
from pathlib import Path

from adapters import (BgeFaissEmbedder, FaissDualLayerMemoryStore, FaissSemanticCacheStore,
                      LocalTopologyDenseEmbedder, MemoryPersistence, QwenVLClient)
from social_nav_mvp import (AsyncReflectionAgent, ExecutionFeedback, PerceptionRouterAgent,
                            SensorSnapshot, SocialAction, SocialNavMultiAgentSystem, TelemetrySample)


class PhotoPipelineBoundaryTests(unittest.TestCase):
    def test_bge_failure_is_not_silent(self):
        from unittest.mock import patch
        with patch.object(BgeFaissEmbedder, "_try_load_bge"):
            with self.assertRaises(RuntimeError):
                BgeFaissEmbedder()

    def test_strict_vlm_does_not_use_mock(self):
        from unittest.mock import patch
        with patch.object(QwenVLClient, "_init_client"):
            client = QwenVLClient(strict_vision=True)
        with self.assertRaises(RuntimeError):
            client.decide_social_action("scene", "rule", None, "missing.png")

    def test_stop_direction_maps_to_neutral_direction(self):
        self.assertEqual(QwenVLClient._normalize_action({"direction": "STOP", "speed": "STOP"})[:2],
                         ("STRAIGHT", "STOP"))

    def test_strict_vlm_rejects_missing_image(self):
        from unittest.mock import patch
        with patch.object(QwenVLClient, "_init_client"):
            client = QwenVLClient(strict_vision=True)
        client._client = object()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                client._chat("system", "user", str(Path(tmp) / "missing.png"))

    def test_simulated_cache_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            embedder = LocalTopologyDenseEmbedder()
            cache = FaissSemanticCacheStore(embedder)
            memory = FaissDualLayerMemoryStore(embedder)
            persistence = MemoryPersistence(Path(tmp) / "memory.json")
            persistence.save(cache, memory, metadata={"simulated_execution": True})
            with self.assertRaises(ValueError):
                persistence.load(cache, memory)
            self.assertTrue(persistence.load(cache, memory, allow_simulated=True))

    def test_guard_rejects_high_similarity_with_different_people_count(self):
        embedder = LocalTopologyDenseEmbedder()
        cache = FaissSemanticCacheStore(embedder, hit_threshold=0.0, require_same_activity=True)
        router = PerceptionRouterAgent(embedder, cache)
        first = SensorSnapshot("行人迎面", "检测人数2", "未知")
        desc = router.build_descriptor(first)
        cache.upsert_verified(desc, embedder.encode(desc), SocialAction("RIGHT", "STOP", 0, 0, "SLOW_VLM_RAG"))
        _, _, hit, _, _ = router.perceive_and_route(SensorSnapshot("行人迎面", "检测人数1", "未知"))
        self.assertIsNone(hit)

    def test_low_or_missing_clip_margin_forces_miss_even_on_exact_match(self):
        embedder = LocalTopologyDenseEmbedder()
        cache = FaissSemanticCacheStore(embedder, hit_threshold=0.9, require_same_activity=True)
        router = PerceptionRouterAgent(embedder, cache, min_clip_margin=0.02)
        snap = SensorSnapshot("行人举手停止", "检测人数1", "未知", clip_margin=0.03)
        desc = router.build_descriptor(snap)
        cache.upsert_verified(desc, embedder.encode(desc), SocialAction("STRAIGHT", "STOP", 0, 0, "SLOW_VLM_RAG"))
        self.assertIsNotNone(router.perceive_and_route(snap)[2])
        for margin in (0.019, None, float("nan"), -1):
            snap.clip_margin = margin
            self.assertIsNotNone(router.cache_gate_reason(snap))
            self.assertIsNone(router.perceive_and_route(snap)[2])
        snap.clip_margin = 0.02
        self.assertIsNone(router.cache_gate_reason(snap))
        self.assertIsNotNone(router.perceive_and_route(snap)[2])

    def test_cross_detector_conflict_forces_miss_even_with_high_margin_and_gate_disabled(self):
        embedder = LocalTopologyDenseEmbedder()
        cache = FaissSemanticCacheStore(embedder, hit_threshold=0.9, require_same_activity=True)
        router = PerceptionRouterAgent(embedder, cache, min_clip_margin=None)
        snap = SensorSnapshot("空走廊", "检测人数1", "未知", clip_margin=0.2, person_count=1)
        desc = router.build_descriptor(snap)
        cache.upsert_verified(desc, embedder.encode(desc), SocialAction("STRAIGHT", "CONSTANT", 0.3, 0, "SLOW_VLM_RAG"))
        self.assertEqual(router.cache_gate_reason(snap), "detector_conflict_person_vs_empty")
        self.assertIsNone(router.perceive_and_route(snap)[2])
        snap.person_count = 0
        self.assertIsNone(router.cache_gate_reason(snap))
        self.assertIsNotNone(router.perceive_and_route(snap)[2])

    def test_no_detected_person_and_two_person_photo_is_uncertain(self):
        router = PerceptionRouterAgent(LocalTopologyDenseEmbedder(), None, min_clip_margin=0.02)
        snap = SensorSnapshot("双人拍照空旷", "检测人数0", "未知", clip_margin=0.3, person_count=0)
        self.assertEqual(router.cache_gate_reason(snap), "detector_conflict_no_person_vs_two_person_photo")
        snap.person_count = None
        self.assertIsNone(router.cache_gate_reason(snap))

    def test_uncertain_success_is_not_written_to_cache(self):
        from unittest.mock import MagicMock
        cache, memory, vlm = MagicMock(), MagicMock(), MagicMock()
        agent = AsyncReflectionAgent(cache, memory, vlm)
        try:
            feedback = ExecutionFeedback("scene", {}, SocialAction("STRAIGHT", "STOP", 0, 0, "SLOW_VLM_RAG"),
                                         False, cacheable=False)
            agent.submit_feedback(feedback)
            agent.wait_until_idle()
            cache.upsert_verified.assert_not_called()
            self.assertFalse(agent.errors)
        finally:
            agent.shutdown()

    def test_margin_threshold_must_be_finite_and_nonnegative(self):
        for value in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                PerceptionRouterAgent(LocalTopologyDenseEmbedder(), None, min_clip_margin=value)

    def test_uncertain_anomaly_reflects_without_persisting_l2(self):
        from unittest.mock import MagicMock
        cache, memory, vlm = MagicMock(), MagicMock(), MagicMock()
        vlm.reflect_on_anomaly.return_value = "lesson"
        agent = AsyncReflectionAgent(cache, memory, vlm)
        try:
            feedback = ExecutionFeedback("scene", {}, SocialAction("STRAIGHT", "STOP", 0, 0, "SLOW_VLM_RAG"),
                                         True, "Proxemics_Violation", image_ref="frame.png", cacheable=False)
            agent.submit_feedback(feedback)
            agent.wait_until_idle()
            vlm.reflect_on_anomaly.assert_called_once()
            memory.add_l2_lesson.assert_not_called()
            self.assertFalse(agent.errors)
        finally:
            agent.shutdown()

    def test_uncertain_step_passes_original_image_to_slow_path(self):
        from unittest.mock import MagicMock
        system = SocialNavMultiAgentSystem()
        system.a4_reflection.shutdown()
        system.a4_reflection = MagicMock()
        system.a2_decision = MagicMock()
        action = SocialAction("STRAIGHT", "STOP", 0, 0, "SLOW_VLM_RAG")
        system.a2_decision.decide.return_value = (action, None, None, 1.0)
        system.a1_router.min_clip_margin = 0.02
        try:
            with tempfile.TemporaryDirectory() as tmp:
                image = Path(tmp) / "scene.png"
                image.write_bytes(b"test")
                snap = SensorSnapshot("行人交谈", "检测人数1", "未知", image_ref=str(image), clip_margin=0.01)
                desc = system.a1_router.build_descriptor(snap)
                system.cache_store.upsert_verified(desc, system.embedder.encode(desc), action)
                system.step("uncertain", snap, TelemetrySample(0, 0, 1, 1.5, 0))
                args, kwargs = system.a2_decision.decide.call_args
                self.assertIn("标签不确定", args[0])
                self.assertEqual(kwargs["image_path"], str(image))
                self.assertFalse(system.a4_reflection.submit_feedback.call_args.args[0].cacheable)
        finally:
            system.close()


if __name__ == "__main__":
    unittest.main()
