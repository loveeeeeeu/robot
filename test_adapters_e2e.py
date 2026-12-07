# -*- coding: utf-8 -*-
"""
阶段 1：真实组件（adapters）端到端回归 + θ_hit 标定。

默认在无 API Key / 无 BGE 权重时自动降级：
  - 向量: LocalTopologyDenseEmbedder（或已安装则用 BGE）
  - VLM : Mock 兜底（或已配置 Key 则用 Qwen）
  - 检索: faiss.IndexFlatIP（或 NumPy FlatIP）

运行:
  python -m unittest test_adapters_e2e.py -v
  python test_adapters_e2e.py   # 额外打印 θ_hit 标定
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from adapters import LocalTopologyDenseEmbedder, RealSocialNavSystem, calibrate_hit_threshold
from social_nav_mvp import MockVLMClient, SensorSnapshot, TelemetrySample


class TestAdaptersFrameworkE2E(unittest.TestCase):
    """用 adapters 中层插件复跑与 MVP 同构的 6 条业务闭环。"""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        root = Path(self._tmpdir.name)
        self.system = RealSocialNavSystem(
            hit_threshold=0.90,
            memory_path=str(root / "memory_store.json"),
            csv_path=str(root / "decision_metrics.csv"),
            auto_load_memory=False,
            auto_save_memory=True,
            prefer_bge=False,
            min_clip_margin=None,
        )
        # 保证无 Key 时行为稳定、且快慢通道耗时可对比
        mock = MockVLMClient(simulated_latency_sec=0.08)
        self.system.vlm_client = mock
        self.system.a2_decision.vlm_client = mock
        self.system.a4_reflection.vlm_client = mock

    def tearDown(self) -> None:
        self.system.close()
        self._tmpdir.cleanup()

    def _run_one_cycle(self, snap: SensorSnapshot, telemetry: TelemetrySample):
        descriptor, vec, hit_entry, max_sim, a1_ms = self.system.a1_router.perceive_and_route(snap)
        cache_id = None
        if hit_entry is not None:
            action = hit_entry.action
            cache_id = hit_entry.entry_id
            l1_rule, l2_lesson = None, None
            total_ms = a1_ms
        else:
            action, l1_rule, l2_lesson, a2_ms = self.system.a2_decision.decide(descriptor, vec)
            total_ms = a1_ms + a2_ms

        feedback = self.system.a3_monitor.execute_and_monitor(
            descriptor=descriptor,
            vec=vec,
            action=action,
            telemetry=telemetry,
            cache_entry_id=cache_id,
        )
        self.system.a4_reflection.submit_feedback(feedback)
        self.system.a4_reflection.wait_until_idle()
        self.system.log_cycle(descriptor, hit_entry, max_sim, action, total_ms, feedback)
        return {
            "descriptor": descriptor,
            "hit_entry": hit_entry,
            "max_sim": max_sim,
            "action": action,
            "l1_rule": l1_rule,
            "l2_lesson": l2_lesson,
            "feedback": feedback,
            "total_ms": total_ms,
        }

    def test_e2e_01_cold_start_and_cache_hit_speedup(self) -> None:
        snap_1 = SensorSnapshot(
            activity_tag="双人拍照",
            layout_desc="摄影师在左,被拍者在右,间距3.0m",
            topology_desc="摄影师背后空旷",
        )
        smooth = TelemetrySample(0.35, 0.22, 0.5, min_human_dist=1.2, zero_vel_duration=0.0)
        r1 = self._run_one_cycle(snap_1, smooth)
        self.assertIsNone(r1["hit_entry"])
        self.assertEqual(r1["action"].source, "SLOW_VLM_RAG")
        self.assertEqual(r1["action"].direction, "LEFT")
        self.assertFalse(r1["feedback"].is_anomaly)
        self.assertEqual(self.system.cache_store.size(), 1)

        snap_2 = SensorSnapshot(
            activity_tag="双人拍照",
            layout_desc="摄影师在左,被拍者在右,间距2.7m",
            topology_desc="摄影师背后空旷",
        )
        r2 = self._run_one_cycle(snap_2, smooth)
        self.assertIsNotNone(r2["hit_entry"])
        self.assertGreaterEqual(r2["max_sim"], 0.90)
        self.assertEqual(r2["action"].source, "FAST_CACHE")
        self.assertLess(r2["total_ms"], r1["total_ms"] / 5.0)

    def test_e2e_02_topology_change_triggers_safe_miss(self) -> None:
        smooth = TelemetrySample(0.35, 0.22, 0.5, min_human_dist=1.2, zero_vel_duration=0.0)
        self._run_one_cycle(
            SensorSnapshot("双人拍照", "摄影师在左,被拍者在右,间距3.0m", "摄影师背后空旷"),
            smooth,
        )
        snap_wall = SensorSnapshot(
            activity_tag="双人拍照",
            layout_desc="摄影师在左,被拍者在右,间距2.5m",
            topology_desc="摄影师背后受阻(紧贴墙壁)",
        )
        wait_tel = TelemetrySample(0.20, 0.0, 0.5, min_human_dist=1.6, zero_vel_duration=3.5)
        r_wall = self._run_one_cycle(snap_wall, wait_tel)
        self.assertIsNone(r_wall["hit_entry"])
        self.assertLess(r_wall["max_sim"], 0.90)
        self.assertEqual(r_wall["action"].speed, "STOP")
        self.assertEqual(self.system.cache_store.size(), 2)

    def test_e2e_03_doorway_deadlock_reflection_and_evolution(self) -> None:
        doorway = SensorSnapshot("狭窄门洞迎面", "正前方1.5m单人迎面走出", "门洞宽度0.9m两侧受限")
        r1 = self._run_one_cycle(
            doorway,
            TelemetrySample(0.20, 0.01, 0.5, min_human_dist=0.75, zero_vel_duration=4.2),
        )
        self.assertEqual(r1["action"].speed, "SLOW_DOWN")
        self.assertEqual(r1["feedback"].anomaly_type, "Freezing_Deadlock")
        self.assertEqual(self.system.memory_store.l2_count(), 1)
        self.assertEqual(self.system.cache_store.size(), 0)

        polite = TelemetrySample(0.20, 0.0, 0.5, min_human_dist=1.4, zero_vel_duration=3.5)
        r2 = self._run_one_cycle(doorway, polite)
        self.assertIsNotNone(r2["l2_lesson"])
        self.assertEqual(r2["action"].speed, "STOP")
        self.assertEqual(self.system.cache_store.size(), 1)

        r3 = self._run_one_cycle(doorway, polite)
        self.assertIsNotNone(r3["hit_entry"])
        self.assertEqual(r3["action"].source, "FAST_CACHE")

    def test_e2e_04_bad_cache_eviction_on_proxemics_violation(self) -> None:
        snap = SensorSnapshot("双人拍照", "摄影师在左,被拍者在右,间距3.0m", "摄影师背后空旷")
        self._run_one_cycle(snap, TelemetrySample(0.35, 0.22, 0.5, 1.2, 0.0))
        r_bad = self._run_one_cycle(snap, TelemetrySample(0.35, 0.22, 0.5, 0.35, 0.0))
        self.assertIsNotNone(r_bad["hit_entry"])
        self.assertEqual(r_bad["feedback"].anomaly_type, "Proxemics_Violation")
        self.assertEqual(self.system.cache_store.size(), 0)
        self.assertEqual(self.system.memory_store.l2_count(), 1)
        _, _, hit_after, _, _ = self.system.a1_router.perceive_and_route(snap)
        self.assertIsNone(hit_after)

    def test_e2e_05_intentional_stop_not_misclassified_as_freezing(self) -> None:
        snap = SensorSnapshot("双人拍照", "摄影师在左,被拍者在右,间距2.5m", "摄影师背后受阻(紧贴墙壁)")
        res = self._run_one_cycle(snap, TelemetrySample(0.0, 0.0, 0.5, 1.8, 6.0))
        self.assertEqual(res["action"].speed, "STOP")
        self.assertFalse(res["feedback"].is_anomaly)
        self.assertEqual(self.system.memory_store.l2_count(), 0)

    def test_e2e_06_sudden_braking_triggers_anomaly_and_reflection(self) -> None:
        snap = SensorSnapshot("十字路口交汇", "右侧2.0m行人横向穿行", "前方通道开阔")
        res = self._run_one_cycle(snap, TelemetrySample(0.40, 0.0, 0.25, 1.0, 0.25))
        self.assertEqual(res["feedback"].anomaly_type, "Sudden_Braking")
        self.assertEqual(self.system.memory_store.l2_count(), 1)
        self.assertEqual(self.system.cache_store.size(), 0)

    def test_persistence_roundtrip(self) -> None:
        snap = SensorSnapshot("双人拍照", "摄影师在左,被拍者在右,间距3.0m", "摄影师背后空旷")
        self._run_one_cycle(snap, TelemetrySample(0.35, 0.22, 0.5, 1.2, 0.0))
        self.assertTrue(Path(self.system.persistence.path).exists())
        self.assertTrue(Path(self.system.csv_logger.path).exists())

        system2 = RealSocialNavSystem(
            hit_threshold=0.90,
            memory_path=str(self.system.persistence.path),
            csv_path=str(Path(self._tmpdir.name) / "decision_metrics_2.csv"),
            auto_load_memory=True,
            auto_save_memory=False,
            prefer_bge=False,
            min_clip_margin=None,
        )
        try:
            self.assertEqual(system2.cache_store.size(), 1)
            _, _, hit, sim, _ = system2.a1_router.perceive_and_route(snap)
            self.assertIsNotNone(hit)
            self.assertGreaterEqual(sim, 0.90)
        finally:
            system2.close()


class TestThetaCalibration(unittest.TestCase):
    def test_calibrate_separates_topology(self) -> None:
        stats = calibrate_hit_threshold(LocalTopologyDenseEmbedder())
        self.assertGreater(stats["sim_same_topology"], stats["sim_topology_change"])
        self.assertGreater(stats["sim_same_topology"], 0.90)
        self.assertLess(stats["sim_topology_change"], 0.90)
        self.assertGreaterEqual(stats["suggested_theta_hit"], 0.55)
        self.assertLessEqual(stats["suggested_theta_hit"], 0.95)


if __name__ == "__main__":
    print("=== θ_hit 标定 ===")
    for k, v in calibrate_hit_threshold().items():
        print(f"  {k}: {v}")
    print()
    unittest.main(verbosity=2)
