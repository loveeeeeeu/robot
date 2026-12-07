# -*- coding: utf-8 -*-
"""
================================================================================
第 3 章多智能体框架端到端 (E2E) 测试套件
无需 ROS / Gazebo 仿真，直接验证 A1 -> A2 -> A3 -> A4 全链路闭环逻辑。

运行方式:
  确保本文件与 social_nav_mvp.py 在同一目录下，执行:
  python -m unittest test_social_nav_e2e.py -v
================================================================================
"""

import unittest
from social_nav_mvp import (
    MockVLMClient,
    SensorSnapshot,
    SocialNavMultiAgentSystem,
    TelemetrySample,
)


class TestSocialNavFrameworkE2E(unittest.TestCase):
    """覆盖 6 大核心业务闭环的端到端回归测试"""

    def setUp(self) -> None:
        self.system = SocialNavMultiAgentSystem(hit_threshold=0.90)
        # 测试中将模拟 VLM 延迟设为 0.08s（代表真实 2~3s 慢通道），兼顾单测速度与快慢对比
        self.system.vlm_client = MockVLMClient(simulated_latency_sec=0.08)
        self.system.a2_decision.vlm_client = self.system.vlm_client
        self.system.a4_reflection.vlm_client = self.system.vlm_client

    def tearDown(self) -> None:
        self.system.close()

    def _run_one_cycle(self, snap: SensorSnapshot, telemetry: TelemetrySample):
        """执行一次完整的 A1 -> (A2) -> A3 -> A4 端到端闭环并返回全过程可观测状态"""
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

    # ------------------------------------------------------------------
    # E2E 1: 冷启动慢通道 -> 验真回填缓存 -> 相似场景快通道提速命中
    # ------------------------------------------------------------------
    def test_e2e_01_cold_start_and_cache_hit_speedup(self) -> None:
        snap_1 = SensorSnapshot(
            activity_tag="双人拍照",
            layout_desc="摄影师在左,被拍者在右,间距3.0m",
            topology_desc="摄影师背后空旷",
        )
        smooth_telemetry = TelemetrySample(
            v_prev=0.35, v_curr=0.22, dt=0.5, min_human_dist=1.2, zero_vel_duration=0.0
        )

        # 第 1 次：冷启动必走慢通道，零异常后写入缓存
        r1 = self._run_one_cycle(snap_1, smooth_telemetry)
        self.assertIsNone(r1["hit_entry"])
        self.assertEqual(r1["action"].source, "SLOW_VLM_RAG")
        self.assertEqual(r1["action"].direction, "LEFT")
        self.assertFalse(r1["feedback"].is_anomaly)
        self.assertEqual(self.system.cache_store.size(), 1)

        # 第 2 次：换场地间距微变，但拓扑一致 -> 预期快通道命中且耗时大幅下降
        snap_2 = SensorSnapshot(
            activity_tag="双人拍照",
            layout_desc="摄影师在左,被拍者在右,间距2.7m",
            topology_desc="摄影师背后空旷",
        )
        r2 = self._run_one_cycle(snap_2, smooth_telemetry)
        self.assertIsNotNone(r2["hit_entry"])
        self.assertGreaterEqual(r2["max_sim"], 0.90)
        self.assertEqual(r2["action"].source, "FAST_CACHE")
        self.assertEqual(r2["action"].direction, "LEFT")
        self.assertLess(r2["total_ms"], r1["total_ms"] / 5.0)

    # ------------------------------------------------------------------
    # E2E 2: 物理拓扑突变（摄影师紧贴墙壁）-> 必须安全 Miss 并切换为 STOP
    # ------------------------------------------------------------------
    def test_e2e_02_topology_change_triggers_safe_miss(self) -> None:
        smooth_telemetry = TelemetrySample(
            v_prev=0.35, v_curr=0.22, dt=0.5, min_human_dist=1.2, zero_vel_duration=0.0
        )
        # 先沉淀一条“背后空旷 -> 向左绕行”的缓存
        self._run_one_cycle(
            SensorSnapshot("双人拍照", "摄影师在左,被拍者在右,间距3.0m", "摄影师背后空旷"),
            smooth_telemetry,
        )
        self.assertEqual(self.system.cache_store.size(), 1)

        # 遭遇拓扑突变：背后紧贴墙壁 -> 绝不能盲目复读旧缓存！
        snap_wall = SensorSnapshot(
            activity_tag="双人拍照",
            layout_desc="摄影师在左,被拍者在右,间距2.5m",
            topology_desc="摄影师背后受阻(紧贴墙壁)",
        )
        wait_telemetry = TelemetrySample(
            v_prev=0.20, v_curr=0.0, dt=0.5, min_human_dist=1.6, zero_vel_duration=3.5
        )
        r_wall = self._run_one_cycle(snap_wall, wait_telemetry)

        self.assertIsNone(r_wall["hit_entry"])
        self.assertLess(r_wall["max_sim"], 0.90)
        self.assertEqual(r_wall["action"].source, "SLOW_VLM_RAG")
        self.assertEqual(r_wall["action"].speed, "STOP")
        self.assertFalse(r_wall["feedback"].is_anomaly)
        # 新策略验真后，缓存库应增长为 2 条不同拓扑的经验
        self.assertEqual(self.system.cache_store.size(), 2)

    # ------------------------------------------------------------------
    # E2E 3: 狭窄门洞三轮无微调自进化（死锁 -> 写 L2 -> 改停等 -> 进缓存）
    # ------------------------------------------------------------------
    def test_e2e_03_doorway_deadlock_reflection_and_evolution(self) -> None:
        doorway_snap = SensorSnapshot(
            activity_tag="狭窄门洞迎面",
            layout_desc="正前方1.5m单人迎面走出",
            topology_desc="门洞宽度0.9m两侧受限",
        )

        # 第 1 轮：仅靠 L1 靠右减速 -> 门洞卡死触发 Freezing_Deadlock -> A4 写入 L2
        deadlock_tel = TelemetrySample(
            v_prev=0.20, v_curr=0.01, dt=0.5, min_human_dist=0.75, zero_vel_duration=4.2
        )
        r1 = self._run_one_cycle(doorway_snap, deadlock_tel)
        self.assertEqual(r1["action"].speed, "SLOW_DOWN")
        self.assertTrue(r1["feedback"].is_anomaly)
        self.assertEqual(r1["feedback"].anomaly_type, "Freezing_Deadlock")
        self.assertEqual(self.system.memory_store.l2_count(), 1)
        self.assertEqual(self.system.cache_store.size(), 0)  # 失败经验绝不入缓存

        # 第 2 轮：Dynamic RAG 捞出 L2 避坑经验 -> 决策进化为 STOP -> 零异常回填缓存
        polite_wait_tel = TelemetrySample(
            v_prev=0.20, v_curr=0.0, dt=0.5, min_human_dist=1.4, zero_vel_duration=3.5
        )
        r2 = self._run_one_cycle(doorway_snap, polite_wait_tel)
        self.assertIsNotNone(r2["l2_lesson"])
        self.assertEqual(r2["action"].speed, "STOP")
        self.assertFalse(r2["feedback"].is_anomaly)
        self.assertEqual(self.system.cache_store.size(), 1)

        # 第 3 轮：形成肌肉记忆 -> 快通道瞬间命中 STOP
        r3 = self._run_one_cycle(doorway_snap, polite_wait_tel)
        self.assertIsNotNone(r3["hit_entry"])
        self.assertEqual(r3["action"].source, "FAST_CACHE")
        self.assertEqual(r3["action"].speed, "STOP")

    # ------------------------------------------------------------------
    # E2E 4: 缓存负反馈淘汰机制（命中旧缓存却触发近距侵入 -> 踢出缓存 + 写 L2）
    # ------------------------------------------------------------------
    def test_e2e_04_bad_cache_eviction_on_proxemics_violation(self) -> None:
        snap = SensorSnapshot("双人拍照", "摄影师在左,被拍者在右,间距3.0m", "摄影师背后空旷")
        smooth_tel = TelemetrySample(0.35, 0.22, 0.5, min_human_dist=1.2, zero_vel_duration=0.0)

        # 先正常写入 1 条缓存
        self._run_one_cycle(snap, smooth_tel)
        self.assertEqual(self.system.cache_store.size(), 1)

        # 下次命中缓存，但实际执行中意外触发个人空间侵入 (min_human_dist = 0.35 < 0.55)
        violation_tel = TelemetrySample(0.35, 0.22, 0.5, min_human_dist=0.35, zero_vel_duration=0.0)
        r_bad = self._run_one_cycle(snap, violation_tel)

        self.assertIsNotNone(r_bad["hit_entry"])
        self.assertTrue(r_bad["feedback"].is_anomaly)
        self.assertEqual(r_bad["feedback"].anomaly_type, "Proxemics_Violation")
        # 验证 A4 已将该失效条目从语义缓存中淘汰，并沉淀了 L2 教训
        self.assertEqual(self.system.cache_store.size(), 0)
        self.assertEqual(self.system.memory_store.l2_count(), 1)

        # 再次查询应自动 Miss，不再复读坏缓存
        _, _, hit_after, _, _ = self.system.a1_router.perceive_and_route(snap)
        self.assertIsNone(hit_after)

    # ------------------------------------------------------------------
    # E2E 5: 边界条件验证（主动 STOP 礼貌等待绝不能误判为冻结死锁）
    # ------------------------------------------------------------------
    def test_e2e_05_intentional_stop_not_misclassified_as_freezing(self) -> None:
        snap_wall = SensorSnapshot("双人拍照", "摄影师在左,被拍者在右,间距2.5m", "摄影师背后受阻(紧贴墙壁)")
        long_wait_tel = TelemetrySample(
            v_prev=0.0, v_curr=0.0, dt=0.5, min_human_dist=1.8, zero_vel_duration=6.0
        )
        res = self._run_one_cycle(snap_wall, long_wait_tel)

        self.assertEqual(res["action"].speed, "STOP")
        self.assertFalse(res["feedback"].is_anomaly)
        self.assertIsNone(res["feedback"].anomaly_type)
        self.assertEqual(self.system.memory_store.l2_count(), 0)

    # ------------------------------------------------------------------
    # E2E 6: 急刹异常监测（减速度 < -0.8 m/s^2 -> 触发 Sudden_Braking 与后台反思）
    # ------------------------------------------------------------------
    def test_e2e_06_sudden_braking_triggers_anomaly_and_reflection(self) -> None:
        snap = SensorSnapshot("十字路口交汇", "右侧2.0m行人横向穿行", "前方通道开阔")
        # 0.25s 内速度从 0.40 骤降到 0.0 -> 加速度 = -1.6 m/s^2 (< -0.8)
        brake_tel = TelemetrySample(
            v_prev=0.40, v_curr=0.0, dt=0.25, min_human_dist=1.0, zero_vel_duration=0.25
        )
        res = self._run_one_cycle(snap, brake_tel)

        self.assertTrue(res["feedback"].is_anomaly)
        self.assertEqual(res["feedback"].anomaly_type, "Sudden_Braking")
        self.assertEqual(self.system.memory_store.l2_count(), 1)
        self.assertEqual(self.system.cache_store.size(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)