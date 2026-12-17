# -*- coding: utf-8 -*-
import unittest

from ros1_nav.attribution import (
    ExecutionWindow,
    detect_anomaly,
    social_compliance_static_corridor,
    summarize_window,
)


class AttributionTests(unittest.TestCase):
    def test_compliance_passes_at_safe_distance(self):
        self.assertEqual(
            social_compliance_static_corridor(min_front_m=0.8, anomaly_type=None),
            "compliant",
        )

    def test_compliance_fails_near(self):
        self.assertEqual(
            social_compliance_static_corridor(min_front_m=0.5, anomaly_type=None),
            "violation",
        )

    def test_safety_override_not_attributable(self):
        window = ExecutionWindow("e", 0, 1, "SLOW_DOWN", 0.0)
        window.sample(mono=0.1, v=0.1, front_min_m=1.0, state="SAFETY_OVERRIDE")
        summary = summarize_window(window, close_reason="intent_switch", now_mono=1.0)
        self.assertFalse(summary["attributable"])
        self.assertEqual(summary["close_reason"], "safety_override")

    def test_clean_window_attributable(self):
        window = ExecutionWindow("e", 0, 2, "SLOW_DOWN", 0.0)
        window.sample(mono=0.1, v=0.08, front_min_m=1.2, state="ACTIVE_INTENT")
        window.sample(mono=0.2, v=0.07, front_min_m=1.1, state="ACTIVE_INTENT")
        summary = summarize_window(window, close_reason="intent_expired_or_clear", now_mono=1.0)
        self.assertTrue(summary["attributable"])
        self.assertTrue(summary["physical_ok"])
        self.assertEqual(summary["social_compliance"], "unknown")
        self.assertIsNone(summary["min_human_dist_m"])
        self.assertEqual(summary["front_distance_proxy"], "compliant")

    def test_empty_window_not_attributable(self):
        window = ExecutionWindow("e", 0, 3, "SLOW_DOWN", 0.0)
        summary = summarize_window(window, close_reason="intent_expired_or_clear", now_mono=0.0)
        self.assertFalse(summary["attributable"])
        self.assertFalse(summary["completed"])

    def test_front_clear_does_not_prove_social_compliance(self):
        window = ExecutionWindow("e", 0, 4, "SLOW_DOWN", 0.0)
        for i in range(50):
            window.sample(mono=0.05 * i, v=0.08, front_min_m=None, state="ACTIVE_INTENT", substate="SLOW_DOWN")
        summary = summarize_window(window, close_reason="intent_expired_or_clear", now_mono=2.5)
        self.assertEqual(summary["social_compliance"], "unknown")
        self.assertTrue(summary["front_clear"])
        self.assertTrue(summary["completed"])

    def test_window_overridden_by_clear_not_completed(self):
        window = ExecutionWindow("e", 0, 5, "SLOW_DOWN", 0.0)
        for i in range(50):
            window.sample(mono=0.05 * i, v=0.2, front_min_m=1.5, state="NORMAL_NAV", substate="")
        summary = summarize_window(window, close_reason="intent_expired_or_clear", now_mono=2.5)
        self.assertFalse(summary["completed"])

    def test_injected_proxemics_threshold(self):
        window = ExecutionWindow("e", 0, 6, "SLOW_DOWN", 0.0)
        window.sample(mono=0.1, v=0.08, front_min_m=1.2, state="ACTIVE_INTENT", substate="SLOW_DOWN")
        summary = summarize_window(window, close_reason="intent_switch", now_mono=1.0, proxemics_m=1.5)
        self.assertEqual(summary["anomaly_type"], "Obstacle_Too_Close")

    def test_independent_sim_geometry_and_partial_data(self):
        window = ExecutionWindow("e", 0, 7, "SLOW_DOWN", 0.0, direction="RIGHT")
        for i in range(61):
            window.sample(mono=i * .05, v=.08, front_min_m=1.0, state="ACTIVE_INTENT",
                          substate="SLOW_DOWN", simulation_geometry={
                              "robot": [i * .05, -.8], "person": [1.5, 0],
                              "subject": None, "heading_yaw": 0.0})
        summary = summarize_window(window, close_reason="intent_expired_or_clear", now_mono=3.1)
        self.assertEqual(summary["social_compliance"], "compliant")
        self.assertEqual(summary["social_judge"], "sim_corridor_geometry_v1")
        self.assertEqual(summary["social_evidence"]["source"], "simulation_ground_truth")
        window.samples[-1]["simulation_geometry"] = None
        summary = summarize_window(window, close_reason="intent_expired_or_clear", now_mono=3.1)
        self.assertEqual(summary["social_compliance"], "unknown")
        self.assertIsNone(summary["min_human_dist_m"])

    def test_proxemics_anomaly(self):
        self.assertEqual(
            detect_anomaly(
                intent="SLOW_DOWN",
                min_front_m=0.4,
                v_prev=0.1,
                v_curr=0.08,
                dt=0.05,
                zero_vel_duration=0.0,
            ),
            "Obstacle_Too_Close",
        )


if __name__ == "__main__":
    unittest.main()
