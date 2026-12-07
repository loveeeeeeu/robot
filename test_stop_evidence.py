# -*- coding: utf-8 -*-
import unittest

from ros1_nav.stop_evidence import demote_stop_if_unproven, perception_conflict, refine_clip_stop_label


class StopEvidenceTests(unittest.TestCase):
    def test_demote_stop_without_evidence(self):
        intent, reason, evidence = demote_stop_if_unproven(
            "STOP", person_count=0, clip_top1="狭窄门洞单人"
        )
        self.assertEqual(intent, "SLOW_DOWN")
        self.assertEqual(reason, "perception_conflict")
        self.assertEqual(evidence, [])

    def test_yolo_alone_demotes_to_slow(self):
        intent, reason, evidence = demote_stop_if_unproven(
            "STOP", person_count=1, clip_top1="走廊单人迎面", clip_margin=0.08
        )
        self.assertEqual(intent, "SLOW_DOWN")
        self.assertEqual(reason, "person_without_stop_cue")
        self.assertEqual(evidence, [])

    def test_keep_stop_with_laser_near(self):
        intent, reason, evidence = demote_stop_if_unproven(
            "STOP", person_count=0, clip_top1="空走廊", front_min_m=0.6
        )
        self.assertEqual(intent, "STOP")
        self.assertIn("laser_near", evidence)

    def test_weak_gesture_margin_demotes(self):
        intent, reason, _ = demote_stop_if_unproven(
            "STOP",
            person_count=1,
            clip_top1="行人举手停止",
            clip_margin=0.02,
            cache_gate=None,
        )
        self.assertEqual(intent, "SLOW_DOWN")
        self.assertEqual(reason, "person_without_stop_cue")

    def test_strong_gesture_keeps_stop(self):
        intent, reason, evidence = demote_stop_if_unproven(
            "STOP",
            person_count=1,
            clip_top1="行人举手停止",
            clip_margin=0.08,
            cache_gate=None,
        )
        self.assertEqual(intent, "STOP")
        self.assertIsNone(reason)
        self.assertIn("stop_gesture_with_person", evidence)

    def test_gesture_without_yolo_conflict(self):
        self.assertTrue(perception_conflict(0, "行人举手停止"))
        intent, reason, _ = demote_stop_if_unproven(
            "STOP", person_count=0, clip_top1="行人举手停止", clip_margin=0.1
        )
        self.assertEqual(intent, "SLOW_DOWN")
        self.assertEqual(reason, "perception_conflict")

    def test_non_stop_passthrough(self):
        intent, reason, evidence = demote_stop_if_unproven(
            "SLOW_DOWN", person_count=0, clip_top1="空走廊"
        )
        self.assertEqual(intent, "SLOW_DOWN")
        self.assertIsNone(reason)
        self.assertEqual(evidence, [])

    def test_refine_clip_stop_low_margin(self):
        label, reason = refine_clip_stop_label(
            "行人举手停止", "走廊单人迎面", person_count=1, clip_margin=0.02
        )
        self.assertEqual(label, "走廊单人迎面")
        self.assertEqual(reason, "stop_gesture_low_margin")

    def test_refine_clip_stop_keeps_strong(self):
        label, reason = refine_clip_stop_label(
            "行人举手停止", "走廊单人迎面", person_count=1, clip_margin=0.08
        )
        self.assertEqual(label, "行人举手停止")
        self.assertIsNone(reason)


if __name__ == "__main__":
    unittest.main()
