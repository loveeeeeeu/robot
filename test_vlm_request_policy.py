# -*- coding: utf-8 -*-
import unittest

from ros1_nav.vlm_request_policy import VlmRequestPolicy


class VlmRequestPolicyTests(unittest.TestCase):
    def test_expired_projection_reprobes_even_after_untrusted_empty(self):
        p = VlmRequestPolicy(mode="combo", min_interval_s=2.0, skip_untrusted_empty_reprobe=True)
        p.note_launch(1.0)
        p.note_response(2.0, adopted=True, person_count=0, clip_top1="空走廊",
                        intent="SLOW_DOWN", cache_gate="clip_margin_below_threshold")
        self.assertEqual(p.should_launch(2.5, projection_refresh_required=True), (False, "min_interval"))
        self.assertEqual(p.should_launch(3.1, projection_refresh_required=True), (True, "projection_refresh"))
    def test_naive_always_launches(self):
        p = VlmRequestPolicy(mode="naive")
        ok, reason = p.should_launch(10.0)
        self.assertTrue(ok)
        self.assertEqual(reason, "naive_always")

    def test_less_respects_min_interval(self):
        p = VlmRequestPolicy(mode="less", min_interval_s=2.0)
        p.warmup_done = True
        p.note_launch(1.0)
        ok, reason = p.should_launch(2.5)
        self.assertFalse(ok)
        self.assertEqual(reason, "min_interval")
        ok, _ = p.should_launch(3.1)
        self.assertTrue(ok)

    def test_targeted_skips_empty_corridor(self):
        p = VlmRequestPolicy(mode="targeted")
        p.note_response(1.0, adopted=True, person_count=0, clip_top1="空走廊", intent="CLEAR")
        ok, reason = p.should_launch(2.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "no_social_need")

    def test_targeted_launches_when_persons(self):
        p = VlmRequestPolicy(mode="targeted")
        p.note_response(1.0, adopted=True, person_count=1, clip_top1="双人拍照", intent="SLOW_DOWN")
        ok, _ = p.should_launch(5.0)
        self.assertTrue(ok)

    def test_combo_reuses_fresh_slow_not_stop(self):
        p = VlmRequestPolicy(mode="combo", min_interval_s=0.0, reuse_fresh_s=2.0, reuse_stop=False)
        p.note_response(1.0, adopted=True, person_count=1, clip_top1="双人拍照", intent="SLOW_DOWN")
        ok, reason = p.should_launch(2.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "reuse_fresh")
        p2 = VlmRequestPolicy(mode="combo", min_interval_s=0.0, reuse_fresh_s=2.0, reuse_stop=False)
        p2.note_response(1.0, adopted=True, person_count=1, clip_top1="双人拍照", intent="STOP")
        ok, reason = p2.should_launch(2.0)
        self.assertTrue(ok)
        self.assertEqual(reason, "policy_ok")

    def test_combo_can_reuse_stop_when_enabled(self):
        p = VlmRequestPolicy(mode="combo", min_interval_s=0.0, reuse_fresh_s=2.0, reuse_stop=True)
        p.note_response(1.0, adopted=True, person_count=1, clip_top1="双人拍照", intent="STOP")
        ok, reason = p.should_launch(2.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "reuse_fresh")

    def test_strict_social_skips_clip_without_yolo(self):
        p = VlmRequestPolicy(mode="combo", min_interval_s=0.0, strict_social_need=True, empty_reprobe_s=6.0)
        p.note_response(1.0, adopted=True, person_count=0, clip_top1="狭窄门洞单人", intent="SLOW_DOWN")
        p.note_launch(1.0)
        ok, reason = p.should_launch(5.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "no_social_need")
        self.assertTrue(p.want_clear_on_skip(reason))

    def test_empty_reprobe_after_interval(self):
        p = VlmRequestPolicy(mode="combo", min_interval_s=2.0, strict_social_need=True, empty_reprobe_s=6.0)
        p.note_response(1.0, adopted=True, person_count=0, clip_top1="狭窄门洞单人", intent="SLOW_DOWN")
        p.note_launch(1.0)
        ok, reason = p.should_launch(2.5)
        self.assertFalse(ok)
        self.assertEqual(reason, "min_interval")
        ok, reason = p.should_launch(4.0)
        self.assertFalse(ok)
        self.assertEqual(reason, "no_social_need")
        ok, reason = p.should_launch(7.5)
        self.assertTrue(ok)
        self.assertEqual(reason, "empty_reprobe")

    def test_untrusted_empty_frame_skips_timed_reprobe(self):
        p = VlmRequestPolicy(mode="combo", min_interval_s=2.0, strict_social_need=True, empty_reprobe_s=6.0)
        p.note_response(1.0, adopted=True, person_count=0, clip_top1="狭窄门洞单人", intent="SLOW_DOWN",
                        cache_gate="clip_margin_below_threshold")
        p.note_launch(1.0)
        ok, reason = p.should_launch(7.5, front_min_m=2.5)
        self.assertFalse(ok)
        self.assertEqual(reason, "no_social_need_untrusted")
        self.assertTrue(p.want_clear_on_skip(reason))
        ok, reason = p.should_launch(7.5, front_min_m=None)
        self.assertFalse(ok)

    def test_untrusted_empty_frame_laser_reprobe(self):
        p = VlmRequestPolicy(mode="combo", min_interval_s=2.0, strict_social_need=True, empty_reprobe_s=6.0)
        p.note_response(1.0, adopted=True, person_count=0, clip_top1="狭窄门洞单人", intent="SLOW_DOWN",
                        cache_gate="clip_margin_below_threshold")
        p.note_launch(1.0)
        ok, reason = p.should_launch(4.0, front_min_m=0.9)
        self.assertFalse(ok)
        ok, reason = p.should_launch(7.5, front_min_m=0.9)
        self.assertTrue(ok)
        self.assertEqual(reason, "laser_reprobe")

    def test_skip_can_be_disabled(self):
        p = VlmRequestPolicy(mode="combo", min_interval_s=2.0, empty_reprobe_s=6.0,
                             skip_untrusted_empty_reprobe=False)
        p.note_response(1.0, adopted=True, person_count=0, clip_top1="狭窄门洞单人", intent="SLOW_DOWN",
                        cache_gate="clip_margin_below_threshold")
        p.note_launch(1.0)
        ok, reason = p.should_launch(7.5, front_min_m=2.5)
        self.assertEqual(reason, "empty_reprobe")

    def test_preemptive_slow_on_launch_or_persons(self):
        p = VlmRequestPolicy(mode="combo")
        self.assertTrue(p.want_preemptive_slow(True))
        self.assertFalse(p.want_preemptive_slow(False))
        p.last_person_count = 2
        self.assertTrue(p.want_preemptive_slow(False))

    def test_reset_episode_clears_warmup(self):
        p = VlmRequestPolicy(mode="combo")
        p.note_response(1.0, adopted=True, person_count=0, clip_top1="空走廊", intent="CLEAR")
        self.assertTrue(p.warmup_done)
        p.reset_episode()
        self.assertFalse(p.warmup_done)
        self.assertIsNone(p.last_person_count)

    def test_busy_retries_only_once_and_does_not_refresh_liveness(self):
        p = VlmRequestPolicy()
        p.note_launch(1)
        p.note_busy(1.1, "projection_refresh")
        self.assertEqual(p.should_launch(1.4), (False, "busy_backoff"))
        self.assertEqual(p.should_launch(1.6), (True, "busy_retry"))
        p.note_launch(1.6)
        p.note_busy(1.7, "busy_retry")
        self.assertEqual(p.should_launch(2.2), (False, "min_interval"))
        self.assertIsNone(p.last_accept_mono)
        p.note_busy(3, "bootstrap")
        p.reset_episode()
        self.assertIsNone(p.busy_retry_at)


if __name__ == "__main__":
    unittest.main()
