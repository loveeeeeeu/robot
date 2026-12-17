import unittest
from ros1_nav.tracking_guard import refresh_allowed, bounded_refresh_ttl


class TrackingGuardTests(unittest.TestCase):
    def setUp(self):
        self.anchor = {"semantic_frame_mono": 10, "last_frame_id": "a", "person_xy": [1, 0],
                       "robot_yaw": 0, "clip_top1": "走廊单人迎面"}
        self.obs = {"frame_mono_ts": 11, "frame_sim_ts": 3, "frame_id": "b", "person_xy": [1.1, 0],
                    "robot_yaw": .1, "clip_top1": "走廊单人迎面", "person_count": 1, "cache_gate": None}

    def test_only_fresh_matching_observation_renews(self):
        self.assertEqual(refresh_allowed(self.anchor, self.obs, 11.2, 3.2), (True, "matched"))
        for changes in ({"frame_id": "a"}, {"person_count": 0}, {"cache_gate": "uncertain"},
                        {"clip_top1": "行人举手停止"}, {"person_xy": [1.3, 0]}, {"robot_yaw": 1}):
            self.assertFalse(refresh_allowed(self.anchor, {**self.obs, **changes}, 11.2, 3.2)[0])
        self.assertFalse(refresh_allowed(self.anchor, self.obs, 17, 3.2)[0])
        self.assertFalse(refresh_allowed(self.anchor, self.obs, 11.2, 5)[0])

    def test_refresh_never_extends_original_semantic_lifetime(self):
        self.assertEqual(bounded_refresh_ttl(10, 12), 2.5)
        self.assertAlmostEqual(bounded_refresh_ttl(10, 15.7), .3)
        self.assertEqual(bounded_refresh_ttl(10, 16), 0)


if __name__ == "__main__":
    unittest.main()
