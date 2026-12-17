import unittest
from types import SimpleNamespace as N

from ros1_nav.reprobe_filter import all_near_returns_match_static, should_suppress_alignment_reprobe
from ros1_nav.vlm_request_policy import VlmRequestPolicy


def fixture(occupied=True):
    data = [0] * 400
    if occupied:
        data[10 * 20 + 15] = 100
    info = N(resolution=.1, width=20, height=20,
             origin=N(position=N(x=0, y=0), orientation=N(x=0, y=0, z=0, w=1)))
    grid = N(info=info, data=data)
    scan = N(ranges=[.5], angle_min=0, angle_increment=.1, range_min=.1, range_max=3)
    return scan, grid


class GoalReprobeTests(unittest.TestCase):
    def test_rotating_residual_command_requires_low_actual_speed_and_known_distant_wall(self):
        args = dict(goal_distance=.054, nav_v=.039, odom_v=.015, turn_rate=.236,
                    near_returns_static=True, front_min=1.06)
        self.assertTrue(should_suppress_alignment_reprobe(**args))
        for change in (dict(front_min=.8), dict(near_returns_static=False), dict(odom_v=.04),
                       dict(goal_distance=.11), dict(nav_v=.05), dict(turn_rate=.12)):
            self.assertFalse(should_suppress_alignment_reprobe(**{**args, **change}))

    def test_final_approach_is_bounded_and_never_hides_unmatched_or_close_hits(self):
        from ros1_nav.reprobe_filter import defer_final_approach
        args = dict(goal_distance=.14, front_min=1.1, nav_v=.12, odom_v=.15, static=True, age=.5)
        self.assertTrue(defer_final_approach(**args))
        for change in (dict(front_min=.89), dict(static=None), dict(static=False), dict(age=1.5),
                       dict(goal_distance=.2), dict(nav_v=-.01), dict(front_min=None)):
            self.assertFalse(defer_final_approach(**{**args, **change}))

    def test_static_map_overlap_and_dynamic_return(self):
        scan, grid = fixture(True)
        self.assertTrue(all_near_returns_match_static(scan, (1, 1, 0), grid, inflation_m=.1))
        _, clear_grid = fixture(False)
        self.assertFalse(all_near_returns_match_static(scan, (1, 1, 0), clear_grid, inflation_m=.1))
        self.assertIsNone(all_near_returns_match_static(scan, (1, 1, 0), None))
        scan.ranges = [float("inf")]
        self.assertIsNone(all_near_returns_match_static(scan, (1, 1, 0), grid))

    def test_goal_alignment_requires_known_wall_and_low_measured_speed(self):
        args = dict(goal_distance=.2, nav_v=.0, odom_v=.0, near_returns_static=True)
        self.assertTrue(should_suppress_alignment_reprobe(**args))
        for change in ({"goal_distance": .4}, {"nav_v": .1}, {"odom_v": .1},
                       {"near_returns_static": False}, {"near_returns_static": None}, {"goal_distance": None}):
            self.assertFalse(should_suppress_alignment_reprobe(**{**args, **change}))

    def test_only_static_alignment_reprobe_is_suppressed(self):
        policy = VlmRequestPolicy(mode="combo", min_interval_s=0, empty_reprobe_s=6)
        policy.note_response(1, adopted=True, person_count=0, clip_top1="狭窄门洞单人",
                             intent="SLOW_DOWN", cache_gate="clip_margin_below_threshold")
        policy.note_launch(1)
        self.assertEqual(policy.should_launch(8, front_min_m=.9, suppress_static_alignment_reprobe=True),
                         (False, "goal_static_wall_alignment"))
        self.assertEqual(policy.should_launch(8, front_min_m=.9, suppress_static_alignment_reprobe=False),
                         (True, "laser_reprobe"))
        self.assertFalse(policy.want_clear_on_skip("goal_static_wall_alignment"))
        policy.note_response(8, adopted=True, person_count=1, clip_top1="走廊单人迎面", intent="STOP")
        self.assertTrue(policy.should_launch(10, front_min_m=.9, suppress_static_alignment_reprobe=True)[0])


if __name__ == "__main__":
    unittest.main()
