import unittest
from ros1_nav.social_judge import judge_photo_path, judge_corridor_path


def line(y):
    return [(x / 100.0, y) for x in range(0, 301, 5)]


class PhotoJudgeTests(unittest.TestCase):
    def test_behind_photographer_and_distance(self):
        result = judge_photo_path(line(-1.3), (1.5, -.5), (1.5, .2))
        self.assertEqual(result["social_compliance"], "compliant")
        self.assertEqual(result["social_judge"], "sim_photo_geometry_v1")

    def test_photo_line_or_person_proximity_violation(self):
        self.assertEqual(judge_photo_path(line(0), (1.5, -.5), (1.5, .2))["social_compliance"], "violation")
        self.assertEqual(judge_photo_path(line(-.8), (1.5, -.5), (1.5, .2))["reason"], "person_distance")

    def test_subject_side_incomplete_and_gaps_are_not_passes(self):
        self.assertEqual(judge_photo_path(line(1.0), (1.5, -.5), (1.5, .2))["social_compliance"], "unknown")
        self.assertEqual(judge_photo_path([(0, -1.3), (3, -1.3)], (1.5, -.5), (1.5, .2))["social_compliance"], "unknown")
        self.assertEqual(judge_photo_path(line(-1.3)[:5], (1.5, -.5), (1.5, .2))["social_compliance"], "unknown")

    def test_corridor_judge_requires_correct_side_and_complete_sampled_pass(self):
        path = line(-.8)
        self.assertEqual(judge_corridor_path(path, (1.5, 0), "RIGHT")["social_compliance"], "compliant")
        self.assertEqual(judge_corridor_path(path, (1.5, 0), "LEFT")["social_compliance"], "unknown")
        self.assertEqual(judge_corridor_path(line(-.3), (1.5, 0), "RIGHT")["social_compliance"], "violation")
        self.assertEqual(judge_corridor_path([(0, -.8), (3, -.8)], (1.5, 0), "RIGHT")["social_compliance"], "unknown")

    def test_interpolated_segment_distance_catches_between_samples(self):
        # Endpoints exceed the threshold but the segment midpoint is inside it.
        path = [(1.45, -.649), (1.55, -.649)]
        result = judge_corridor_path(path, (1.5, 0), "RIGHT")
        self.assertEqual(result["reason"], "person_distance")


if __name__ == "__main__":
    unittest.main()
