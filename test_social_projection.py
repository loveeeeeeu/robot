import math
import unittest
import numpy as np

from ros1_nav.rgbd_projection import person_optical_point
from ros1_nav.social_projection_geometry import single_person_barrier, photo_barrier, static_clearance_behind
from types import SimpleNamespace as N


class SocialProjectionTests(unittest.TestCase):
    def test_right_blocks_left_and_left_blocks_right(self):
        right = single_person_barrier((1, 0), 0, "RIGHT")
        left = single_person_barrier((1, 0), 0, "LEFT")
        self.assertGreater(max(p[1] for p in right), 1)
        self.assertLessEqual(min(p[1] for p in right), -.55)
        self.assertLess(min(p[1] for p in left), -1)
        turned = single_person_barrier((1, 0), math.pi / 2, "RIGHT")
        self.assertLess(min(p[0] for p in turned), 0)
        with self.assertRaises(ValueError):
            single_person_barrier((float("nan"), 0), 0, "RIGHT")

    def test_photo_line_requires_distinct_explicit_roles(self):
        poly = photo_barrier((0, 0), (0, 1))
        self.assertEqual(len(poly), 4)
        self.assertGreater(max(p[1] for p in poly), 1)
        with self.assertRaises(ValueError):
            photo_barrier((0, 0), (0, .1))

    def test_photo_back_clearance_rejects_unknown_map(self):
        info = N(resolution=.1, width=20, height=20,
                 origin=N(position=N(x=0, y=0), orientation=N(x=0, y=0, z=0, w=1)))
        cells = [0] * 400
        cells[2 * 20 + 10] = 100
        grid = N(info=info, data=cells)
        distance = static_clearance_behind((1.05, 1.05), (1.05, 1.55), grid)
        self.assertAlmostEqual(distance, .75, delta=.11)
        cells[7 * 20 + 10] = -1
        self.assertIsNone(static_clearance_behind((1.05, 1.05), (1.05, 1.55), grid))

    def test_depth_patch_rejects_missing_and_mixed_data(self):
        depth = np.full((100, 100), 2.0, dtype=np.float32)
        k = [100, 0, 50, 0, 100, 50, 0, 0, 1]
        p = person_optical_point(depth, [20, 10, 80, 90], k)
        self.assertAlmostEqual(p[2], 2)
        depth[:] = float("nan")
        with self.assertRaises(ValueError):
            person_optical_point(depth, [20, 10, 80, 90], k)
        depth[:] = 2
        depth[:, 50:] = 4
        with self.assertRaises(ValueError):
            person_optical_point(depth, [20, 10, 80, 90], k)


if __name__ == "__main__":
    unittest.main()
