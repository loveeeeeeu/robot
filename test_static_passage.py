import math
from types import SimpleNamespace
import unittest

from ros1_nav.static_passage import fit_cylinders, associate, check_static_track, passed
from ros1_nav.social_projection_geometry import photo_barrier


class StaticPassageTests(unittest.TestCase):
    def test_scan_wrap_and_transform(self):
        ranges = []
        for angle in map(math.radians, range(360)):
            disc = .2**2 - math.sin(angle)**2
            ranges.append(math.cos(angle)-math.sqrt(disc) if disc >= 0 and math.cos(angle) > 0 else math.inf)
        scan = SimpleNamespace(angle_min=0, angle_increment=math.pi/180, ranges=ranges, range_min=.1, range_max=3)
        centers = fit_cylinders(scan, (2., 1., math.pi/2))
        self.assertEqual(len(centers), 1)
        self.assertAlmostEqual(centers[0][0], 2.)
        self.assertAlmostEqual(centers[0][1], 2.)
        scan.ranges = [math.inf]*360
        self.assertEqual(fit_cylinders(scan, (0,0,0)), [])

    def test_missing_ambiguous_or_moved_target(self):
        for centers in ([], [[1,0],[1,.02]], [[1,.1]]):
            with self.assertRaises(ValueError):
                associate(centers, [[1,0]], .08)
        with self.assertRaises(ValueError):
            associate([[1,0]], [[1,0],[1,.02]], .08)

    def test_occlusion_requires_confirmed_near_actor_behind_and_clearance(self):
        anchors = [[1,0],[1,1]]
        self.assertEqual(check_static_track(anchors[:1], anchors, [1,-.8]), "subject_occluded_static_fixture")
        for centers, pos in ((anchors[:1],[1,-.55]), (anchors[:1],[1.6,-.8]), ([],[1,-.8]),
                             (anchors[1:],[1,-.8]), ([[1,0],[1,1.2]],[1,-.8])):
            with self.assertRaises(ValueError):
                check_static_track(centers, anchors, pos)
        self.assertFalse(passed([1.4,-.8], anchors, 0))
        self.assertTrue(passed([1.6,-.8], anchors, 0))
        self.assertFalse(passed([1.6,-.8], [], 0))

    def test_photo_disk_extends_behind_both_people(self):
        p = photo_barrier((1,0),(1,1),personal_radius=.5)
        self.assertLessEqual(len(p),64)
        self.assertAlmostEqual(min(y for x,y in p),-.5)
        self.assertAlmostEqual(max(x for x,y in p),1.5)
