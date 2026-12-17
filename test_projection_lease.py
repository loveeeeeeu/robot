import unittest
from ros1_nav.projection_lease import ProjectionLease, projection_hold


class ProjectionLeaseTests(unittest.TestCase):
    def setUp(self):
        self.lease = ProjectionLease()
        self.identity = {"episode_id": "ep", "epoch_id": 0, "request_seq": 1}
        self.event = {**self.identity, "event": "projected", "direction": "RIGHT", "geometry_source": "rgbd"}

    def test_unconfirmed_and_expired_hold_until_fresh_confirmation(self):
        self.lease.begin(self.identity, "RIGHT", "rgbd", 10, 2.5)
        self.assertTrue(projection_hold(self.lease.snapshot(), 10))
        self.assertTrue(self.lease.confirm(self.event))
        self.assertTrue(projection_hold(self.lease.snapshot(), 10.1))
        self.assertTrue(self.lease.confirm_layer("ep:0", 1, "map"))
        self.assertTrue(projection_hold(self.lease.snapshot(), 10.2))
        self.assertTrue(self.lease.confirm_layer("ep:0", 1, "odom"))
        self.assertFalse(projection_hold(self.lease.snapshot(), 12.49))
        self.assertTrue(projection_hold(self.lease.snapshot(), 12.5))
        self.lease.begin({**self.identity, "request_seq": 2}, "RIGHT", "rgbd", 14, 2.5)
        self.assertFalse(self.lease.confirm(self.event))
        self.assertTrue(projection_hold(self.lease.snapshot(), 14))
        self.assertTrue(self.lease.confirm({**self.event, "request_seq": 2}))
        self.assertFalse(self.lease.confirm_layer("ep:0", 1, "map"))
        self.lease.confirm_layer("ep:0", 2, "map")
        self.lease.confirm_layer("ep:0", 2, "odom")
        self.assertFalse(projection_hold(self.lease.snapshot(), 14.1))

    def test_reset_and_only_explicit_clear_release(self):
        self.lease.begin(self.identity, "RIGHT", "rgbd", 10, 2.5)
        self.lease.confirm(self.event)
        self.lease.invalidate()
        self.assertTrue(projection_hold(self.lease.snapshot(), 11))
        self.assertFalse(self.lease.confirm(self.event))
        self.lease.clear()
        self.assertFalse(projection_hold(self.lease.snapshot(), 20))

    def test_late_or_cross_episode_receipt_cannot_revive_zone(self):
        self.lease.begin(self.identity, "RIGHT", "rgbd", 10, 2.5)
        self.assertFalse(self.lease.confirm_layer("other:0", 1, "map"))
        self.assertFalse(self.lease.confirm_layer("ep:1", 1, "odom"))
        self.lease.confirm_layer("ep:0", 1, "map")
        self.lease.confirm_layer("ep:0", 1, "odom")
        self.assertTrue(self.lease.confirm(self.event))
        # Delivery after the source lease expired never grants fresh time.
        self.assertTrue(projection_hold(self.lease.snapshot(), 13))

    def test_refresh_preserves_only_unexpired_confirmed_lease(self):
        self.lease.begin(self.identity, "RIGHT", "rgbd", 10, 2.5)
        self.lease.confirm(self.event)
        self.lease.confirm_layer("ep:0", 1, "map")
        self.lease.confirm_layer("ep:0", 1, "odom")
        self.lease.begin({**self.identity, "request_seq": 2}, "RIGHT", "rgbd", 11, 2.5, preserve_valid=True)
        self.assertFalse(projection_hold(self.lease.snapshot(), 12.49))
        self.assertTrue(projection_hold(self.lease.snapshot(), 12.5))


if __name__ == "__main__":
    unittest.main()
