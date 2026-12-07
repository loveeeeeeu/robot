import math
import unittest
from types import SimpleNamespace

from ros1_nav.arbiter_core import ArbiterCore, scan_sectors, sensor_stamp_reason


class ArbiterCoreTests(unittest.TestCase):
    def test_stop_expiry_holds_and_service_loss_latches(self):
        core = ArbiterCore(clear_required=2, service_loss_s=10)
        core.last_v = 0.2
        core.apply_intent("STOP", 1, 0)
        self.assertAlmostEqual(core.tick(0.05, 0.05, 0.2, 0)["v"], 0.175)
        result = core.tick(1.1, 0.05, 0.2, 0)
        self.assertEqual((result["state"], result["substate"]), ("CONSERVATIVE_HOLD", "HOLD_STOP"))
        core.apply_intent("CLEAR", 1, 1.2)
        self.assertEqual(core.hold, "HOLD_STOP")
        core.apply_intent("CLEAR", 1, 1.3)
        self.assertIsNone(core.hold)
        core.apply_intent("STOP", 1, 2)
        self.assertEqual(core.tick(13.1, 0.05, 0, 0)["substate"], "ABORT_SERVICE_LOST")
        self.assertFalse(core.apply_intent("CLEAR", 1, 14))

    def test_slow_scales_both_components_and_handles_rotation(self):
        core = ArbiterCore(linear_accel=100, angular_accel=100)
        core.apply_intent("SLOW_DOWN", 1, 0)
        result = core.tick(0.05, 0.05, 0.2, 0.5)
        self.assertAlmostEqual(result["v"], 0.08)
        self.assertAlmostEqual(result["w"], 0.2)
        result = core.tick(0.1, 0.05, 0, 1.0)
        self.assertAlmostEqual(result["w"], 0.35)
        self.assertEqual(core.tick(1.1, 0.05, 0.2, 0.5)["substate"], "CAUTIOUS_SLOW")

    def test_safety_override_immediately_zeros(self):
        core = ArbiterCore()
        core.last_v, core.last_w = 0.2, 0.5
        out = core.tick(1, 0.05, 0.2, 0.5, "scan_stale")
        self.assertEqual((out["state"], out["v"], out["w"]), ("SAFETY_OVERRIDE", 0, 0))

    def test_invalid_and_infinite_scan_cannot_imply_clear(self):
        scan = SimpleNamespace(ranges=[float("inf"), float("nan"), 0.01], angle_min=-0.2,
                               angle_increment=0.2, range_min=0.1, range_max=3.5)
        out = scan_sectors(scan)
        self.assertIsNone(out["front_min"])
        self.assertEqual(out["front_coverage"], 0)
        self.assertEqual(out["all_coverage"], 0)
        scan.ranges = [1.0, float("inf"), 0.01]
        out = scan_sectors(scan)
        self.assertAlmostEqual(out["front_min"], 1.0)
        self.assertTrue(math.isfinite(out["front_min"]))

    def test_sensor_header_freshness_uses_only_simulation_clock(self):
        self.assertIsNone(sensor_stamp_reason(10.0, 9.5, 0.8))
        self.assertEqual(sensor_stamp_reason(10.0, 9.0, 0.8), "stale")
        self.assertEqual(sensor_stamp_reason(10.0, 10.3, 0.8), "future")
        self.assertEqual(sensor_stamp_reason(0.0, 0.0, 0.8), "invalid")
        self.assertEqual(sensor_stamp_reason(10.0, float("nan"), 0.8), "invalid")


if __name__ == "__main__":
    unittest.main()
