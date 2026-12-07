# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path

from benchmark_vlm_policy import MockVLM, PolicyConfig, simulate_policy


class VlmPolicyBenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.paths = []
        for name in ("01_photo_open.png", "09_empty_corridor.png", "07_stop_corridor.png"):
            p = root / name
            p.write_bytes(b"\x89PNG\r\n\x1a\n")
            self.paths.append(p)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_warmup_improves_first_accept_vs_naive(self) -> None:
        naive = simulate_policy(
            self.paths,
            PolicyConfig("A_naive", False, 0.0, False, 0.0),
            MockVLM(cold_s=4.5, warm_s=1.0),
            hz=10,
            frames=80,
            gate_s=3.0,
            sleep_real=False,
            hold_frames=20,
        )
        warm = simulate_policy(
            self.paths,
            PolicyConfig("B_warmup", True, 0.0, False, 0.0),
            MockVLM(cold_s=4.5, warm_s=1.0),
            hz=10,
            frames=80,
            gate_s=3.0,
            sleep_real=False,
            hold_frames=20,
        )
        self.assertGreater(naive.discarded_over_gate, 0)
        self.assertEqual(warm.discarded_over_gate, 0)
        self.assertIsNotNone(warm.first_accepted_at_s)
        self.assertIsNotNone(naive.first_accepted_at_s)
        self.assertLess(warm.first_accepted_at_s, naive.first_accepted_at_s)

    def test_combo_makes_fewer_calls_than_naive_warmup(self) -> None:
        warm = simulate_policy(
            self.paths,
            PolicyConfig("B_warmup", True, 0.0, False, 0.0),
            MockVLM(cold_s=4.5, warm_s=1.0),
            hz=10,
            frames=100,
            gate_s=3.0,
            sleep_real=False,
            hold_frames=20,
        )
        combo = simulate_policy(
            self.paths,
            PolicyConfig("E_combo", True, 2.0, True, 2.0),
            MockVLM(cold_s=4.5, warm_s=1.0),
            hz=10,
            frames=100,
            gate_s=3.0,
            sleep_real=False,
            hold_frames=20,
        )
        self.assertLess(combo.decision_calls, warm.decision_calls)
        self.assertGreaterEqual(combo.acceptance_rate, 0.999)


if __name__ == "__main__":
    unittest.main()
