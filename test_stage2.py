import json
import base64
import math
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from cognitive_service import ReadOnlyEngine, Service
from ros1_nav.decision_gate import DecisionGate
from ros1_nav.arbiter_core import ArbiterCore


class GateTests(unittest.TestCase):
    def setUp(self):
        self.gate = DecisionGate("episode")
        self.gate.update_clock(10)
        self.req = {"episode_id": "episode", "epoch_id": 0, "request_seq": 1,
                    "frame_sim_ts": 9.9, "frame_id": "990", "sent_mono_ts": 100.0, "pose": [0, 0, 0]}
        self.res = {**{k: self.req[k] for k in ("episode_id", "epoch_id", "request_seq", "frame_sim_ts", "frame_id")},
                    "intent": "CLEAR"}

    def check(self, **kw):
        return self.gate.check(kw.get("req", self.req), kw.get("res", self.res), kw.get("sim", 10.0),
                               kw.get("mono", 101.0), kw.get("pose", [0, 0, 0]))

    def test_identity_future_sequence_and_episode(self):
        self.assertIsNone(self.check())
        self.assertEqual(self.check(res={**self.res, "request_seq": 2}), "response_identity_mismatch")
        self.gate.accept(1)
        self.assertEqual(self.check(), "sequence_stale_or_invalid")
        self.gate.episode_id = "next"
        self.assertEqual(self.check(), "episode_mismatch")

    def test_reset_and_time_domains(self):
        self.assertEqual(self.check(mono=103.1), "mono_age")
        self.assertEqual(self.check(sim=13), "sim_age")
        self.assertTrue(self.gate.update_clock(1))
        self.assertEqual(self.check(), "epoch_mismatch")
        self.assertEqual(self.gate.epoch_id, 1)

    def test_static_context_extends_mono_age_but_keeps_pose_limits(self):
        # 5s > 3s 动态上限，但 <=7s 静态上限且位移未超
        self.assertEqual(self.check(mono=105.0), "mono_age")
        self.assertIsNone(
            self.gate.check(self.req, self.res, 10.0, 105.0, [0, 0, 0], static_context=True)
        )
        # 静态放宽时间也不能突破位移门禁
        self.assertEqual(
            self.gate.check(self.req, self.res, 10.0, 105.0, [0.51, 0, 0], static_context=True),
            "position_age",
        )
        # 超过静态上限仍拒绝
        self.assertEqual(
            self.gate.check(self.req, self.res, 10.0, 108.0, [0, 0, 0], static_context=True),
            "mono_age",
        )

    def test_pose_translation_and_wrapped_rotation(self):
        self.assertEqual(self.check(pose=[0.51, 0, 0]), "position_age")
        self.assertEqual(self.check(pose=[0, 0, math.pi / 3]), "yaw_age")
        req = {**self.req, "pose": [0, 0, math.pi - .01]}
        self.assertIsNone(self.check(req=req, pose=[0, 0, -math.pi + .01]))
        self.assertEqual(self.check(pose=[float("nan"), 0, 0]), "invalid_time_or_pose")

    def test_uncertainty_preserves_stop_and_clear_interrupt(self):
        c = ArbiterCore()
        c.apply_intent("STOP", 3, 0)
        c.hold_for_uncertainty(1)
        c.apply_intent("CLEAR", 3, 2)
        c.hold_for_uncertainty(3)
        self.assertEqual(c.clear_count, 0)
        self.assertEqual(c.hold, "HOLD_STOP")
        c.apply_intent("SLOW_DOWN", 3, 4)
        c.hold_for_uncertainty(5)
        self.assertEqual(c.hold, "CAUTIOUS_SLOW")


class ServerTests(unittest.TestCase):
    def test_read_only_path_sends_gate_warning_and_original_image_to_a2(self):
        engine = ReadOnlyEngine.__new__(ReadOnlyEngine)
        person = {"xyxy": [0, 1, 2, 3], "confidence": .9, "position": "中"}
        snapshot = SimpleNamespace(person_count=1)
        p = SimpleNamespace(snapshot=snapshot, persons=[person], clip_top1_label="空走廊",
                            clip_top2_label="走廊单人迎面", clip_margin=.1, elapsed_ms=12)
        engine.perception = Mock()
        engine.perception_lock = threading.Lock()
        engine.perception.process.return_value = p
        engine.router = Mock()
        engine.router.perceive_and_route.return_value = ("社交活动:空走廊", {"k": 1.0}, None, .8, 1.0)
        engine.router.cache_gate_reason.return_value = "detector_conflict_person_vs_empty"
        engine.a2 = Mock()
        def decide(descriptor, vector, image_path, *, lesson_scene):
            self.assertEqual(lesson_scene, "")
            self.assertIn("detector_conflict_person_vs_empty", descriptor)
            self.assertIn("勿把该标签当作事实", descriptor)
            self.assertEqual(Path(image_path).read_bytes(), b"original image bytes")
            self.assertEqual(vector, {"k": 1.0})
            return (SimpleNamespace(speed="STOP", direction="STRAIGHT", reason="test"), None, None, 5.0)
        engine.a2.decide.side_effect = decide
        engine.model = "test-vl"
        result = engine.decide({"image_b64": base64.b64encode(b"original image bytes").decode("ascii")})
        # 有人但无举手/近障硬证据时，VLM 的 STOP 应被降为 SLOW
        self.assertEqual(result["intent"], "SLOW_DOWN")
        self.assertEqual(result["raw_intent"], "STOP")
        self.assertEqual(result["cache_gate"], "detector_conflict_person_vs_empty")
        engine.a2.decide.assert_called_once()

    def test_busy_returns_without_waiting_and_identity_is_echoed(self):
        with tempfile.TemporaryDirectory() as temp:
            server = Service(("127.0.0.1", 0), "mock", str(Path(temp) / "log.jsonl"))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = "http://127.0.0.1:%s/decide" % server.server_address[1]
            body = {"episode_id": "e", "epoch_id": 0, "request_seq": 1, "frame_sim_ts": 1, "frame_id": "1"}
            def post(item):
                req = urllib.request.Request(url, json.dumps(item).encode(), {"Content-Type": "application/json"})
                return urllib.request.urlopen(req, timeout=3)
            first = threading.Thread(target=lambda: post({**body, "test_fault": {"delay_s": 0.8}}).close())
            first.start()
            deadline = time.monotonic() + 2
            while not server.busy.locked() and time.monotonic() < deadline:
                time.sleep(.01)
            t0 = time.monotonic()
            with self.assertRaises(urllib.error.HTTPError) as err:
                post({**body, "request_seq": 2})
            self.assertEqual(err.exception.code, 429)
            err.exception.close()
            self.assertLess(time.monotonic() - t0, .5)
            observe_url = url.replace("/decide", "/observe")
            observation = {**body, "request_seq": 3, "test_observation": {"person_count": 1}}
            req = urllib.request.Request(observe_url, json.dumps(observation).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1) as response:
                self.assertEqual(json.loads(response.read())["person_count"], 1)
            first.join()
            server.shutdown()
            server.server_close()

    def test_health_reports_warming_until_flag_flips(self):
        with tempfile.TemporaryDirectory() as temp:
            server = Service(("127.0.0.1", 0), "mock", str(Path(temp) / "log.jsonl"), warm=False)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            health = "http://127.0.0.1:%s/health" % server.server_address[1]
            with self.assertRaises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(health, timeout=2)
            self.assertEqual(err.exception.code, 503)
            payload = json.loads(err.exception.read().decode())
            self.assertEqual(payload["status"], "warming")
            err.exception.close()
            server.warm = True
            with urllib.request.urlopen(health, timeout=2) as response:
                ready = json.loads(response.read().decode())
            self.assertEqual(ready["status"], "ready")
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
