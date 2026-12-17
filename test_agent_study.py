import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch

import httpx
from adapters import (QwenVLClient,retryable_vlm_error,FaissSemanticCacheStore,
                      LocalTopologyDenseEmbedder,MemoryPersistence,FaissDualLayerMemoryStore)
from ros1_nav.agent_contract import (track_summary,compatible,descriptor_topology,
                                     map_profile,wait_polygon)
from run_agent_study import paired,restore,summary
from ros1_nav.agent_evaluation import door_timing
from social_nav_mvp import SocialAction


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.client=QwenVLClient.__new__(QwenVLClient)
        self.client._request_context=threading.local()
        self.client._client=Mock()
        self.client._timeout_factory=httpx.Timeout
        self.client.max_retries=0
        self.client.strict_vision=True
        self.client.timeout_sec=5
        self.client.select_model=lambda path:("model",None)
        self.create=self.client._client.chat.completions.create
        self.reply=NS(choices=[NS(message=NS(content="OK"))])

    def test_one_transient_retry(self):
        for error in [ConnectionError(),TimeoutError(),httpx.ReadTimeout("read")]:
            self.create.reset_mock()
            self.create.side_effect=[error,self.reply]
            with patch("adapters.time.sleep") as wait,self.client.decision_budget(time.monotonic()+5) as info:
                self.assertEqual(self.client._chat("a","b"),"OK")
                self.assertEqual(info["attempts"],2)
                wait.assert_called_once_with(.5)
                self.assertEqual(self.create.call_count,2)
        self.assertIsNone(self.client._request_context.info)

    def test_exhausted_and_bad_responses(self):
        for code in [400,401,404,429,503,504]:
            error=RuntimeError("HTTP")
            error.status_code=code
            self.assertEqual(retryable_vlm_error(error),code>=500)
        busy=RuntimeError("server_busy")
        busy.status_code=503
        for error in (busy,ValueError("parse")):
            self.create.side_effect=error
            with self.client.decision_budget(time.monotonic()+5) as info,self.assertRaises(RuntimeError):
                self.client._chat("a","b")
            self.assertEqual(info["attempts"],1)
        self.create.side_effect=TimeoutError()
        with self.client.decision_budget(time.monotonic()+.8) as info,self.assertRaises(RuntimeError):
            self.client._chat("a","b")
        self.assertEqual(info["retry"],"insufficient_budget")
        with patch("adapters.time.sleep"),self.client.decision_budget(time.monotonic()+4) as info,self.assertRaises(RuntimeError):
            self.client._chat("a","b")
        self.assertEqual(info["attempts"],2)

    def test_late_second_response_cannot_be_adopted(self):
        self.create.side_effect=[TimeoutError(),self.reply]
        with patch("adapters.time.sleep"),patch("adapters.time.monotonic",side_effect=[0,.4,1,6.2]),self.client.decision_budget(5.5) as info,self.assertRaises(RuntimeError):
            self.client._chat("a","b")
        self.assertEqual(info["attempts"],2)


class MotionTests(unittest.TestCase):
    def test_door_exit_requires_unambiguous_time_order(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"world_trace.csv").write_text("mono,person_x\n7,1.66\n7.05,1.64\n")
            for when,expected in [(6.9,"before_exit"),(7.03,"within_exit_interval"),
                                  (7.1,"after_exit"),(None,"not_adopted")]:
                events=[dict(event="request",mono=4.,request_seq=1)]
                if when is not None:
                    events.append(dict(event="adopted",mono=when,request_seq=1))
                with patch("ros1_nav.agent_evaluation.readlog",return_value=events):
                    self.assertEqual(door_timing(path)["timing_status"],expected)

    def test_map_and_relative_kinematics(self):
        grid=NS(header=NS(frame_id="map"),info=NS(resolution=.05,width=120,height=80,
                origin=NS(position=NS(x=-1,y=-2))))
        grid.data=[100 if abs(j-40)>(10 if i in (58,59) else 23) else 0
                   for j in range(80) for i in range(120)]
        profile=map_profile(grid)
        self.assertEqual(profile["min_width_m"],1.05)
        person=track_summary([2,.1,-.5,0],[0,0,0],profile,1)
        self.assertEqual(person["side_by_side_upper_bound_m_if_y_unchanged"],
                         {"left":.425,"right":.625})
        self.assertTrue(compatible("WAIT_OUTSIDE_DOOR",person))
        self.assertFalse(compatible("KEEP_RIGHT",person))
        self.assertFalse(compatible("KEEP_LEFT",person))
        past=track_summary([1.,.1,-.5,0],[0,0,0],profile,1)
        self.assertTrue(compatible("KEEP_RIGHT",past))
        self.assertFalse(compatible("YIELD_BEHIND",person))
        self.assertIn("approaching",descriptor_topology(person))
        self.assertTrue(all(p[0]<profile["bottleneck_x"] for p in wait_polygon(
            "WAIT_OUTSIDE_DOOR",[2,.1,-.5,0],profile)))
        self.assertFalse(compatible("WAIT_OUTSIDE_DOOR",dict(person,velocity_m_s=[.4,0])))
        with self.assertRaises(ValueError):
            descriptor_topology(dict(person,velocity_m_s=[float("nan"),0]))

    def test_crossing_direction(self):
        p=track_summary([2.,.7,0.,-.5],[0.,0.,0.],dict(topology="intersection",min_width_m=2.4),2)
        self.assertIn("向右",p["motion"])
        self.assertEqual(p["crosses_forward_axis_in_s"],1.4)
        self.assertEqual(p["predicted_xy_1_2_3s"][-1],[2.,-.8])
        self.assertTrue(compatible("YIELD_BEHIND",p))
        self.assertFalse(compatible("WAIT_OUTSIDE_DOOR",p))

    def test_sandbox_restore_and_conditional_plan(self):
        emb=LocalTopologyDenseEmbedder()
        engine=NS(cache=FaissSemanticCacheStore(emb,dim=emb.dim),
                  memory=FaissDualLayerMemoryStore(emb,dim=emb.dim),pending={})
        with TemporaryDirectory() as temp:
            path=Path(temp)/"memory.json"
            desc="社交活动:迎面 | 布局:检测人数1 | 物理拓扑:narrow"
            act=SocialAction("STRAIGHT","STOP",0.,0.,"SLOW_VLM_RAG",maneuver="WAIT_OUTSIDE_DOOR")
            engine.cache.upsert_verified(desc,emb.encode(desc),act)
            engine.memory.add_l2_lesson(desc,"test")
            MemoryPersistence(path).save(engine.cache,engine.memory,metadata={"simulated_execution":True})
            restore(engine,path,True,"no_memory")
            self.assertEqual(engine.cache.size(),0)
            self.assertFalse(engine.memory.export_l2())
            self.assertFalse(engine.writable)
            restore(engine,path,False,"full")
            self.assertEqual(engine.cache.query(emb.encode(desc))[0].action.maneuver,"WAIT_OUTSIDE_DOOR")
            self.assertEqual(engine.memory.export_l2()[0]["status"],"CANDIDATE")

    def test_no_memory_control_is_distinct_from_no_reflection(self):
        rows=list(paired(6))
        self.assertEqual(len(rows),12)
        self.assertTrue(all(r["memory_reset"] for r in rows if r["variant"]=="no_memory"))
        self.assertEqual(sum(r["memory_reset"] for r in rows if r["variant"]=="full"),1)
        block=dict(variant="full",scene="door",cache_hits=0,vlm_calls=1)
        self.assertEqual(len(list(summary([dict(block,memory_mode=m) for m in ["reset","retained"]]))),2)
