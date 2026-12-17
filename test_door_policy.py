"""Deterministic tests only. No simulated outcome is appended to the paired study."""
import base64
import importlib.util
from pathlib import Path
import sys
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch

from adapters import FaissDualLayerMemoryStore,FaissSemanticCacheStore,LocalTopologyDenseEmbedder
from cognitive_service import ReadOnlyEngine
from ros1_nav.door_policy import (WAIT,actions,conflict_window,late_stop_execution,
                                   pending_cap,resolve,trusted)
from ros1_nav.agent_contract import track_summary
from ros1_nav import agent_contract,door_policy,door_recovery
from ros1_nav.arbiter_core import ArbiterCore
from ros1_nav.projection_lease import ProjectionLease
from social_nav_mvp import (AsyncReflectionAgent,PerceptionRouterAgent,
                            SensorSnapshot,SocialDecisionAgent)


def observed_track():
    profile=dict(min_width_m=1.05,topology="narrow",bottleneck_x=1.95)
    t=track_summary([4.25,0,-.4,0],[.55,0,0],profile,1)
    t.update(conflict_window(1.95,.55,.22,4.25,-.4),visual_hits=3,scan_hits=6,
             scan_age_s=.05,visual_age_s=.25)
    t["allowed_actions"]=actions(t)
    return t


def load_action():
    spec=importlib.util.spec_from_file_location("isolated_worker",
        Path(__file__).parent/"ros1_nav"/"tracked_action.py")
    module=importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules,{"rospy":Mock(),"std_msgs.msg":NS(String=str),
                                 "agent_contract":agent_contract,"door_policy":door_policy,
                                 "door_recovery":door_recovery}):
        spec.loader.exec_module(module)
    return module.TrackedAction


class Scheduling(unittest.TestCase):
    def test_only_the_initial_pending_projection_can_move(self):
        w=NS(core=ArbiterCore(),projection_lease=ProjectionLease(),
             data={"odom":object()},pose=lambda msg:(.51,0,0))
        w.projection_lease.required=True
        p=NS(w=w,layout="door",motion=False,reviewing=False,
             track=NS(hits=6,visual_t=2.9),latest=(10,[4.,0,-.4,0],3.,2.95),track_id=1)
        a=load_action()(p)
        a.conflict=True
        a.requested_track=1
        a.profile={"bottleneck_x":1.95,"topology":"narrow"}
        self.assertGreater(a.approach(10.05),0)
        self.assertEqual(a.approach(10.5),0)
        with patch.object(w.projection_lease,"deadline",9.):
            self.assertEqual(a.approach(10.05),0)
        with patch.object(w.projection_lease,"pending",("old",)):
            self.assertEqual(a.approach(10.05),0)
        with patch.dict(w.data,{"social_hold":{"reason":"wall"}}):
            self.assertEqual(a.approach(10.05),0)
        with patch.object(p,"track_id",2):
            self.assertEqual(a.approach(10.05),0)
        with patch.object(a,"conflict",False):
            self.assertEqual(a.approach(10.05),0)
        w.core.apply_intent("STOP",1.,10.)
        self.assertEqual(a.approach(10.05),0)
        w.core.tick(11.1,.05,.22,0)
        p.latest=(11.1,[4.,0,-.4,0],3.,2.95)
        self.assertEqual(a.approach(11.12),0)

    def test_overlap_is_not_urgency(self):
        future=conflict_window(2.64,0,0,7.44,-.4)
        self.assertTrue(future["doorway_conflict"])
        self.assertEqual(future["robot_eta_s"],12)
        self.assertEqual(future["phase"],"observe")
        for d,phase in [(1.32,"request"),(.7,"slow"),(.35,"protect")]:
            self.assertEqual(conflict_window(d,0,0,3*d,-.44)["phase"],phase)

    def test_no_conflict_or_receding(self):
        for human,vx in [(2.18,-.4),(4,.5),(4,0)]:
            self.assertFalse(conflict_window(1.95,.1,0,human,vx)["doorway_conflict"])
        with self.assertRaises(ValueError):
            conflict_window(1.95,0,0,4,float("nan"))

    def test_no_motion_beyond_staging_line_or_with_lost_track(self):
        self.assertEqual(pending_cap(1.7,False,False,True),.22)
        self.assertGreater(pending_cap(1.35,True,True,True),0.)
        self.assertLess(pending_cap(1.21,True,True,True),pending_cap(1.35,True,True,True))
        self.assertEqual(pending_cap(1.11,True,True,True),0)
        self.assertEqual(pending_cap(1.5,False,True,True),0)
        self.assertEqual(pending_cap(1.5,True,True,False),0)

    def test_evidence_chain_and_intervention(self):
        t=observed_track()
        self.assertTrue(trusted(t))
        for k,v in dict(visual_hits=1,scan_hits=2,scan_age_s=.5,visual_age_s=1,
                        doorway_conflict=False,human_interval_s=[11,12],min_width_m=1.4,
                        velocity_m_s=[.4,0],allowed_actions=[WAIT,"KEEP_RIGHT"]).items():
            self.assertFalse(trusted(dict(t,**{k:v})),k)
        self.assertEqual(resolve(WAIT,actions(t)),(WAIT,None))
        self.assertEqual(resolve("KEEP_RIGHT",actions(t)),(WAIT,"infeasible_proposal"))
        self.assertEqual(resolve("HOLD",actions(t)),(WAIT,"model_abstained"))
        with self.assertRaises(ValueError):
            resolve("KEEP_RIGHT",[])
        allowed=actions(t)
        self.assertEqual(late_stop_execution(WAIT,allowed,"STOP"),(WAIT,None))
        self.assertEqual(late_stop_execution("YIELD_BEHIND",allowed,"SLOW_DOWN"),
                         (WAIT,"infeasible_proposal"))
        self.assertEqual(late_stop_execution("KEEP_RIGHT",allowed,"SLOW_DOWN"),
                         (WAIT,"infeasible_proposal"))
        self.assertIsNone(late_stop_execution(WAIT,allowed,"SLOW_DOWN"))


class InjectedDecision(unittest.TestCase):
    """Exercise A4 queue and conditional cache using fake model and fake local verdicts."""
    def setUp(self):
        e=self.engine=ReadOnlyEngine.__new__(ReadOnlyEngine)
        emb=LocalTopologyDenseEmbedder()
        e.cache=FaissSemanticCacheStore(emb,dim=emb.dim,require_same_activity=True)
        e.memory=FaissDualLayerMemoryStore(emb,dim=emb.dim)
        e.router=PerceptionRouterAgent(emb,e.cache,min_clip_margin=.02)
        self.client=Mock(last_photo_roles={})
        self.client.reflect_on_anomaly.return_value="门外等候 [推荐动作:STRAIGHT/STOP]"
        e.a2=SocialDecisionAgent(e.memory,self.client)
        e.a4=AsyncReflectionAgent(e.cache,e.memory,self.client)
        self.addCleanup(e.a4.shutdown)
        e.perception=Mock()
        e.model="unit_test"
        e.cache_enabled=e.lessons_enabled=e.door_study=e.writable=True
        e.pending={}
        e.persistence=None
        e.perception_lock=threading.Lock()
        e.pending_lock=threading.Lock()

    def decide(self,i,action,label="狭窄门洞单人",track=None):
        e=self.engine
        e.perception.process.return_value=NS(clip_top1_label=label,clip_top2_label="行人交谈",
              clip_margin=.001,elapsed_ms=1.,persons=[dict(confidence=.93,xyxy=[40,40,100,180])],
              snapshot=SensorSnapshot(label,"临时框","未知",clip_margin=.001,person_count=1))
        self.client.last_used_l2=i==2
        self.client.last_maneuver=action
        self.client.decide_social_action.return_value=("RIGHT","SLOW_DOWN","test") if action=="KEEP_RIGHT" else ("STRAIGHT","STOP","test")
        return e._decide(dict(image_b64=base64.b64encode(b"test"),episode_id=str(i),epoch_id=0,
                              request_seq=1,track=track or observed_track()))

    def submit(self,i,proposed,override):
        record=dict(episode_id=str(i),epoch_id=0,request_seq=1,proposed_action=proposed,
                    maneuver=WAIT,executed_action=WAIT,override_reason=override,anomaly=None,
                    attributable=True,physical_ok=True,execution_issue=None,
                    social_compliant=True,policy_executed=not override)
        with patch("ros1_nav.agent_evaluation.evaluate",return_value=record):
            result=self.engine.ingest_episode(None,"door",record)
        self.engine.a4.wait_until_idle()
        self.assertFalse(self.engine.a4.errors)
        return result

    def test_only_prompt_is_unmasked(self):
        self.engine.pre_mask=False
        first=self.decide(1,"KEEP_RIGHT")
        prompt=str(self.client.decide_social_action.call_args)
        self.assertNotIn("allowed_actions",prompt)
        self.assertNotIn("insufficient_space",prompt)
        self.assertIn("side_by_side_upper_bound",prompt)
        self.assertIn("KEEP_RIGHT",first["prompt_actions"])
        self.assertEqual(first["track"]["allowed_actions"],[WAIT,"HOLD"])
        self.assertTrue(self.submit(1,"KEEP_RIGHT","infeasible_proposal")["proposal_attributable"])

    def test_proposal_is_distinct_from_physical_failure(self):
        first=self.decide(1,"KEEP_RIGHT")
        result=self.submit(1,"KEEP_RIGHT","infeasible_proposal")
        self.assertIsNone(result["physical_ok"])
        self.assertFalse(result["attributable"])
        self.assertTrue(result["proposal_attributable"])
        self.assertEqual(self.engine.cache.size(),0)
        self.assertEqual(self.engine.memory.export_l2()[0]["status"],"CANDIDATE")
        second=self.decide(2,WAIT,"走廊单人迎面")
        self.assertEqual(first["descriptor"],second["descriptor"])
        self.assertTrue(second["l2_trial_applied"])
        self.assertEqual(self.submit(2,WAIT,None)["l2_trial"],"promoted")
        self.assertEqual(self.engine.memory.export_l2()[0]["status"],"VERIFIED")
        hit=self.decide(3,WAIT)
        self.assertEqual((hit["source"],hit["maneuver"],hit["intent"]),("cache",WAIT,"STOP"))
        self.assertEqual(self.client.decide_social_action.call_count,2)
        for i,(label,track) in enumerate([("空走廊",observed_track()),
                ("行人举手停止",observed_track()),("狭窄门洞单人",dict(observed_track(),visual_hits=1))],4):
            self.assertNotEqual(self.decide(i,WAIT,label,track)["source"],"cache")

    def test_abstention_never_learns(self):
        self.decide(1,"HOLD")
        result=self.submit(1,"HOLD","model_abstained")
        self.assertFalse(result["a4_queued"])
        self.assertEqual(self.engine.cache.size(),0)
        self.assertFalse(self.engine.memory.export_l2())

    def test_infeasible_lesson_is_pinned_to_executed_wait(self):
        self.client.reflect_on_anomaly.return_value="下次继续身后通过"
        self.decide(1,"YIELD_BEHIND")
        self.submit(1,"YIELD_BEHIND","infeasible_proposal")
        lesson=self.engine.memory.export_l2()[0]["content"]
        self.assertIn("[推荐动作:STRAIGHT/STOP]",lesson)
        self.assertIn("降级为WAIT_OUTSIDE_DOOR",
                      self.client.reflect_on_anomaly.call_args.kwargs["anomaly_type"])


class DoorRecovery(unittest.TestCase):
    def simulate(self,blocker):
        twist=NS(linear=NS(x=0),angular=NS(z=0))
        w=NS(core=ArbiterCore(),projection_lease=ProjectionLease(),record=Mock(),
             gate=NS(epoch_id=0),data={"odom":NS(twist=NS(twist=twist))})
        w.projection_lease.required=True
        p=NS(w=w,layout="door",motion=False,reviewing=False,epoch=0,track_id=1,
             track=NS(hits=6,visual_hits=3,visual_t=1.),done=False,empty_frame=None)
        a=load_action()(p)
        a.conflict=True
        a.profile={"bottleneck_x":1.95,"topology":"narrow"}
        pose=(.8,0,0)
        p.track.t=1.
        p.laser=(1.,True,False)
        a.active(pose,[4.,0,-.4,0],1.,11.)
        if blocker=="gesture":
            w.data["pilot_abort"]="gesture_or_multiple"
        if blocker=="hold":
            w.core.hold="HOLD_STOP"
        if blocker=="stop":
            w.core.apply_intent("STOP",5,10.)
        if blocker=="wall":
            w.data["social_hold"]=True
        if blocker=="new_track":
            p.track_id=2
        if blocker=="reset":
            w.gate.epoch_id=1
        if blocker=="expired":
            w.projection_lease.deadline=10.
        for t in [3.,3.2,3.4,3.6]:
            p.track.t=t
            p.laser=(t,blocker!="second",blocker!="obstacle")
            p.empty_frame=(t,10+t-(1 if blocker=="old_image" else 0))
            a.active(pose,[.2,.9,.4 if blocker=="returning" else -.4,0],t,t+10)
        return p

    def test_no_release_on_protected_stop_stale_evidence_or_new_target(self):
        for blocker in ("gesture","hold","stop","wall","new_track","reset","expired",
                        "second","obstacle","old_image","returning"):
            p=self.simulate(blocker)
            self.assertFalse(p.done,blocker)
            self.assertTrue(p.w.projection_lease.required)

    def test_release_never_claims_adoption(self):
        p=self.simulate(None)
        self.assertTrue(p.done)
        self.assertFalse(p.w.projection_lease.required)
        event=p.w.record.call_args
        self.assertEqual(event.args,("pilot_passed",))
        self.assertNotIn("decision_seq",event.kwargs)
        self.assertEqual(event.kwargs["release_reason"],"conflict_cleared_without_vlm")

    def test_distinct_returns_never_merged_by_proximity(self):
        kf=[1.34,.58,-.41,.66]
        jamb=(1.934,.588)
        points=[(1.34,.59),jamb]
        self.assertTrue(door_recovery.single_support(points,kf,1.95))
        self.assertFalse(door_recovery.single_support(points+[(1.0,.58)],kf,1.95))
        boxes=[(1.34,.58),(1.,.58)]
        for unique,kind in [(True,"duplicate"),(False,"independent")]:
            self.assertEqual(door_recovery.edge_evidence(boxes,kf,unique)[0],kind)
        self.assertEqual(door_recovery.edge_evidence([boxes[0],None],kf,True)[0],"uncertain")

    def test_three_fresh_independent_frames(self):
        review=door_recovery.EdgeReview()
        def tick(t,stationary=True,edge=True):
            return review.check(t,1,stationary,2,edge,"independent",[1,.5],False)
        self.assertIsNone(tick(1,stationary=False))
        self.assertIsNone(tick(1,edge=False))
        self.assertEqual([tick(t) for t in (1,1,1.4,1.8)],["wait","wait","wait","abort"])

    def test_edge_requires_two_confirmations(self):
        r=door_recovery.EdgeReview()
        self.assertEqual(r.check(1,1,True,2,True,"uncertain",None,False),"wait")
        for t,confirmed in [(1.4,True),(1.8,False),(2.2,True)]:
            self.assertEqual(r.check(t,1,True,0,True,"uncertain",None,confirmed),"wait")
        self.assertEqual(r.check(2.6,1,True,0,True,"uncertain",None,True),"normal")
        self.assertFalse(r.pending)

    def test_single_edge_depth_jump_is_quarantined(self):
        # Diagnostic ep06: a clipped single box was projected onto the jamb.
        from ros1_nav import dynamic_track
        spec=importlib.util.spec_from_file_location("isolated_pilot",
            Path(__file__).parent/"ros1_nav"/"dynamic_pilot.py")
        module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{"rospy":Mock(),"std_msgs.msg":NS(String=str),
                "tf.transformations":Mock(),"dynamic_track":dynamic_track,"door_recovery":door_recovery}):
            spec.loader.exec_module(module)
        pose=(.598,-.028,-.067)
        worker=NS(record=Mock(),pose=lambda _:pose,gate=NS(epoch_id=0))
        p=module.Pilot(worker,False)
        p.track.hits=42
        p.laser=(11.994,True,True)
        p.latest=(1.,[1.097,.938,-.406,.605],12.227,11.994)
        self.assertEqual(p.review_door(dict(frame_sim_ts=11.801),[{}],[],[1.839,.875],
                                       True,False,1.,object()),"wait")
        self.assertTrue(p.reviewing)
        self.assertEqual(worker.record.call_args.kwargs["evidence"],"depth_conflict")
        for t,expected in [(12.2,"wait"),(12.6,"normal")]:
            p.laser=(t,True,True)
            p.latest=(2.,[.95,.95,-.4,0],t,t)
            self.assertEqual(p.review_door(dict(frame_sim_ts=t),[],[],None,True,True,
                                           2.,object()),expected)
        self.assertFalse(p.reviewing)

    def test_weak_gesture_can_defer_at_most_once(self):
        pose=(.55,0.,0.)
        w=NS(data={"odom":NS(twist=NS(twist=NS(linear=NS(x=.22))))},
             pose=lambda _:pose,record=Mock(),seq=3)
        p=NS(w=w,layout="door",reviewing=False,track_id=1,track=NS(hits=8,t=3.9,visual_t=3.8,
             visual_hits=3),latest=(10,[4.35,0,-.4,0],4.,3.9))
        a=load_action()(p)
        a.conflict=a.weak_stop=True
        a.probe=False
        a.profile={"bottleneck_x":1.95,"topology":"narrow","min_width_m":1.05}
        a.image=({"frame_sim_ts":3.8},9.9)
        with patch("time.monotonic",return_value=10.):
            self.assertIsNone(a.prepare())
            self.assertIsNone(a.prepare())
        with patch("time.monotonic",return_value=10.51):
            self.assertEqual(a.prepare()["track"]["allowed_actions"],[WAIT,"HOLD"])
        self.assertEqual(w.record.call_count,1)

    def test_recovery_requires_continuity(self):
        c=door_recovery.ClearWindow()
        for t in (1,1.2,1.4,1.6):
            self.assertFalse(c.update(t,1,True))
        self.assertFalse(c.update(1.8,1.7,False))
        for t in (2,2.2,2.8,3,3.2):
            self.assertFalse(c.update(t,t,True))
        self.assertTrue(c.update(3.4,3.4,True))

    def test_missing_ranges_or_obstacle_block_release(self):
        import math
        scan=NS(angle_min=0,angle_increment=math.pi/180,range_min=.1,range_max=6,ranges=[3.]*360)
        def ok():
            return door_recovery.lane_clear(scan,(.6,0,0),1.95)
        self.assertTrue(ok())
        scan.ranges[0]=.8
        self.assertFalse(ok())
        scan.ranges=[math.inf]*360
        self.assertFalse(ok())

    def test_missed_window_keeps_watching_longer(self):
        self.assertEqual(door_recovery.abort_limit_s(True,True,False,.2),55.)
        self.assertEqual(door_recovery.abort_limit_s(True,True,False,.6),30.)
        self.assertEqual(door_recovery.abort_limit_s(True,True,True,.1),30.)
        self.assertEqual(door_recovery.abort_limit_s(False,True,False,.1),30.)
