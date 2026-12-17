import math
from types import SimpleNamespace
import unittest
import numpy as np

from ros1_nav.dynamic_track import SingleTrack, StationaryRecheck, clusters, probe_clear, RefreshBudget
from ros1_nav.judge_oncoming import conflict_score
from ros1_nav.report_stage3c import group_results
from ros1_nav.plan_stage3c import assignments
from cognitive_service import error_metadata


class DynamicTests(unittest.TestCase):
    def test_provider_logging_excludes_text(self):
        cause=TimeoutError("sensitive provider response")
        cause.status_code=504
        wrapper=RuntimeError("sensitive request")
        wrapper.__cause__=cause
        self.assertEqual(error_metadata(wrapper),dict(exception_class="RuntimeError",
            cause_class="TimeoutError",upstream_status=504))
        cause.status_code="sensitive"
        self.assertIsNone(error_metadata(wrapper)["upstream_status"])

    def test_balanced_plan_with_independent_memory(self):
        rows=list(assignments())
        self.assertEqual(len(rows),150)
        self.assertEqual(sum(r["panel"]=="main" for r in rows),100)
        self.assertTrue(all(r["status"]=="planned" and r["physical_monitor"] for r in rows))
        for seed in set(r["paired_seed"] for r in rows):
            block=[r for r in rows if r["paired_seed"]==seed]
            self.assertEqual(len(set(r["variant"] for r in block)),5)
        for key in set(r["memory_group"] for r in rows)-{None}:
            block=[r for r in rows if r["memory_group"]==key]
            self.assertEqual([r["memory_reset"] for r in block],[True,False,False,False,False])

    def test_crossing_nested_box_recheck(self):
        person=dict(confidence=.8626,xyxy=[215.22,206.46,289.82,469.36])
        sub=dict(confidence=.3573,xyxy=[247.42,207.01,288.83,341.42])
        guard=StationaryRecheck()
        self.assertEqual(guard.check([person,sub],8.81,False,True),"wait")
        for t in (9.21,9.21):
            self.assertEqual(guard.check([person],t,True,True),"wait")
        self.assertEqual(guard.check([person],9.61,True,True),"normal")
        near=[dict(confidence=.8811,xyxy=[196.19,208.53,274.72,469.59]),
              dict(confidence=.3287,xyxy=[232.89,208.51,275.06,341.23])]
        self.assertEqual(StationaryRecheck().check(near,8.625,False,True),"wait")
        for moving,second in ((True,sub),(False,dict(sub,confidence=.75)),
                              (False,dict(sub,xyxy=[300,210,350,330]))):
            self.assertEqual(StationaryRecheck().check([person,second],1,False,not moving),"abort")
        guard.check([person,sub],10.,False,True)
        self.assertEqual(guard.check([person,sub],10.4,False,True),"abort")

    def test_report_keeps_unknown_and_failed_trials(self):
        trial=dict(batch="pilot",scenario="crossing",passed=True,task_success=True,
                   social_compliance="compliant",elapsed_s=30.,distance_ok=True)
        failed=dict(trial,passed=False,task_success=False,social_compliance="unknown",elapsed_s=90.)
        (group,)=group_results([trial,failed])
        self.assertEqual((group["SCR_all"],group["SCR_judged"],group["SR"]),(.5,1.,.5))
        self.assertEqual((group["mean_success_s"],group["mean_elapsed_s"]),(30.,60.))
        self.assertIsNone(group["cache_rate"])

    def test_constant_velocity_and_dropout(self):
        k = SingleTrack()
        self.assertEqual(k.update(.8,[(3,0)]),"needs_rgbd")
        self.assertEqual(k.update(1.,[(3,0)],(.95,[2.85,.03])),"seed")
        for i in range(1,12):
            k.update(1+i*.2,[(3-.1*i,0),(4.,1.)])
        self.assertAlmostEqual(k.state(3.4)[2],-.5,places=2)
        self.assertAlmostEqual(k.state(3.4)[0],1.8,places=2)
        self.assertIsNone(k.state(3.8))
        self.assertIsNone(k.state(.8))
        self.assertEqual(k.update(3.2,[(1,0)]),"old_scan")
        self.assertEqual(k.update(4.,[(1.5,0)]),"needs_rgbd")

    def test_identity_and_expired_vision(self):
        k = SingleTrack()
        self.assertEqual(k.update(1.,[(1,0),(1,.1)],(.9,[1,0])),"ambiguous")
        k.update(1.2,[(1,0)],(1.1,[1,0]))
        self.assertEqual(k.update(1.4,[(1,0)],(1.3,[2,0])),"identity_conflict")
        for i in range(8,31):
            k.update(i*.2,[(1,0)])
        self.assertIsNone(k.state(6.2))

    def test_scan_seam_and_flat_wall(self):
        angles = [math.radians(i) for i in range(360)]
        scan = SimpleNamespace(angle_min=0,angle_increment=math.pi/180,range_min=.1,range_max=6.)
        scan.ranges = [2*math.cos(a)-math.sqrt(.2**2-(2*math.sin(a))**2)
                       if abs(math.sin(a))<.1 and math.cos(a)>0 else math.inf for a in angles]
        (x,y), = clusters(scan,(1,2,math.pi/2))
        self.assertAlmostEqual(x,1,places=2)
        self.assertAlmostEqual(y,4,delta=.06)
        scan.ranges = [2/math.cos(a) if abs(math.sin(a))<.1 and math.cos(a)>0 else math.inf for a in angles]
        self.assertEqual(clusters(scan,(0,0,0)),[])

    def test_predicted_close_pass_blocks_probe(self):
        sectors = dict(front_min=2.,all_min=.9,front_coverage=.94)
        self.assertTrue(probe_clear([2,0,0,0],[0,0,0],sectors))
        self.assertFalse(probe_clear([2,0,-.5,0],[0,0,0],sectors))
        self.assertFalse(probe_clear([2,0,0,0],[0,0,0],dict(sectors,front_coverage=.1)))
        self.assertFalse(probe_clear(None,[0,0,0],sectors))

    def test_three_distinct_failures_one_bounded_probe(self):
        b = RefreshBudget()
        for seq in (1,1,2):
            b.fail(seq)
        self.assertEqual(b.tick(0,True,True),"wait")
        b.fail(3)
        self.assertEqual(b.tick(1,True,False),"wait")
        self.assertEqual(b.tick(2,True,True),"crawl")
        self.assertEqual(b.tick(2.1,True,False),"wait")
        self.assertEqual(b.tick(3.51,True,True),"wait")
        self.assertEqual(b.tick(16,True,True),"abort")
        self.assertEqual(b.tick(17,False,True),"abort")

    def test_intermittent_invalid_projections_have_total_budget(self):
        b = RefreshBudget()
        for t in [0,12,24]:
            b.tick(t,True,False)
            self.assertEqual(b.tick(t+10,True,False),"abort" if t==24 else "wait")
            b.tick(t+11,False,False)

    def test_retry_cutoff_and_recovery(self):
        b = RefreshBudget()
        for seq in range(3):
            b.fail(seq)
            b.tick(seq,True,False)
        self.assertEqual(b.limit_at,2)
        self.assertEqual(b.tick(3,False,False),"normal")
        self.assertIsNone(b.limit_at)
        for seq in range(3):
            b.fail(seq)
        self.assertEqual(b.tick(4,True,False),"wait")
        self.assertEqual(b.tick(10,True,False),"abort")

    def test_retry_race_before_arbiter_tick(self):
        b=RefreshBudget()
        self.assertFalse(b.allow_request(1.1,("ep",0,2,"RIGHT","rgbd",1.,2.5)))
        for seq in range(3):
            b.fail(seq)
        self.assertFalse(b.allow_request(2.,reserve=True))
        self.assertEqual(b.tick(2.05,True,True),"crawl")
        self.assertFalse(b.allow_request(3.5,reserve=True))
        self.assertTrue(b.allow_request(3.6,reserve=True))
        self.assertFalse(b.allow_request(3.7,reserve=True))


class ConflictTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(0.,12.,.05)
        self.x = np.minimum(4.,self.t*.5)
        self.y = np.zeros_like(self.x)

    def judge(self, layout, px, py):
        return conflict_score(layout,self.t,self.x,self.y,px,py,px,py,
                              {"outcome":"goal_reached"},
                              [{"event":"pilot_yield_start"},{"event":"pilot_passed"}])

    def test_pass_behind_or_cut_in(self):
        px = self.y+2.3
        self.assertTrue(self.judge("crossing",px,1.3-.55*self.t)["passed"])
        early = self.judge("crossing",px,3.3-.5*self.t)
        self.assertTrue(early["cut_in"])
        self.assertFalse(early["passed"])

    def test_door_order_and_simultaneous_occupancy(self):
        self.assertTrue(self.judge("door",3.-self.t,self.y+.8)["person_first"])
        simultaneous = self.judge("door",3.9-self.x,self.y)
        self.assertTrue(simultaneous["door_overlap"])
        self.assertFalse(simultaneous["passed"])

    def test_standoff_and_missing_truth(self):
        self.x=np.minimum(1.95,self.x)
        stopped = self.judge("door",self.y+2.1,self.y)
        self.assertGreater(stopped["freeze_s"],3)
        self.assertFalse(stopped["passed"])
        self.t[80:] += 1
        self.assertFalse(self.judge("door",self.y+2.1,self.y)["passed"])
