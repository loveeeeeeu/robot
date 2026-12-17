"""A2 selects a strategy once. Fresh, associated sensor updates drive its execution."""
import json
import os
import time
import urllib.request

import rospy
from std_msgs.msg import String
from agent_contract import CONDITIONAL,compatible,map_profile,track_summary
from door_policy import (conflict_window,pending_cap,actions,resolve,trusted,WAIT,
                         late_stop_execution)
from door_recovery import ClearWindow


class TrackedAction:
    def __init__(self,pilot):
        self.p=pilot
        self.w=pilot.w
        self.image=self.seq=self.name=self.bound=None
        self.profile=None
        self.last_frame=None
        self.last_clear=None
        self.failures=0
        self.conflict=os.environ.get("STAGE3C_DOOR_CONFLICT")=="true" and pilot.layout=="door"
        self.requested_track=None
        self.had_lock=False
        self.clearance=ClearWindow()
        self.seen_track=None
        self.probe=os.environ.get("STAGE3C_MISS_WINDOW")=="true"
        self.weak_stop=False
        self.recheck_stamp=None

    def approach(self,now):
        w,p=self.w,self.p
        lease=w.projection_lease
        if (not self.conflict or self.name or not self.profile or not lease.required or
                lease.pending or lease.deadline is not None or p.reviewing or p.motion or
                not w.data["odom"] or w.data.get("social_hold") or w.data.get("pilot_abort") or
                w.core.abort_latched or w.core.intent or w.core.hold or not p.latest or
                not -.06<=now-p.latest[0]<.2 or self.profile["topology"]!="narrow"):
            return 0.
        locked=bool(p.latest[1] and p.track.hits>=3 and 0<=p.latest[2]-p.latest[3]<.32
                    and p.latest[2]-p.track.visual_t<=1.2)
        self.had_lock |= locked
        x=w.pose(w.data["odom"])[0]
        return pending_cap(self.profile["bottleneck_x"]-x,locked,self.requested_track is not None,
                           (not self.had_lock or locked) and self.requested_track in (None,p.track_id))

    def prepare(self):
        w,p=self.w,self.p
        if self.conflict and not self.profile:
            self.profile=map_profile(w.static_map)
        if not self.image or not p.latest or not p.latest[1] or p.track.hits<3 or p.reviewing:
            return None
        image,received=self.image
        stamp=image["frame_sim_ts"]
        if (time.monotonic()-received>.85 or p.latest[2]-stamp>.85 or p.track.visual_t<stamp
                or p.latest[2]-p.latest[3]>.3 or self.last_frame==stamp or not w.data["odom"]):
            return None
        pose=w.pose(w.data["odom"])
        if not self.profile:
            self.profile=map_profile(w.static_map)
        track=track_summary(p.latest[1],pose,self.profile,p.track_id)
        if self.conflict:
            door=self.profile.get("bottleneck_x")
            if door is None or self.requested_track not in (None,p.track_id):
                return None
            window=conflict_window(door,pose[0],w.data["odom"].twist.twist.linear.x,
                                   p.latest[1][0],p.latest[1][2])
            if window["phase"]=="observe" or p.track.hits<5:
                return None
            track.update(window)
            track.update(visual_hits=p.track.visual_hits,scan_hits=p.track.hits,
                         scan_age_s=p.latest[2]-p.track.t,visual_age_s=p.latest[2]-p.track.visual_t,
                         allowed_actions=actions(track))
            if not trusted(track):
                return None
            # At most one extra observation, only early in the approach.
            # Keep the same mask, memory gate and staging line on both arms.
            if (self.weak_stop and self.requested_track is None and window["robot_eta_s"]>5.5
                    and not self.probe):
                if self.recheck_stamp is None:
                    self.recheck_stamp=(stamp,time.monotonic())
                    w.record("door_weak_stop_recheck",frame_sim_ts=stamp,track_id=p.track_id)
                if stamp==self.recheck_stamp[0] and time.monotonic()-self.recheck_stamp[1]<.5:
                    return None
            self.requested_track=p.track_id
            if self.probe:
                if self.last_frame is None:
                    w.record("miss_window_probe",sim=p.latest[2],track=track)
                self.last_frame=stamp
                return None
        # Paired motion-onset study: both arms observe actual movement before
        # asking A2 once. Time spent observing is excluded from attribution.
        if os.environ.get("STAGE3C_MOTION_ONSET")=="true" and (
                track["velocity_m_s"][0]>-.22 or p.track.hits<5):
            return None
        w.seq+=1
        self.last_frame=stamp
        return dict(image,track=track,pose=pose,request_seq=w.seq,frame_mono_ts=received,
                    sent_mono_ts=time.monotonic(),decision_budget_s=5.5)

    def decide(self):
        w,p=self.w,self.p
        while not rospy.is_shutdown() and not p.done:
            time.sleep(.05)
            with w.lock:
                if p.done or self.name or w.data.get("pilot_abort"):
                    return
                try:
                    req=self.prepare()
                except ValueError:
                    continue
            if not req:
                continue
            meta={k:v for k,v in req.items() if k!="image_b64"}
            w.record("request",**meta)
            try:
                http=urllib.request.Request(w.url,json.dumps(req,allow_nan=False).encode(),
                                            {"Content-Type":"application/json"})
                with w.opener.open(http,timeout=6.) as f:
                    response=json.load(f)
                with w.lock:
                    now=time.monotonic()
                    pose=w.pose(w.data["odom"])
                    sim=w.data["clock_sim"]
                    reason=w.gate.check(req,response,sim,now,pose,static_context=(
                        not self.conflict and abs(w.data["odom"].twist.twist.linear.x)<.01
                        and abs(w.core.last_v)<.01))
                    name=response.get("maneuver")
                    proposed=name
                    override=None
                    # A delayed stop-only *execution* can be revalidated against the
                    # same approaching track. That includes an infeasible side-pass
                    # remapped to WAIT by the post-check. Never renew a move/CLEAR.
                    previous_reason=reason
                    if (self.conflict and reason in ("mono_age","sim_age") and proposed
                            and trusted(req["track"])
                            and now-req["sent_mono_ts"]<=5.5 and sim-req["frame_sim_ts"]<=5.5
                            and p.track.visual_t and p.track.visual_t>req["frame_sim_ts"]
                            and sim-p.track.visual_t<.85 and not p.invalid):
                        remapped=late_stop_execution(proposed,req["track"]["allowed_actions"],
                                                     response.get("intent"))
                        if remapped:
                            name,override=remapped
                            if override:
                                response=dict(response,maneuver=WAIT,intent="STOP",
                                              direction="STRAIGHT")
                            reason=w.gate.check(req,response,sim,now,pose,static_context=True)
                    if (response.get("track")!=req["track"] or req["track"]["track_id"]!=p.track_id
                            or p.done or not p.latest[1] or p.reviewing or sim-p.track.t>.32
                            or now-p.latest[0]>.2 or w.data.get("pilot_abort")):
                        reason="track_changed_or_lost"
                    if self.conflict and not reason:
                        x,y,vx,vy=p.latest[1]
                        door=self.profile["bottleneck_x"]
                        if (x<=door-.30 or vx>=-.12 or pose[0]>=door-.9 or
                                sim-p.track.visual_t>1.2 or abs(y)>.55 or
                                w.data.get("social_hold") or w.core.abort_latched):
                            reason="door_context_changed"
                        else:
                            name,override=resolve(proposed,req["track"]["allowed_actions"])
                            if override:
                                response=dict(response,maneuver=name,intent="STOP",direction="STRAIGHT")
                    if not reason and not compatible(name,req["track"]):
                        reason=("insufficient_side_clearance" if name in ("KEEP_LEFT","KEEP_RIGHT")
                                else "unexecutable_maneuver")
                    if not reason and name in CONDITIONAL and response.get("intent")!="STOP":
                        reason="inconsistent_stop"
                    if not reason:
                        self.name,self.seq,self.bound=name,req["request_seq"],p.track_id
                        self.direction=response["direction"]
                        self.started=now
                        w.gate.accept(self.seq)
                        w.last_valid=now
                        p.motion=True
                        p.heading=pose[2]
                        p.entry=pose[0]+1.45
                        if name in CONDITIONAL or name=="SLOW_STRAIGHT":
                            w.projection_lease.clear()
                            w.data["projection_lease"]=w.projection_lease.snapshot()
                        w.core.apply_intent(response["intent"],1.,now)
                        w.record("adopted",**meta,response=response,proposed_action=proposed,
                                 executed_action=name,override_reason=override,adopt_pose=pose,
                                 current_kf=p.latest[1],revalidated_after=previous_reason,
                                 visual_stamp=p.track.visual_t,scan_stamp=p.track.t,adopt_sim=sim)
                        w.record("pilot_yield_start",sim=sim,decision_seq=self.seq,action=name,
                                 track_id=p.track_id,xy=p.latest[1][:2])
                        return
            except Exception as exc:
                reason="http_%s"%exc.code if hasattr(exc,"code") else type(exc).__name__
            w.record("drop",**meta,drop_reason=reason)
            if p.done:
                return
            self.failures+=1
            if self.failures>=3:
                with w.lock:
                    w.data["pilot_abort"]="decision_failures"
                return
            time.sleep(.5)

    def recover_missed(self,pose,state,sim,now):
        p,w=self.p,self.w
        door=(self.profile or {}).get("bottleneck_x")
        if not door or not state or not w.data.get("odom"):
            self.clearance.update(None,None,False)
            return
        twist=w.data["odom"].twist.twist
        x,y,vx,vy=state
        window=conflict_window(door,pose[0],twist.linear.x,x,vx)
        if (self.seen_track is None and p.track.hits>=5 and p.track.visual_hits>=2 and
                x>pose[0] and vx<-.18 and sim-p.track.visual_t<=1.2):
            self.seen_track=p.track_id
        frame=p.empty_frame
        lease=w.projection_lease
        valid=bool(self.seen_track==p.track_id and self.requested_track in (None,p.track_id)
                   and not w.data.get("pilot_abort") and p.epoch==w.gate.epoch_id
                   and not p.motion and not p.reviewing and not w.data.get("social_hold")
                   and not w.core.abort_latched and not w.core.intent and not w.core.hold
                   and lease.required and not lease.pending and lease.deadline is None
                   and abs(twist.linear.x)<.01 and abs(twist.angular.z)<.03 and pose[0]<door-.9
                   and x<pose[0]-.28 and vx<-.18 and abs(y-pose[1])>.65
                   and not window["doorway_conflict"] and p.laser and all(p.laser[1:])
                   and p.laser[0]==p.track.t and 0<=sim-p.track.t<=.32
                   and frame and 0<=sim-frame[0]<=.75 and 0<=now-frame[1]<=.75)
        if self.clearance.update(p.track.t,frame and frame[0],valid):
            lease.clear()
            w.data["projection_lease"]=lease.snapshot()
            p.done=True
            w.last_valid=now
            w.record("pilot_passed",sim=sim,track_id=p.track_id,frame_sim_ts=frame[0],
                     release_reason="conflict_cleared_without_vlm",first_scan=self.clearance.first,
                     first_frame=self.clearance.image,last_scan=p.track.t,kf=state,pose=pose)

    def active(self,pose,state,sim,now):
        p,w=self.p,self.w
        if not self.name:
            if self.conflict:
                self.recover_missed(pose,state,sim,now)
            return False
        if p.track_id!=self.bound or not state or now-self.started>25:
            w.data["pilot_abort"]="track_or_intent_lost"
            return False
        if sim-p.track.t>.32 or p.track.hits<3:
            return False
        w.last_valid=now
        if self.name in ("KEEP_LEFT","KEEP_RIGHT"):
            return True
        if p.track.t==p.last_project:
            return False
        p.last_project=p.track.t
        x,y,vx,vy=state
        if self.name=="SLOW_STRAIGHT":
            clear=x<pose[0]-.55
            if not clear:
                w.core.apply_intent("SLOW_DOWN",1.,now)
        else:
            p.yielding=True
            if self.name=="YIELD_BEHIND":
                clear=abs(y-pose[1])>.9 and (y-pose[1])*vy>.18
            else:
                clear=x<pose[0]-.28 and vx<-.20 and abs(y-pose[1])>.65
            if not clear:
                w.core.apply_intent("STOP",1.,now)
                self.publish("STOP",self.name,state)
        if not clear:
            self.last_clear=None
            return False
        if self.last_clear is None or p.track.t-self.last_clear>.45:
            self.last_clear=p.track.t
            w.core.clear_count=0
            w.core.apply_intent("CLEAR",1.,now)
            w.record("pilot_clear_candidate",scan_sim=p.track.t)
        elif w.core.apply_intent("CLEAR",1.,now):
            self.publish("CLEAR","STRAIGHT",state)
            p.done=True
            w.record("pilot_passed",sim=sim,frame_sim_ts=p.track.t,decision_seq=self.seq,
                     action=self.name,track_id=p.track_id)
        return False

    def publish(self,intent,direction,state):
        w,p=self.w,self.p
        w.seq+=1
        item=dict(episode_id=w.gate.episode_id,epoch_id=w.gate.epoch_id,request_seq=w.seq,
                  frame_sim_ts=p.track.t,frame_id="odom",direction=direction,intent=intent,
                  adopted=True,geometry_source="rgbd_cv",kf=state,profile=self.profile,
                  decision_seq=self.seq,track_id=p.track_id,ttl_s=.85)
        w.projection_pub.publish(String(data=json.dumps(item,allow_nan=False)))
        w.record("projection_request",**item)
