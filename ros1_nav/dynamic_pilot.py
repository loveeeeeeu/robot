"""ROS adapter for the single-person Gazebo pilot and bounded 3B recovery."""
import base64
import json
import math
import numpy as np
import os
import threading
import time
import urllib.request

import cv2
import rospy
from std_msgs.msg import String
from tf.transformations import euler_from_quaternion

from dynamic_track import SingleTrack, StationaryRecheck, clusters
from door_recovery import EdgeReview,edge_evidence,lane_clear,single_support


class Pilot:
    def __init__(self, worker, driving):
        self.w = worker
        self.driving = driving
        self.layout = os.environ.get("STAGE3C_LAYOUT","oncoming")
        self.yielding = False
        self.visual = self.latest = None
        self.done = False
        self.invalid = True
        self.facing = False
        self.approaching = False
        self.motion = False
        self.last_project = 0.
        self.epoch = worker.gate.epoch_id
        self.track = SingleTrack()
        self.recheck = StationaryRecheck()
        self.edge=EdgeReview()
        self.empty_frame=self.laser=None
        self.last_scan = self.last_sent = None
        self.clear_scan = None
        self.track_id=0
        self.action=None
        if self.driving and os.environ.get("STAGE3C_AGENTS")=="true":
            from tracked_action import TrackedAction
            self.action=TrackedAction(self)

    def start(self):
        if self.action:
            threading.Thread(target=self.action.decide,daemon=True).start()
        for fn in (self.observe, self.run):
            threading.Thread(target=fn, daemon=True).start()

    @property
    def reviewing(self):
        return self.edge.pending or self.recheck.pending

    def review_door(self,meta,people,locations,pos,stationary,empty,received,odom):
        stamp=meta["frame_sim_ts"]
        self.empty_frame=(stamp,received) if empty else None
        if not people and not self.edge.pending:
            return None
        state=self.latest and self.latest[1]
        fresh=bool(state and self.laser and abs(stamp-self.laser[0])<.45
                   and self.laser[0]==self.latest[3] and self.track.hits>=5)
        angle=0.
        if fresh and odom:
            x,y,yaw=self.w.pose(odom)
            a=math.atan2(state[1]-y,state[0]-x)-yaw
            angle=abs(math.degrees(math.atan2(math.sin(a),math.cos(a))))
        unique=bool(fresh and self.laser[1])
        kind,other=edge_evidence(locations,state,unique)
        if len(people)==1 and not self.edge.pending and (not stationary or angle<=35):
            return None
        if fresh and len(people)==1 and pos is not None:
            # Compare at exposure time. A clipped detection may sample the jamb.
            dt=stamp-self.latest[2]
            predicted=[state[i]+dt*state[i+2] for i in range(2)]
            if math.dist(predicted,pos)>.35:
                kind="depth_conflict"
                locations=[pos]
            elif not self.edge.pending:
                return None
        confirmed=unique and (pos is not None and kind!="depth_conflict" and math.dist(pos,state[:2])<.38 or
                              empty and angle>45 and abs(state[1])>.65 and self.laser[2])
        guard=self.edge.check(stamp,self.track_id,stationary,len(people),
                              fresh and angle>35 and state[2]<-.18,kind,other,confirmed)
        self.w.record("door_edge_review",**meta,locations=locations,bearing_deg=angle,
                      raw_count=len(people),effective_count=1 if kind=="duplicate" else None,
                      unique_laser=unique,evidence=kind,independent_frames=self.edge.count,
                      guard=guard,track_id=self.track_id)
        return guard

    def observe(self):
        w = self.w
        while not rospy.is_shutdown() and not self.done:
            start = time.monotonic()
            try:
                with w.lock:
                    if not self.driving and (not w.projection_lease.required or
                            w.projection_lease.deadline is not None and start<w.projection_lease.deadline):
                        continue  # let the original fast refresh own /observe while valid
                    frame, depth, info = w.latest_frame, w.latest_depth, w.camera_info
                    received = w.frame_received
                    if (frame is None or depth is None or info is None or start-received>.45
                            or abs((frame.header.stamp-depth.header.stamp).to_sec())>.1
                            or self.last_sent == frame.header.stamp):
                        frame = None
                    else:
                        w.seq += 1
                        self.last_sent = frame.header.stamp
                        meta = dict(episode_id=w.gate.episode_id,epoch_id=w.gate.epoch_id,
                                    request_seq=w.seq,frame_id=str(frame.header.stamp.to_nsec()),
                                    frame_sim_ts=frame.header.stamp.to_sec())
                if frame is None:
                    continue
                ok, encoded = cv2.imencode(".png",w.bridge.imgmsg_to_cv2(frame,"bgr8"))
                if not ok:
                    raise ValueError("encoding")
                payload = dict(meta,image_b64=base64.b64encode(encoded.tobytes()).decode("ascii"))
                req = urllib.request.Request(w.url.rsplit("/",1)[0]+"/observe",
                                             json.dumps(payload).encode(),{"Content-Type":"application/json"})
                with w.opener.open(req,timeout=1.5) as reply:
                    response = json.loads(reply.read(1000000))
                if any(response.get(k)!=v for k,v in meta.items()):
                    raise ValueError("wrong_identity")
                people = response["persons"]
                pos = None
                stop = response.get("clip_top1") == "行人举手停止"
                door=bool(self.action and self.action.conflict)
                if door and (stop or people):
                    with w.lock:
                        self.empty_frame=None
                        if (stop and not self.done and meta["epoch_id"]==w.gate.epoch_id
                                and time.monotonic()-received<=.75
                                and 0<=w.data["clock_sim"]-meta["frame_sim_ts"]<=.75):
                            w.data["pilot_abort"]="gesture_or_multiple"
                locations=[]
                empty=False
                coverage=None
                if door and len(people)==2:
                    for person in people:
                        try:
                            locations.append(w.localize_person(frame,depth,info,person))
                        except Exception as exc:
                            locations.append(None)
                            w.record("edge_depth_unavailable",**meta,reason=str(exc)[:100])
                if (door and not people and not stop and depth.encoding=="32FC1"
                        and depth.header.frame_id==frame.header.frame_id
                        and (depth.width,depth.height)==(frame.width,frame.height)):
                    arr=w.bridge.imgmsg_to_cv2(depth,desired_encoding="32FC1")
                    # burger_rgbd.urdf.xacro pitches the camera up by 0.50 rad.
                    # Inspect rays close to horizontal to avoid sampling sky.
                    v=round(info.K[5]+info.K[4]*math.tan(.50-.04))
                    h=frame.height//25
                    if h and h<=v<=frame.height-h and info.K[4]>0:
                        center=arr[v-h:v+h,frame.width*2//5:frame.width*3//5]
                        coverage=float((np.isfinite(center) & (center>.8)).mean())
                        empty=coverage>=.8
                if len(people)==1 and float(people[0]["confidence"])>=.5:
                    pos = w.localize_person(frame,depth,info,people[0])
                with w.lock:
                    if (self.done or meta["epoch_id"]!=w.gate.epoch_id or time.monotonic()-received>.75
                            or not 0<=w.data["clock_sim"]-meta["frame_sim_ts"]<=.75):
                        continue
                    guard = "normal"
                    if self.driving:
                        odom = w.data.get("odom")
                        stationary = (self.layout in ("crossing","door") and odom is not None
                                      and abs(odom.twist.twist.linear.x)<.01
                                      and abs(odom.twist.twist.angular.z)<.03
                                      and (not self.motion or self.yielding))
                        guard=None
                        if door and not self.recheck.pending:
                            guard=self.review_door(meta,people,locations,pos,stationary,empty,received,odom)
                        if guard is None:
                            guard = self.recheck.check(people,meta["frame_sim_ts"],pos is not None,stationary)
                        if guard!="normal":
                            w.record("pilot_ambiguity",**meta,action=guard)
                            pos=None
                            self.clear_scan=None
                    self.invalid = stop or len(people)>1 or pos is None
                    self.facing = response.get("clip_top1")=="走廊单人迎面" and not self.invalid
                    self.visual = (meta["frame_sim_ts"],pos) if pos is not None else None
                    if self.action:
                        self.action.image = None if self.invalid else (payload,received)
                        self.action.weak_stop=response.get("clip_refine_reason")=="stop_gesture_low_margin"
                    if self.driving and (stop or guard=="abort"):
                        w.data["pilot_abort"] = "gesture_or_multiple"
                w.record("pilot_rgbd",**meta,xy=pos,count=len(people),empty_depth_ok=empty,
                         depth_coverage=coverage,label=response.get("clip_top1"),
                         confidence=people[0]["confidence"] if len(people)==1 else None)
            except Exception as exc:
                with w.lock:
                    self.empty_frame=None
                w.record("pilot_observation_error",reason=str(exc)[:120])
            finally:
                time.sleep(max(0.,.4-(time.monotonic()-start)))

    def process_scan(self,scan,sim):
        w = self.w
        stamp = scan.header.stamp
        if self.last_scan == stamp or not 0<=sim-stamp.to_sec()<=.45:
            return
        if not w.tf_buffer.can_transform("odom",scan.header.frame_id,stamp,rospy.Duration(0)):
            return  # defer to next 50 ms tick, never block for TF
        tf = w.tf_buffer.lookup_transform("odom",scan.header.frame_id,stamp,rospy.Duration(0))
        q,p = tf.transform.rotation,tf.transform.translation
        yaw = euler_from_quaternion((q.x,q.y,q.z,q.w))[2]
        points = clusters(scan,(p.x,p.y,yaw))
        self.last_scan = stamp
        status = self.track.update(stamp.to_sec(),points,self.visual)
        if self.action and self.action.conflict and self.action.profile:
            door=self.action.profile.get("bottleneck_x")
            current=self.track.state(stamp.to_sec())
            unique=bool(door and current and status in ("corrected","matched") and
                        single_support(points,current,door))
            self.laser=(stamp.to_sec(),unique,bool(door and lane_clear(scan,(p.x,p.y,yaw),door)))
            w.record("door_scan",sim=stamp.to_sec(),unique=unique,lane_clear=self.laser[2])
        if status=="seed":
            self.track_id+=1
        if status in ("identity_conflict","ambiguous"):
            self.track = SingleTrack()
            self.visual = None
        w.record("pilot_scan",sim=stamp.to_sec(),status=status,clusters=points[:10])

    def run(self):
        w = self.w
        while not rospy.is_shutdown() and not self.done:
            now = time.monotonic()
            try:
                with w.lock:
                    scan,sim = w.data["scan"],w.data["clock_sim"]
                    odom = w.data["odom"]
                    epoch = w.gate.epoch_id
                if epoch != self.epoch:
                    self.visual = self.latest = self.last_scan = None
                    self.track = SingleTrack()
                    self.epoch = epoch
                    if self.driving:
                        w.data["pilot_abort"] = "epoch_reset"
                if scan is None or sim is None or odom is None:
                    continue
                self.process_scan(scan,sim)
                state = self.track.state(sim)
                with w.lock:
                    if epoch!=w.gate.epoch_id:
                        continue
                    self.latest = (now,state,sim,self.track.t)
                    if state:
                        w.record("pilot_track",sim=sim,scan_sim=self.track.t,visual_sim=self.track.visual_t,
                                 xy=state[:2],velocity=state[2:],hits=self.track.hits,track_id=self.track_id)
                    if self.driving:
                        self.drive(w.pose(odom),state,sim,now)
            except Exception as exc:
                w.record("pilot_error",reason=str(exc)[:140])
            finally:
                time.sleep(max(.001,.05-(time.monotonic()-now)))

    def drive(self,pose,state,sim,now):
        w = self.w
        if w.data.get("pilot_abort"):
            return
        if self.reviewing:
            if self.action:
                self.action.last_clear=None
                self.action.clearance.update(None,None,False)
            # A never-adopted frame is not a social STOP. While acquiring a
            # target, the independent missing-projection interlock holds zero.
            if self.motion or not w.projection_lease.required:
                w.core.apply_intent("STOP",1.,now)
            return
        if self.action and not self.action.active(pose,state,sim,now):
            return
        if not state or self.track.hits<3:
            self.clear_scan = None
            if self.motion:
                w.projection_lease.invalidate()
                w.data["projection_lease"] = w.projection_lease.snapshot()
            return
        x,y,vx,vy = state
        w.last_valid = now
        if self.action is None and self.layout in ("door","crossing"):
            self.yield_until_clear(pose,state,sim,now)
            return
        if not self.motion:
            if ((not self.facing and vx>-.18) or abs(vy)>.35 or x<=pose[0]
                    or sim-self.track.visual_t>1.2 or self.invalid):
                return
            self.motion = True
            self.heading = pose[2]
            self.entry = pose[0]+1.45
            w.record("pilot_yield_start",sim=sim,velocity=[vx,vy],facing=self.facing)
        if vx<-.18 and not self.approaching:
            self.approaching = True
            w.record("pilot_oncoming",sim=sim,velocity=[vx,vy])
        if sim-self.track.t>.32:
            return
        if x<pose[0]-.45 and (vx<-.15 or self.action and abs(vx)<.15) and self.track.t==self.last_scan.to_sec():
            if self.clear_scan is None or self.track.t-self.clear_scan>.45:
                self.clear_scan = self.track.t
                w.core.clear_count = 0
                w.core.apply_intent("CLEAR",1.,now)
                w.record("pilot_clear_candidate",scan_sim=self.track.t)
                return
            if self.track.t==self.clear_scan or x>=pose[0]-.55:
                return
            self.done = True
            w.projection_lease.clear()
            w.data["projection_lease"] = w.projection_lease.snapshot()
            w.seq += 1
            if not self.action:
                w.gate.accept(w.seq)
            # Two distinct lidar scans already show a receding target behind us.
            w.core.apply_intent("CLEAR",1.,now)
            clear = dict(episode_id=w.gate.episode_id,epoch_id=w.gate.epoch_id,request_seq=w.seq,
                         frame_sim_ts=self.track.t,adopted=True,intent="CLEAR",direction="STRAIGHT")
            w.projection_pub.publish(String(data=json.dumps(clear)))
            w.record("pilot_passed",sim=sim,**clear)
            return
        self.clear_scan = None
        if self.last_project==self.track.t or w.projection_lease.pending is not None:
            return
        self.last_project = self.track.t
        # One-way +x corridor pilot. Lead the exclusion zone, never change yaw commands.
        dt = min(5., max(0., (x-pose[0]-.82)/max(.25,-vx)))
        # Begin yielding to a visually identified facing pedestrian even before
        # motion is measurable. Keep the entry to the passing lane fixed in odom.
        aim = [min(self.entry,x+min(0.,vx)*dt),y+vy*min(dt,.5)]
        w.seq += 1
        side = self.action.direction if self.action else "RIGHT"
        item = dict(episode_id=w.gate.episode_id,epoch_id=w.gate.epoch_id,request_seq=w.seq,
                    frame_sim_ts=self.track.t,frame_id="odom",direction=side,
                    intent="SLOW_DOWN",adopted=True,geometry_source="rgbd_cv",person_xy=aim,
                    robot_yaw=self.heading,ttl_s=.85)
        if self.action:
            item.update(decision_seq=self.action.seq,track_id=self.track_id)
        else:
            w.gate.accept(w.seq)
        w.core.apply_intent("SLOW_DOWN",1.,now)
        w.projection_lease.begin(item,side,"rgbd_cv",now,.85,preserve_valid=True)
        w.data["projection_lease"] = w.projection_lease.snapshot()
        w.projection_pub.publish(String(data=json.dumps(item)))
        w.record("projection_request",**item)

    def yield_until_clear(self,pose,state,sim,now):
        """Map-specific pilot. A confirmed person has priority at the conflict point."""
        w = self.w
        x,y,vx,vy = state
        if self.track.t!=self.last_scan.to_sec() or sim-self.track.t>.30:
            self.clear_scan=None
            return
        if not self.yielding:
            if self.invalid or sim-self.track.visual_t>.8:
                return
            self.motion=self.yielding=True
            w.projection_lease.clear()
            w.data["projection_lease"]=w.projection_lease.snapshot()
            w.record("pilot_yield_start",sim=sim,layout=self.layout,xy=[x,y])
        if self.layout=="crossing":
            clear = y<-.90 and vy<-.20 and x>pose[0]
        else:
            clear = x<pose[0]-.28 and vx<-.20 and abs(y-pose[1])>.65
        if not clear:
            self.clear_scan=None
            w.core.apply_intent("STOP",1.,now)
            return
        if self.clear_scan==self.track.t:
            return
        if self.clear_scan is None or self.track.t-self.clear_scan>.45:
            self.clear_scan=self.track.t
            w.core.clear_count=0
            w.core.apply_intent("CLEAR",1.,now)
            w.record("pilot_clear_candidate",scan_sim=self.track.t)
            return
        w.core.apply_intent("CLEAR",1.,now)
        self.done=True
        w.record("pilot_passed",sim=sim,frame_sim_ts=self.track.t,layout=self.layout,velocity=[vx,vy])
