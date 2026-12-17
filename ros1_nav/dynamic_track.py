"""Single-target, odom-frame tracking for the Gazebo crossing experiments."""
import math
import numpy as np


class StationaryRecheck:
    """Discard one ambiguous nested detection while already stopped at a conflict.

    Never associate the ambiguous frame. Require two subsequent localized,
    distinct single-person images before letting the laser track be used again.
    """
    def __init__(self):
        self.pending = False
        self.first = None

    def check(self, people, stamp, localized, stationary):
        if len(people)>1:
            if self.pending or not stationary or len(people)!=2:
                return "abort"
            a,b=sorted(people,key=lambda p:float(p["confidence"]),reverse=True)
            x,y,u,v=a["xyxy"]
            i,j,k,l=b["xyxy"]
            overlap=max(0.,min(k,u)-max(i,x))*max(0.,min(l,v)-max(j,y))
            area=(k-i)*(l-j)
            if not (float(a["confidence"])>=.75 and float(b["confidence"])<.45
                    and i<k and j<l and overlap>=.95*area and area<.45*(u-x)*(v-y)):
                return "abort"
            self.pending=True
            return "wait"
        if not self.pending:
            return "normal"
        if not stationary:
            return "abort"
        if not localized:
            self.first=None
        elif self.first is None or stamp-self.first>.85:
            self.first=stamp
        elif stamp>self.first:
            self.pending=False
            self.first=None
            return "normal"
        return "wait"


def clusters(scan, pose):
    """Split contiguous returns, join the 360-degree seam and reject long walls.

    Mid-chord plus a width-dependent correction estimates the centre of a
    compact convex obstacle. No radius or actor pose is supplied by Gazebo.
    """
    tx, ty, yaw = pose
    groups = [[]]
    for i, r in enumerate(scan.ranges):
        if not math.isfinite(r) or not scan.range_min <= r <= scan.range_max:
            if groups[-1]:
                groups.append([])
            continue
        a = scan.angle_min + i*scan.angle_increment + yaw
        p = (r*math.cos(a), r*math.sin(a))
        if groups[-1] and math.dist(groups[-1][-1], p) > .12:
            groups.append([])
        groups[-1].append(p)
    if (len(groups)>1 and groups[0] and groups[-1]
            and math.dist(groups[0][0],groups[-1][-1]) < .12):
        groups[0] = groups.pop() + groups[0]
    found = []
    for group in groups:
        if len(group) < 4:
            continue
        width = math.dist(group[0], group[-1])
        if not .12 <= width <= .65:
            continue
        mid = (np.array(group[0])+group[-1])/2
        d = np.linalg.norm(mid)
        if d < .1:
            continue
        normal = mid/d
        front = np.percentile(np.dot(group,normal),10)
        if d-front < .012:  # flat surface
            continue
        center = normal * (front + np.clip(width*.54,.07,.26))
        found.append((float(center[0]+tx),float(center[1]+ty)))
    return found


class SingleTrack:
    """Filter posterior is at the scan stamp. Predictions never extend its lifetime."""
    def __init__(self):
        self.t = self.visual_t = self.last_scan = None
        self.x = self.P = None
        self.hits = 0
        self.visual_hits = 0

    def forecast(self, t):
        dt = t-self.t
        F = np.eye(4)
        F[0,2] = F[1,3] = dt
        G = np.vstack((np.eye(2)*(.5*dt**2), np.eye(2)*dt))
        return F@self.x, F@self.P@F.T + .9**2*(G@G.T)

    def state(self,t):
        if self.t is None or not 0 <= t-self.t <= .55 or not 0 <= t-self.visual_t <= 5:
            return None
        return self.forecast(t)[0].tolist()

    def update(self, stamp, candidates, visual=None):
        if not math.isfinite(stamp) or stamp<=0 or (self.last_scan is not None and stamp<=self.last_scan):
            return "old_scan"
        self.last_scan = stamp
        old = self.state(stamp)
        if visual is not None:
            ts, pos = visual
            if not (0 <= stamp-ts <= .75 and len(pos)==2 and np.isfinite(pos).all()
                    and (self.visual_t is None or ts>self.visual_t)):
                visual = None
        if old is None and visual is None:
            return "needs_rgbd"
        prior = old[:2] if old is not None else visual[1]
        gate = .32 + .7*(stamp-visual[0]) if old is None else .19 + .65*(stamp-self.t)
        choices = sorted((math.dist(p,prior),tuple(p)) for p in candidates
                         if len(p)==2 and np.isfinite(p).all() and math.dist(p,prior)<=gate)
        if not choices:
            return "no_match"
        if len(choices)>1 and choices[1][0]-choices[0][0]<.12:
            return "ambiguous"
        z = np.asarray(choices[0][1])
        if visual is not None:
            vt, pos = visual
            predicted = z if old is None else np.array(old[:2])-(stamp-vt)*np.array(old[2:])
            if math.dist(predicted,pos) > .32 + (.7*(stamp-vt) if old is None else .08):
                return "identity_conflict"
            self.visual_t = vt
        if old is None:
            self.t, self.x, self.P = stamp, np.r_[z,0.,0.], np.diag([.003,.003,.4,.4])
            self.hits = 1
            self.visual_hits = 1
            return "seed"
        x,P = self.forecast(stamp)
        R = np.eye(2)*.035**2
        K = np.linalg.solve(P[:2,:2]+R,P[:2,:]).T
        x += K@(z-x[:2])
        if np.linalg.norm(x[2:]) > 1.5:
            return "speed_jump"
        A = np.eye(4)
        A[:,:2] -= K
        self.x, self.P, self.t = x, A@P@A.T+K@R@K.T, stamp
        self.hits += 1
        if visual is not None:
            self.visual_hits += 1
        return "corrected" if visual is not None else "matched"


def probe_clear(track, robot, sectors):
    """A bounded crawl needs fresh, positive evidence in addition to laser braking."""
    if (not track or not robot or not sectors or not np.isfinite([*track,*robot]).all()
            or not (sectors.get("front_coverage",0) >= .8 and (sectors.get("front_min") or 0) >= 1.3
                    and (sectors.get("all_min") or 0) >= .55)):
        return False
    x,y,vx,vy = track
    dx,dy = x-robot[0],y-robot[1]
    t = min(2.,max(0.,-(dx*vx+dy*vy)/max(vx*vx+vy*vy,1e-8)))
    return math.hypot(dx+vx*t,dy+vy*t) >= 1.3


class RefreshBudget:
    def __init__(self):
        self.start = self.probe = None
        self.failures = set()
        self.aborted = False
        self.limit_at = None
        self.final_sent = False
        self.spent = 0.
        self.previous = None

    def fail(self,seq):
        self.failures.add(seq)

    def allow_request(self,now,pending=None,reserve=False):
        # Called with the worker lock. ROS projection rejection is asynchronous
        # and may arrive between the HTTP reply and the next 20 Hz control tick.
        if self.aborted or self.final_sent:
            return False
        if len(self.failures)>=3:
            if self.limit_at is None or not 1.5<=now-self.limit_at<6:
                return False
            if reserve:
                self.final_sent=True
            return True
        return pending is None or now-pending[5]>=.25

    def tick(self, now, stale, can_probe):
        if self.aborted:
            return "abort"
        if not stale:
            self.start = self.probe = self.previous = self.limit_at = None
            self.final_sent = False
            self.failures.clear()
            return "normal"
        if self.previous is not None:
            self.spent += max(0.,now-self.previous)
        self.previous = now
        if self.start is None:
            self.start = now
        if len(self.failures)>=3 and self.limit_at is None:
            self.limit_at=now
        # One final observation may be sent after the probe. Its 6 s transport
        # timeout does not extend either the per-stall or aggregate budget.
        if (now-self.start >= 16 or self.spent>=30 or
                (self.limit_at is not None and now-self.limit_at>=6)):
            self.aborted = True
            return "abort"
        if len(self.failures) >= 3 and can_probe:
            if self.probe is None:
                self.probe = now
            if now-self.probe < 1.5:
                return "crawl"
        return "wait"
