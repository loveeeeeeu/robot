"""Fresh evidence for a single pedestrian passing an aligned Gazebo doorway."""
import math


def lane_clear(scan, pose, door):
    """Require measured free rays through the aperture, not an empty cluster list."""
    x,y,yaw=pose
    reach=door+.30-x
    if reach<=0 or abs(scan.angle_increment)*len(scan.ranges)<6.2:
        return False
    valid=total=0
    for i,r in enumerate(scan.ranges):
        a=yaw+scan.angle_min+i*scan.angle_increment
        c,s=math.cos(a),math.sin(a)
        if c<=0:
            continue
        inside=abs(y+reach*s/c)<.43
        total+=int(inside)
        if math.isfinite(r) and scan.range_min<=r<=scan.range_max:
            if r*c<=reach and abs(y+r*s)<.45:
                return False
            valid+=int(inside)
    return total>=8 and valid>=.8*total


def single_support(points,state,door):
    # In the aligned test map the two jambs also generate short laser chords.
    live=[p for p in points if not (abs(p[0]-door)<.15 and abs(p[1])>=.54)]
    return len(live)==1 and math.dist(live[0],state[:2])<.23


def edge_evidence(locations, state, unique):
    """Never feed a fused edge box back into the filter. Keep the laser identity."""
    if not state or len(locations)!=2 or any(p is None for p in locations):
        return "uncertain",None
    a,b=sorted(locations,key=lambda p:math.dist(p,state[:2]))
    gap=math.dist(a,b)
    if math.dist(a,state[:2])<.35:
        if unique and gap<.55 and math.dist(b,state[:2])<.40:
            return "duplicate",None
        if gap>=.55 or (not unique and gap>=.30):
            return "independent",b
    return "uncertain",None


class EdgeReview:
    """Quarantine an ambiguous image only during a stopped, side-on passage."""
    def __init__(self):
        self.pending=False
        self.stamp=self.other=self.identity=None
        self.count=self.good=0

    def check(self,stamp,identity,stationary,n,edge,kind,other,confirmed):
        if not self.pending and (not stationary or not edge or
                                 not (n==2 or n==1 and kind=="depth_conflict")):
            return None  # use the ordinary strict multi-person guard
        if not stationary or n>2 or self.pending and identity!=self.identity:
            return "abort"
        if self.stamp is not None:
            if stamp<=self.stamp:
                return "wait"
            if stamp-self.stamp>.85:
                self.count=self.good=0
        self.pending=True
        self.identity=identity
        self.stamp=stamp
        if kind=="independent":
            self.count=(self.count+1 if self.other and math.dist(other,self.other)<.45 else 1)
        else:
            self.count=0
        self.other=other
        if self.count>=3:
            return "abort"
        self.good=self.good+1 if confirmed and n<2 else 0
        if self.good>=2:
            self.__init__()
            return "normal"
        return "wait"


def abort_limit_s(conflict,seen,adopted,track_age_s):
    """Keep watching a known doorway passer after a missed decision window."""
    if conflict and seen and not adopted and track_age_s is not None and track_age_s<.5:
        return 55.
    return 30.


class ClearWindow:
    """Require consecutive clear scans and distinct empty RGB-D observations."""
    def __init__(self):
        self.first=self.last=self.image=None

    def update(self,scan,image,valid):
        if not valid:
            self.__init__()
            return False
        if self.last is None or not 0<=scan-self.last<=.35:
            self.first,self.image=scan,image
        self.last=scan
        return scan-self.first>=.5 and image>self.image
