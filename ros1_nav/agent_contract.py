"""Shared, ROS-independent contract for single-person simulated navigation."""
import math

MANEUVERS = {
    "KEEP_RIGHT": ("RIGHT","SLOW_DOWN"), "KEEP_LEFT": ("LEFT","SLOW_DOWN"),
    "WAIT_OUTSIDE_DOOR": ("STRAIGHT","STOP"), "YIELD_BEHIND": ("STRAIGHT","STOP"),
    "STOP_GESTURE": ("STRAIGHT","STOP"), "PHOTO_BYPASS": ("PHOTO_BYPASS","SLOW_DOWN"),
    "SLOW_STRAIGHT": ("STRAIGHT","SLOW_DOWN"), "HOLD": ("STRAIGHT","STOP")
}
CONDITIONAL = {"WAIT_OUTSIDE_DOOR","YIELD_BEHIND"}


def map_profile(grid):
    """Measure the free span along the known +x route in the aligned simulation."""
    if grid is None or grid.header.frame_id.lstrip("/")!="map":
        raise ValueError("map missing")
    info=grid.info
    r=info.resolution
    origin=info.origin.position
    j=round(-origin.y/r)
    spans=[]
    for i in range(round((.5-origin.x)/r),round((3.6-origin.x)/r)):
        if not (0<=i<info.width and 0<=j<info.height):
            raise ValueError("route outside map")
        lo=hi=j
        while lo>0 and grid.data[(lo-1)*info.width+i]==0:
            lo-=1
        while hi+1<info.height and grid.data[(hi+1)*info.width+i]==0:
            hi+=1
        spans.append((round((hi-lo+1)*r,2),round(origin.x+(i+.5)*r,3)))
    width,x=min(spans)
    if width<1.3:
        narrow=[coord for span,coord in spans if span==width]
        x=round((min(narrow)+max(narrow))/2,3)
    kind="narrow" if width<1.3 else ("intersection" if max(spans)[0]>3.2 else "hall")
    return dict(topology=kind,min_width_m=width,bottleneck_x=x if kind=="narrow" else None)


def track_summary(state,pose,profile,track_id):
    x,y,vx,vy=state
    c,s=math.cos(pose[2]),math.sin(pose[2])
    def rotate(a,b):
        return [round(c*a+s*b,3), round(-s*a+c*b,3)]
    xy=rotate(x-pose[0],y-pose[1])
    velocity=rotate(vx,vy)
    lateral="向右" if velocity[1]<-.15 else "向左" if velocity[1]>.15 else "横向变化小"
    longitudinal="迎面接近" if velocity[0]<-.15 else "远离" if velocity[0]>.15 else "纵向变化小"
    # Aligned symmetric map, assuming the pedestrian retains its current lateral
    # position. These are upper bounds even for a point robot, not action labels.
    geometry={}
    if abs(velocity[1])>.15:
        t=-xy[1]/velocity[1]
        if 0<t<6 and xy[0]+t*velocity[0]>0:
            geometry.update(crosses_forward_axis_in_s=round(t,2),
                            crossing_x_m=round(xy[0]+t*velocity[0],2))
    if profile["topology"]=="narrow":
        half=profile["min_width_m"]/2
        limits={"left":round(half-y,3),"right":round(half+y,3)}
        geometry=dict(side_by_side_upper_bound_m_if_y_unchanged=limits,
                      insufficient_space=[k for k,v in limits.items() if v<.65]
                      if pose[0]<profile["bottleneck_x"]<=x else [])
    return dict(profile,**geometry,track_id=track_id,xy_m=xy,velocity_m_s=velocity,
                motion=longitudinal+"，"+lateral,
                predicted_xy_1_2_3s=[[round(a+t*b,2) for a,b in zip(xy,velocity)] for t in (1,2,3)])


def descriptor_topology(track):
    xy,velocity=track["xy_m"],track["velocity_m_s"]
    if (len(xy)!=2 or len(velocity)!=2 or track["topology"] not in ("hall","intersection","narrow")
            or not all(type(v) in (int,float) and math.isfinite(v) for v in [*xy,*velocity])
            or not 0<track["min_width_m"]<10 or math.hypot(*velocity)>1.5
            or type(track["track_id"])!=int or track["track_id"]<=0):
        raise ValueError("invalid track state")
    vx,vy=velocity
    motion=("cross_right" if vy<0 else "cross_left") if abs(vy)>.2 else (
        "approaching" if vx<-.18 else "receding" if vx>.18 else "stationary")
    return "%s %.2fm %s %s"%(track["topology"],track["min_width_m"],motion,
                             "front" if xy[0]>0 else "behind")


def compatible(name,track):
    if name in ("KEEP_LEFT","KEEP_RIGHT") and name[5:].lower() in track.get("insufficient_space",[]):
        return False
    if name=="YIELD_BEHIND":
        return track["topology"]=="intersection" and abs(track["velocity_m_s"][1])>.15
    if name=="WAIT_OUTSIDE_DOOR":
        return track["topology"]=="narrow" and track["xy_m"][0]>0 and track["velocity_m_s"][0]<.15
    return name in ("KEEP_LEFT","KEEP_RIGHT","SLOW_STRAIGHT")


def wait_polygon(name,state,profile):
    """Short stopping line before a constriction, or a swept lateral strip."""
    x,y,vx,vy=state
    if name=="WAIT_OUTSIDE_DOOR":
        x=profile["bottleneck_x"]-.38
        x0,x1,y0,y1=x-.06,x+.06,-.52,.52
    elif name=="YIELD_BEHIND":
        x0,x1=x-.18,x+.18
        y0,y1=sorted((y,y+1.2*vy))
        y0-=.22
        y1+=.22
    else:
        raise ValueError("invalid wait geometry")
    return [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
