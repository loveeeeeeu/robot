"""Only the simulator knows the trajectory. Never imported by perception or arbitration."""
import os
import xml.etree.ElementTree as ET

START = 11.
X, Y, END = 3.05, .32, -.7
LAYOUT = os.environ.get("STAGE3C_LAYOUT","oncoming")
progress_trigger = os.environ.get("STAGE3C_DOOR_CONFLICT")=="true"
if LAYOUT=="crossing":
    X,Y,END,START=2.3,2.32,-2.3,5.
elif LAYOUT=="door":
    Y,START=0.,6.
    X=float(os.environ.get("STAGE3C_DOOR_START_X","3.05"))
    if progress_trigger:
        START=.05
    if not 3.05<=X<=(4.75 if progress_trigger else 4.3):
        raise ValueError("start outside door approach")
elif LAYOUT!="oncoming":
    raise ValueError("unknown layout")
SPEED = float(os.environ.get("STAGE3C_SPEED",".5"))
if not .4 <= SPEED <= .6:
    raise ValueError("expected 0.4 to 0.6 m/s")


def position(sim):
    return max(END,(Y if LAYOUT=="crossing" else X)-max(0.,sim-START)*SPEED)


def walls_for_scene(walls):
    """Return the same wall boxes for rendering and occupancy sampling."""
    boxes = []
    if LAYOUT=="door":
        for sign in (-1,1):
            boxes.append((1.95,sign*.8625,.18,.675))
    elif LAYOUT=="crossing":
        link = walls.find("link")
        for node in list(link):
            if node.get("name") in ("north","south"):
                link.remove(node)
        for sign in (-1,1):
            boxes.extend([(.25,sign*1.25,2.5,.10),(4.05,sign*1.25,1.9,.10),
                          (1.45,sign*2.0,.1,1.6),(3.15,sign*2.0,.1,1.6),
                          (2.3,sign*2.75,1.8,.1)])
    for i,(x,y,w,h) in enumerate(boxes):
        for tag in ("collision","visual"):
            obj=ET.SubElement(walls.find("link"),tag,name="partition_%d"%i)
            ET.SubElement(obj,"pose").text="%g %g 1 0 0 0"%(x,y)
            ET.SubElement(ET.SubElement(ET.SubElement(obj,"geometry"),"box"),"size").text="%g %g 2"%(w,h)
    def occupied(x,y):
        if LAYOUT=="crossing":
            return not (-1<x<5 and (abs(y)<1.2 or (1.5<x<3.1 and abs(y)<2.7)))
        return x<=-1 or x>=5 or abs(y)>=1.2 or any(
            abs(x-cx)<=w/2 and abs(y-cy)<=h/2 for cx,cy,w,h in boxes)
    return occupied


def configure(actor):
    if progress_trigger:
        if LAYOUT!="door":
            raise ValueError("progress trigger requires doorway")
        actor.find("script/auto_start").text="false"
        plugin=ET.SubElement(actor,"plugin",name="door_trigger",filename="/door/libdoor_trigger.so")
        ET.SubElement(plugin,"trigger_x").text=".25"
    traj = actor.find("script/trajectory")
    traj.clear()
    traj.attrib.update(id="0",type="standing")
    actor.find("script/loop").text = "false"
    def pose(t):
        if LAYOUT=="crossing":
            return "%f %f 0 0 0 -1.57079633"%(X,position(t))
        x = position(t)
        # Walk through the doorway first, then move aside in the wider hall.
        y = min(.86,max(0.,1.55-x)*.85) if LAYOUT=="door" else Y
        if progress_trigger:
            # Leave the single lane, then step aside in the open hall.
            y=min(.86,max(0.,1.72-x)*1.45)
        return "%f %f 0 0 0 3.14159265"%(x,y)
    actor.find("pose").text = pose(0.)
    end = START+((Y if LAYOUT=="crossing" else X)-END)/SPEED
    prefix=[0] if progress_trigger else [0,START-1,START-.1]
    for t in prefix+[START+(end-START)*k/80 for k in range(81)]+[end+.1,end+1,180]:
        wp = ET.SubElement(traj,"waypoint")
        ET.SubElement(wp,"time").text=str(t)
        ET.SubElement(wp,"pose").text=pose(t)
    return X,Y


if __name__=="__main__":
    import rospy
    from gazebo_msgs.msg import ModelState, ModelStates
    rospy.init_node("oncoming_collision")
    pub = rospy.Publisher("/gazebo/set_model_state",ModelState,queue_size=1)
    state = ModelState(model_name="static_person",reference_frame="world")
    state.pose.orientation.w = 1.
    # Keep the laser body centred on the animated actor, including body sway.
    position_xy = None
    def actor_pose(msg):
        global position_xy
        if "pedestrian_visual" in msg.name:
            p = msg.pose[msg.name.index("pedestrian_visual")].position
            # Inactive Gazebo actors report the origin before their first
            # animation update. Keep the spawned body at its initial pose.
            if progress_trigger and position_xy is None and abs(p.x-X)>.15:
                return
            position_xy = (p.x,p.y)
    rospy.Subscriber("/gazebo/model_states",ModelStates,actor_pose,queue_size=1)
    rate = rospy.Rate(50)
    while not rospy.is_shutdown():
        t = rospy.Time.now().to_sec()
        if position_xy is not None:
            state.pose.position.x,state.pose.position.y = position_xy
            pub.publish(state)
        rate.sleep()
