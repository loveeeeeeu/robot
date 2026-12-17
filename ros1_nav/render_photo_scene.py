"""Generate an isolated two-person corridor fixture from existing simulation assets."""
from pathlib import Path
import copy
import os
import xml.etree.ElementTree as ET

root = ET.parse("/workspace/ros1_nav/corridor_actor.world")
world = root.getroot().find("world")
single = os.environ.get("STAGE3B_OPEN_CORRIDOR") == "true"
for model in list(world.findall("model")):
    if model.get("name") == "static_obstacle":
        world.remove(model)
actor = world.find("actor")
if actor is None:
    raise RuntimeError("expected existing actor")
subject = copy.deepcopy(actor)
subject.set("name", "subject_visual")
half_width = 1.2 if single else 1.75
walls = next(m for m in world.findall("model") if m.get("name") == "corridor_walls")
for obj in walls.findall("./link/collision") + walls.findall("./link/visual"):
    if single:
        break
    name = obj.get("name")
    if name in ("north", "south"):
        obj.find("pose").text = "2 %s 0.5 0 0 0" % (1.8 if name == "north" else -1.8)
    elif name in ("east", "west"):
        obj.find("./geometry/box/size").text = "0.1 3.7 1"
photographer_y = -1.53 if os.environ.get("PHOTO_WALL") == "1" else -.5
if single:
    photographer_y = -.25
posed = not single and os.environ.get("STAGE3B_CAMERA_PROP") == "true"
x_pos, subject_y = (1.53, .35) if posed else (1.5, .2)
if single and os.environ.get("STAGE3C_PROBE_FIXTURE")=="true":
    x_pos,photographer_y=2.4,.12
if single and os.environ.get("STAGE3C_GESTURE")=="true":
    from photo_fixture import raise_arms
    x_pos, photographer_y = 2.1, 0.
    raise_arms(actor,stop_gesture=True)
if posed:
    from photo_fixture import raise_arms, add_camera
    photographer_y = -1.19 if os.environ.get("PHOTO_WALL") == "1" else -.5
    raise_arms(actor)
    add_camera(world, x_pos, photographer_y)
for node, y in ((actor, photographer_y), (subject, subject_y)):
    yaw = (1.570796 if node is actor else -1.570796) if posed else 3.14159265
    pose = "%s %s 0 0 0 %s" % (x_pos, y, yaw)
    node.find("pose").text = pose
    for waypoint in node.findall("./script/trajectory/waypoint/pose"):
        waypoint.text = pose
occupied = None
if os.environ.get("STAGE3C_ONCOMING")=="true":
    from oncoming_scene import configure, walls_for_scene
    occupied = walls_for_scene(walls)
    x_pos,photographer_y = configure(actor)
elif not single:
    world.append(subject)
root.write("/tmp/stage3b_photo.world", encoding="utf-8", xml_declaration=True)

# Match the world exactly: the stage-2 fixed box is deliberately removed for this test.
width, height, resolution, ox, oy = 160, 80, .05, -2.0, -2.0
if os.environ.get("STAGE3C_LAYOUT")=="crossing":
    height,oy=120,-3.
pixels = bytearray()
for row in range(height):
    y = oy + (height - 1 - row + .5) * resolution
    for col in range(width):
        x = ox + (col + .5) * resolution
        blocked = occupied(x,y) if occupied else x <= -1 or x >= 5 or abs(y) >= half_width
        pixels.append(0 if blocked else 254)
Path("/tmp/stage3b_photo.pgm").write_bytes(("P5\n%d %d\n255\n" % (width, height)).encode("ascii") + pixels)
Path("/tmp/stage3b_photo.yaml").write_text("image: /tmp/stage3b_photo.pgm\nresolution: 0.05\norigin: [-2.0, %s, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"%oy, encoding="utf-8")

base = Path("/workspace/ros1_nav/stage2_actor.launch").read_text(encoding="utf-8")
if os.environ.get("STAGE3C_SEED"):
    seed=int(os.environ["STAGE3C_SEED"])
    if not 0<seed<2**31:
        raise ValueError("invalid Gazebo seed")
    base=base.replace('<arg name="world_name"', '<arg name="extra_gazebo_args" value="--seed %d"/>\n    <arg name="world_name"'%seed)
for old, new in (("/workspace/ros1_nav/corridor_actor.world", "/tmp/stage3b_photo.world"),
                 ("/workspace/ros1_nav/corridor.yaml", "/tmp/stage3b_photo.yaml"),
                 ("-x 1.50 -y -0.25 -z 0", "-x %.2f -y %.2f -z 0" % (x_pos, photographer_y))):
    if base.count(old) != 1:
        raise RuntimeError("unexpected base launch: " + old)
    base = base.replace(old, new)
subject_node = '<node pkg="gazebo_ros" type="spawn_model" name="spawn_subject" args="-sdf -file /workspace/ros1_nav/human_collision_only.sdf -model photo_subject -x 1.50 -y 0.20 -z 0"/>'
if not single:
    subject_node = subject_node.replace("-x 1.50 -y 0.20", "-x %.2f -y %.2f" % (x_pos, subject_y))
    base = base.replace("</launch>", subject_node + "\n</launch>")
Path("/tmp/stage3b_photo_base.launch").write_text(base, encoding="utf-8")
launch = Path("/workspace/ros1_nav/stage3b_sim.launch").read_text(encoding="utf-8")
if os.environ.get("STAGE3C_ONCOMING")=="true" and (
        os.environ.get("STAGE3C_AGENTS")=="true" or os.environ.get("STAGE3C_PURE")=="true"):
    # The crossing at x=2.3 m lies outside the original +/-1.5 m rolling window.
    launch=launch.replace("</launch>", """
  <param name="/move_base/local_costmap/width" value="6"/>
  <param name="/move_base/local_costmap/height" value="6"/>
</launch>""")
old = "/workspace/ros1_nav/stage2_actor.launch"
if launch.count(old) != 1:
    raise RuntimeError("unexpected social launch")
print(launch.replace(old, "/tmp/stage3b_photo_base.launch"))
