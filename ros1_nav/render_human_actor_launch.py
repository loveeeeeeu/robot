"""Experimental human actor visual with the unchanged separate collision body."""
from pathlib import Path
import xml.etree.ElementTree as ET

world = ET.parse("/workspace/ros1_nav/corridor.world")
actor = ET.fromstring('''<actor name="pedestrian_visual">
  <pose>1.5 -0.25 0 0 0 3.14159265</pose>
  <skin><filename>file:///usr/share/gazebo-11/media/models/walk.dae</filename><scale>1.0</scale></skin>
  <animation name="standing"><filename>file:///usr/share/gazebo-11/media/models/stand.dae</filename><scale>1.0</scale></animation>
  <script><loop>true</loop><delay_start>0</delay_start><auto_start>true</auto_start>
    <trajectory id="0" type="standing"><waypoint><time>0</time><pose>1.5 -0.25 0 0 0 3.14159265</pose></waypoint>
    <waypoint><time>10</time><pose>1.5 -0.25 0 0 0 3.14159265</pose></waypoint></trajectory>
  </script>
</actor>''')
world.getroot().find("world").append(actor)
world.write("/tmp/corridor_actor.world", encoding="utf-8", xml_declaration=True)
launch = Path("/workspace/ros1_nav/stage1.launch").read_text(encoding="utf-8")
for old, new in (("/workspace/ros1_nav/corridor.world", "/tmp/corridor_actor.world"),
                 ("/workspace/ros1_nav/human.sdf", "/workspace/ros1_nav/human_collision_only.sdf")):
    if launch.count(old) != 1:
        raise RuntimeError("expected one launch occurrence of " + old)
    launch = launch.replace(old, new)
print(launch)
