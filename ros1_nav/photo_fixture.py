"""Stage the stock Gazebo actor holding a camera. Generated files stay in /tmp."""
import xml.etree.ElementTree as ET
import numpy as np


def raise_arms(actor, stop_gesture=False):
    tree = ET.parse("/usr/share/gazebo-11/media/models/stand.dae")
    ET.register_namespace("", tree.getroot().tag[1:].split("}")[0])
    arrays = {e.get("id").split("_pose_matrix")[0].split("_")[-1]: e for e in tree.iter()
              if e.tag.endswith("float_array") and e.get("id", "").endswith("pose_matrix-output-array")}

    def pose(node, parent):
        key = node.get("id")
        if key in arrays:
            array = arrays[key]
            local = np.array(array.text.split()[:16], float).reshape(4, 4)
            world = parent @ local
            bones = ("RightArm","RightForeArm","RightHand") if stop_gesture else (
                "LeftArm", "RightArm", "LeftForeArm", "RightForeArm")
            if key in bones:
                sign = 1 if key.startswith("Left") else -1
                target = np.array([.245, sign*.19, 1.15] if "Fore" not in key else [.347, sign*.099, 1.343])
                if stop_gesture:
                    target = np.array({"RightArm":[.12,-.47,1.36],
                                       "RightForeArm":[.21,-.48,1.78],
                                       "RightHand":[.22,-.48,2.02]}[key])
                # Align the bone's longitudinal axis, preserving length and twist.
                a = world[:3, 1].copy()
                a /= np.linalg.norm(a)
                b = target - world[:3, 3]
                b /= np.linalg.norm(b)
                x,y,z = np.cross(a, b)
                k = np.array([[0,-z,y], [z,0,-x], [-y,x,0]])
                world[:3,:3] = (np.eye(3) + k + k@k / (1 + a@b)) @ world[:3,:3]
                local = np.linalg.solve(parent, world)
            array.text = (" ".join("%.8f" % v for v in local.ravel()) + " ") * (int(array.get("count"))//16)
            parent = world
        for child in node:
            pose(child, parent)

    pose(tree.getroot(), np.eye(4))
    tree.write("/tmp/photograph.dae", encoding="utf-8", xml_declaration=True)
    actor.find("animation/filename").text = "file:///tmp/photograph.dae"


def add_camera(world, x, y):
    model = ET.SubElement(world, "model", name="camera_prop")
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = "%s %s 1.425 0 0 0" % (x, y+.375)
    link = ET.SubElement(model, "link", name="camera")
    for name, pose, shape, color in [
        ("body", "0 0 0 0 0 0", "<box><size>.23 .12 .155</size></box>", ".05 .05 .055 1"),
        ("finder", "0 -.01 .09 0 0 0", "<box><size>.10 .10 .05</size></box>", ".12 .12 .12 1"),
        ("lens", "0 .14 0 1.5708 0 0", "<cylinder><radius>.075</radius><length>.20</length></cylinder>", ".07 .07 .08 1"),
        ("ring", "0 .2 0 1.5708 0 0", "<cylinder><radius>.077</radius><length>.016</length></cylinder>", ".7 .1 .05 1")]:
        link.append(ET.fromstring('<visual name="%s"><pose>%s</pose><geometry>%s</geometry>'
                                  '<material><ambient>%s</ambient><diffuse>%s</diffuse></material></visual>'
                                  % (name, pose, shape, color, color)))
