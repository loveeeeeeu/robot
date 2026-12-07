"""Emit a launch file that uses the friction-aware robot renderer.

stage1.launch / stage2.launch already default to the renderer; this helper remains
for one-off candidate-plugin trials that still want an explicit temporary launch.
"""
from pathlib import Path
import os

src = os.environ.get("STAGE_LAUNCH_SOURCE", "/workspace/ros1_nav/stage1.launch")
source = Path(src).read_text(encoding="utf-8")
old_variants = (
    'command="$(find xacro)/xacro --inorder /workspace/ros1_nav/burger_rgbd.urdf.xacro"',
    'command="python3 /workspace/ros1_nav/diffdrive_experiment/render_candidate_robot.py"',
)
new = 'command="python3 /workspace/ros1_nav/diffdrive_experiment/render_candidate_robot.py"'
replaced = False
for old in old_variants:
    if source.count(old) == 1:
        source = source.replace(old, new)
        replaced = True
        break
if not replaced:
    raise RuntimeError("expected exactly one robot description command")
print(source)
