"""Keep stage1 world unchanged except the static person's visual mesh."""
from pathlib import Path

source = Path("/workspace/ros1_nav/stage1.launch").read_text(encoding="utf-8")
old = "/workspace/ros1_nav/human.sdf"
new = "/workspace/ros1_nav/human_mesh_experiment.sdf"
if source.count(old) != 1:
    raise RuntimeError("expected exactly one human SDF path")
print(source.replace(old, new))
