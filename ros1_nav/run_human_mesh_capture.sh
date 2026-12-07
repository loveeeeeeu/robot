#!/usr/bin/env bash
set -u
source /opt/ros/noetic/setup.bash
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger LIBGL_ALWAYS_SOFTWARE=1
if [[ -e /workspace/output/mesh_rgb.png ]]; then echo 'Refusing to overwrite mesh image' >&2; exit 1; fi
if [[ "${EXPERIMENT_ACTOR:-0}" == 1 ]]; then
  python3 /workspace/ros1_nav/render_human_actor_launch.py >/tmp/mesh_experiment.launch || exit 1
else
  python3 /workspace/ros1_nav/render_human_mesh_launch.py >/tmp/mesh_experiment.launch || exit 1
fi
export STAGE1_LAUNCH_FILE=/tmp/mesh_experiment.launch
bash /workspace/ros1_nav/stage1_launch.sh >/tmp/mesh_world.log 2>&1 & world=$!
cleanup() { kill "$world" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT
ready=0
for n in $(seq 1 90); do
  if rosservice list 2>/dev/null | grep -qx '/gazebo/get_model_state'; then ready=1; break; fi
  kill -0 "$world" 2>/dev/null || break
  sleep 1
done
if [[ "$ready" != 1 ]]; then tail -n 50 /tmp/mesh_world.log; exit 1; fi
rc=0
python3 -u /workspace/ros1_nav/capture_mesh_scene.py || rc=$?
cp /tmp/mesh_world.log /workspace/output/world.log 2>/dev/null || true
if [[ "$rc" != 0 ]]; then tail -n 50 /tmp/mesh_world.log; fi
exit "$rc"
