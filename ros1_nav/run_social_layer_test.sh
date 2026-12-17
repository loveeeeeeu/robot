#!/usr/bin/env bash
set -u
source /opt/ros/noetic/setup.bash
source /workspace/social_build/devel/setup.bash
export SOCIAL_NAV_CATKIN_SETUP=/workspace/social_build/devel/setup.bash
export STAGE1_LAUNCH_FILE=/workspace/ros1_nav/stage3b_sim.launch
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger LIBGL_ALWAYS_SOFTWARE=1
if [[ -e /workspace/output/social_layer_result.json ]]; then echo 'Refusing overwrite' >&2; exit 1; fi
bash /workspace/ros1_nav/stage1_launch.sh >/tmp/social_world.log 2>&1 & world=$!
watchdog=""; arbiter=""; projector=""
cleanup() {
  for pid in "$projector" "$arbiter" "$watchdog" "$world"; do [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT
ready=0
for n in $(seq 1 90); do
  if rosservice list 2>/dev/null | grep -qx '/gazebo/get_model_state'; then ready=1; break; fi
  kill -0 "$world" 2>/dev/null || break
  sleep 1
done
if [[ "$ready" != 1 ]]; then tail -n 80 /tmp/social_world.log; exit 1; fi
python3 /workspace/ros1_nav/base_watchdog.py >/tmp/social_watchdog.log 2>&1 & watchdog=$!
python3 /workspace/ros1_nav/arbiter_node.py >/tmp/social_arbiter.log 2>&1 & arbiter=$!
python3 /workspace/ros1_nav/social_projection.py >/tmp/social_projection.log 2>&1 & projector=$!
rc=0
python3 -u /workspace/ros1_nav/accept_social_layer.py || rc=$?
cp /tmp/social_world.log /workspace/output/world.log 2>/dev/null || true
cp /tmp/social_projection.log /workspace/output/projection.log 2>/dev/null || true
cp /tmp/social_arbiter.log /workspace/output/arbiter.log 2>/dev/null || true
if [[ "$rc" != 0 ]]; then tail -n 50 /tmp/social_world.log; tail -n 30 /tmp/social_projection.log; fi
exit "$rc"
