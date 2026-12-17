#!/usr/bin/env bash
set -u
source /opt/ros/noetic/setup.bash
source /workspace/social_build/devel/setup.bash
export SOCIAL_NAV_CATKIN_SETUP=/workspace/social_build/devel/setup.bash
export STAGE1_LAUNCH_FILE=/workspace/ros1_nav/stage3b_sim.launch
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger LIBGL_ALWAYS_SOFTWARE=1
case "${STAGE3B_TRIAL:-pure}" in
  photo*) if [[ "${STAGE3B_TRIAL:-pure}" == photo_wall ]]; then export PHOTO_WALL=1; fi
          python3 /workspace/ros1_nav/render_photo_scene.py >/tmp/stage3b_photo.launch || exit 1
          export STAGE1_LAUNCH_FILE=/tmp/stage3b_photo.launch ;;
esac
if [[ -e /workspace/output/path_result.json ]]; then echo 'Refusing overwrite' >&2; exit 1; fi
bash /workspace/ros1_nav/stage1_launch.sh >/tmp/path_world.log 2>&1 & world=$!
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
if [[ "$ready" != 1 ]]; then tail -n 60 /tmp/path_world.log; exit 1; fi
if [[ "${STAGE3B_TRIAL:-pure}" == pure || "${STAGE3B_TRIAL:-pure}" == photo_pure ]]; then
  python3 /workspace/ros1_nav/base_watchdog.py _input_topic:=/cmd_vel_nav >/tmp/path_watchdog.log 2>&1 & watchdog=$!
else
  python3 /workspace/ros1_nav/base_watchdog.py >/tmp/path_watchdog.log 2>&1 & watchdog=$!
  python3 /workspace/ros1_nav/arbiter_node.py _social_hold_enabled:=true >/tmp/path_arbiter.log 2>&1 & arbiter=$!
fi
python3 /workspace/ros1_nav/social_projection.py >/tmp/path_projection.log 2>&1 & projector=$!
rc=0
python3 -u /workspace/ros1_nav/accept_stage3b_path.py || rc=$?
for name in world projection arbiter; do cp "/tmp/path_${name}.log" "/workspace/output/${name}.log" 2>/dev/null || true; done
if [[ "$rc" != 0 ]]; then tail -n 40 /tmp/path_world.log; tail -n 20 /tmp/path_projection.log; fi
exit "$rc"
