#!/usr/bin/env bash
set -u
source /opt/ros/noetic/setup.bash
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger LIBGL_ALWAYS_SOFTWARE=1
# 默认走 stage1.launch：主动轮 μ=0.8。可用 STAGE_WHEEL_MU / EXPERIMENT_WHEEL_MU 覆盖。
# 仅在需要候选差速插件时才另渲染临时 launch。
if [[ "${EXPERIMENT_DIFFDRIVE:-0}" == 1 ]]; then
  if [[ ! -f /workspace/plugin/libsocial_nav_diffdrive_candidate.so ]]; then
    echo 'experimental plugin missing' >&2; exit 1
  fi
  export GAZEBO_PLUGIN_PATH="/workspace/plugin:${GAZEBO_PLUGIN_PATH:-}"
  python3 /workspace/ros1_nav/diffdrive_experiment/render_candidate_launch.py >/tmp/stage1_candidate.launch || exit 1
  export STAGE1_LAUNCH_FILE=/tmp/stage1_candidate.launch
fi
for f in braking_trace.csv braking_cases.json; do
  if [[ -e "/workspace/output/$f" ]]; then echo "Refusing to overwrite $f" >&2; exit 1; fi
done
bash /workspace/ros1_nav/stage1_launch.sh >/tmp/braking_world.log 2>&1 & world=$!
watchdog=""
cleanup() {
  [[ -n "$watchdog" ]] && kill "$watchdog" 2>/dev/null || true
  kill "$world" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT
ready=0
for n in $(seq 1 90); do
  if rosservice list 2>/dev/null | grep -qx '/gazebo/get_model_state'; then ready=1; break; fi
  kill -0 "$world" 2>/dev/null || break
  sleep 1
done
if [[ "$ready" != 1 ]]; then tail -n 50 /tmp/braking_world.log; exit 1; fi
python3 /workspace/ros1_nav/base_watchdog.py >/tmp/braking_watchdog.log 2>&1 & watchdog=$!
rc=0
python3 -u /workspace/ros1_nav/diagnose_braking.py || rc=$?
cp /tmp/braking_world.log /workspace/output/world.log 2>/dev/null || true
cp /tmp/braking_watchdog.log /workspace/output/watchdog.log 2>/dev/null || true
if [[ "$rc" != 0 ]]; then tail -n 80 /tmp/braking_world.log; fi
exit "$rc"
