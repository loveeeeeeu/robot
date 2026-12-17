#!/usr/bin/env bash
# Capture one RGB from Stage2 mesh human world for YOLO checks.
set -u
source /opt/ros/noetic/setup.bash
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger LIBGL_ALWAYS_SOFTWARE=1
export STAGE1_LAUNCH_FILE="${STAGE1_LAUNCH_FILE:-/workspace/ros1_nav/stage2.launch}"
if [[ "${STAGE3B_CAMERA_PROP:-false}" == true ]]; then
  python3 /workspace/ros1_nav/render_photo_scene.py >/tmp/pose.launch || exit 1
  export STAGE1_LAUNCH_FILE=/tmp/stage3b_photo_base.launch
fi
if [[ -e /workspace/output/rgb.png ]]; then echo 'Refusing to overwrite rgb.png' >&2; exit 1; fi
bash /workspace/ros1_nav/stage1_launch.sh >/tmp/stage2_capture_world.log 2>&1 & world=$!
cleanup() { kill "$world" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT
ready=0
for n in $(seq 1 90); do
  if rosservice list 2>/dev/null | grep -qx '/gazebo/get_model_state'; then ready=1; break; fi
  kill -0 "$world" 2>/dev/null || break
  sleep 1
done
if [[ "$ready" != 1 ]]; then cat /tmp/stage2_capture_world.log; exit 1; fi
sleep 3
python3 -u /workspace/ros1_nav/capture_one_rgb.py
