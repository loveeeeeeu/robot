#!/usr/bin/env bash
set -eu
source /opt/ros/noetic/setup.bash
if [[ -n "${SOCIAL_NAV_CATKIN_SETUP:-}" ]]; then source "$SOCIAL_NAV_CATKIN_SETUP"; fi
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger LIBGL_ALWAYS_SOFTWARE=1
Xvfb :99 -screen 0 1024x768x24 -nolisten tcp -ac >/tmp/xvfb.log 2>&1 &
for attempt in $(seq 1 50); do
  if [[ -S /tmp/.X11-unix/X99 ]]; then break; fi
  sleep 0.1
done
if [[ ! -S /tmp/.X11-unix/X99 ]]; then cat /tmp/xvfb.log; exit 1; fi
export DISPLAY=:99
exec roslaunch "${STAGE1_LAUNCH_FILE:-/workspace/ros1_nav/stage1.launch}"
