#!/usr/bin/env bash
# 在 osrf/ros:noetic-desktop-full 容器中检查 ROS 与无界面 Gazebo；不验证导航。
set -u
source /opt/ros/noetic/setup.bash
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1
export GAZEBO_MODEL_DATABASE_URI=""
roslaunch gazebo_ros empty_world.launch gui:=false >/tmp/social_nav_gazebo.log 2>&1 &
launch_pid=$!
trap 'kill "$launch_pid" 2>/dev/null || true; wait "$launch_pid" 2>/dev/null || true' EXIT
ready=0
for ((n=0; n<60; n++)); do
    if rosservice list 2>/dev/null | grep -qx '/gazebo/get_model_state'; then
        ready=1
        break
    fi
    if ! kill -0 "$launch_pid" 2>/dev/null; then break; fi
    sleep 1
done
if [[ "$ready" != 1 ]]; then
    cat /tmp/social_nav_gazebo.log
    echo "Gazebo service not ready" >&2
    exit 1
fi
echo "ROS_DISTRO=$(rosparam get /rosdistro)"
echo "Gazebo service: /gazebo/get_model_state"
if ! timeout 15 rostopic echo -n 1 /clock; then
    echo "No simulation clock received" >&2
    exit 1
fi
echo "Headless empty world started; no navigation or robot has been tested."
