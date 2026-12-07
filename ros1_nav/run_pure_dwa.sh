#!/usr/bin/env bash
# 仅用于无界面仿真对照；本进程不提供独立激光安全仲裁。
set -u
source /opt/ros/noetic/setup.bash
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger LIBGL_ALWAYS_SOFTWARE=1
bash /workspace/ros1_nav/stage1_launch.sh >/tmp/stage1_pure_world.log 2>&1 &
world_pid=$!
watchdog_pid=""
cleanup() {
    [[ -n "$watchdog_pid" ]] && kill "$watchdog_pid" 2>/dev/null || true
    kill "$world_pid" 2>/dev/null || true
    wait 2>/dev/null || true
}
trap cleanup EXIT
ready=0
for ((n=0; n<90; n++)); do
    if rosservice list 2>/dev/null | grep -qx '/gazebo/get_model_state'; then ready=1; break; fi
    if ! kill -0 "$world_pid" 2>/dev/null; then break; fi
    sleep 1
done
if [[ "$ready" != 1 ]]; then cat /tmp/stage1_pure_world.log; exit 1; fi
python3 /workspace/ros1_nav/base_watchdog.py _input_topic:=/cmd_vel_nav >/tmp/pure_watchdog.log 2>&1 &
watchdog_pid=$!
python3 -u /workspace/ros1_nav/accept_pure_dwa.py /workspace/output
result=$?
if [[ "$result" != 0 ]]; then tail -n 100 /tmp/stage1_pure_world.log; fi
exit "$result"
