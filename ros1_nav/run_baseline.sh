#!/usr/bin/env bash
set -u
source /opt/ros/noetic/setup.bash
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger
roslaunch /workspace/ros1_nav/corridor.launch >/tmp/corridor.log 2>&1 &
launch_pid=$!
trap 'kill "$launch_pid" 2>/dev/null || true; wait "$launch_pid" 2>/dev/null || true' EXIT
ready=0
for ((n=0; n<90; n++)); do
    if rosservice list 2>/dev/null | grep -qx '/gazebo/get_model_state'; then ready=1; break; fi
    if ! kill -0 "$launch_pid" 2>/dev/null; then break; fi
    sleep 1
done
if [[ "$ready" != 1 ]]; then
    cat /tmp/corridor.log
    echo "Gazebo service not ready" >&2
    exit 1
fi
python3 /workspace/ros1_nav/send_goal.py /workspace/output/result.json
result=$?
if [[ "$result" != 0 ]]; then tail -n 120 /tmp/corridor.log; fi
exit "$result"
