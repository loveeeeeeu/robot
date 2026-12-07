#!/usr/bin/env bash
# 在隔离容器中运行完整的第 1 步仿真验收；不要连接实机。
set -u
source /opt/ros/noetic/setup.bash
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger LIBGL_ALWAYS_SOFTWARE=1
for output in sensor_probe.json rgb.png acceptance.json trace.csv; do
    if [[ -e "/workspace/output/$output" ]]; then echo "Refusing to overwrite $output" >&2; exit 1; fi
done
bash /workspace/ros1_nav/stage1_launch.sh >/tmp/stage1_world.log 2>&1 &
world_pid=$!
watchdog_pid=""
arbiter_pid=""
cleanup() {
    [[ -n "$arbiter_pid" ]] && kill "$arbiter_pid" 2>/dev/null || true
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
if [[ "$ready" != 1 ]]; then cat /tmp/stage1_world.log; exit 1; fi
python3 /workspace/ros1_nav/base_watchdog.py >/tmp/stage1_watchdog.log 2>&1 &
watchdog_pid=$!
python3 /workspace/ros1_nav/arbiter_node.py >/tmp/stage1_arbiter.log 2>&1 &
arbiter_pid=$!
probe_rc=0
python3 /workspace/ros1_nav/probe_sensors.py || probe_rc=$?
accept_rc=1
if [[ "$probe_rc" == 0 ]]; then
    accept_rc=0
    python3 -u /workspace/ros1_nav/accept_stage1.py || accept_rc=$?
fi
[[ -f /tmp/stage1_sensor_probe.json ]] && cp /tmp/stage1_sensor_probe.json /workspace/output/sensor_probe.json
[[ -f /tmp/stage1_rgb.png ]] && cp /tmp/stage1_rgb.png /workspace/output/rgb.png
[[ -f /tmp/stage1_acceptance.json ]] && cp /tmp/stage1_acceptance.json /workspace/output/acceptance.json
[[ -f /tmp/stage1_trace.csv ]] && cp /tmp/stage1_trace.csv /workspace/output/trace.csv
if [[ "$probe_rc" != 0 || "$accept_rc" != 0 ]]; then
    echo "验收失败；查看输出及容器日志。" >&2
    tail -n 60 /tmp/stage1_world.log
    tail -n 40 /tmp/stage1_arbiter.log
    exit 1
fi
echo "第 1 步仿真验收完成。"
