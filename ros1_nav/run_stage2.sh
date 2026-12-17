#!/usr/bin/env bash
# Gazebo-only stage 2 harness. Host service must already be running.
set -u
source /opt/ros/noetic/setup.bash
if [[ "${STAGE3C_ONCOMING:-false}" == true || "${STAGE3C_GESTURE:-false}" == true ]]; then
  export STAGE3B_SOCIAL_LAYER=true
fi
# Photo/open-corridor launches always declare SocialLayer plugins. Pure DWA still
# needs the shared library on the plugin path even when social marking is idle.
if [[ "${STAGE3B_SOCIAL_LAYER:-false}" == true
   || "${STAGE3B_PHOTO_SCENE:-false}" == true
   || "${STAGE3B_OPEN_CORRIDOR:-false}" == true ]]; then
  source /workspace/social_build/devel/setup.bash
  export SOCIAL_NAV_CATKIN_SETUP=/workspace/social_build/devel/setup.bash
fi
export ROS_HOSTNAME=localhost ROS_IP=127.0.0.1 no_proxy=localhost,127.0.0.1,host.docker.internal
export GAZEBO_MODEL_DATABASE_URI="" TURTLEBOT3_MODEL=burger LIBGL_ALWAYS_SOFTWARE=1
mkdir -p /workspace/output/ros_logs
export ROS_LOG_DIR=/workspace/output/ros_logs
if [[ "${STAGE3C_ONCOMING:-false}" == true ]]; then
  export STAGE3B_OPEN_CORRIDOR=true STAGE3B_CAMERA_PROP=true STAGE3B_SIM_JUDGE=true
  export STAGE3B_SOCIAL_LAYER=true STAGE2_TEST_ENABLED=false STAGE2_FEEDBACK_ENABLED=false
fi
# arms_down（默认）= 日常走廊自然垂手 actor；hand_up = 伸手网格，仅作手势停止专项场景。
case "${STAGE2_PERSON_POSE:-arms_down}" in
  arms_down) default_launch=/workspace/ros1_nav/stage2_actor.launch ;;
  hand_up) default_launch=/workspace/ros1_nav/stage2.launch ;;
  *) echo 'Invalid STAGE2_PERSON_POSE' >&2; exit 1 ;;
esac
export STAGE1_LAUNCH_FILE="${STAGE1_LAUNCH_FILE:-$default_launch}"
if [[ "${STAGE3B_SOCIAL_LAYER:-false}" == true ]]; then
  export STAGE1_LAUNCH_FILE=/workspace/ros1_nav/stage3b_sim.launch
fi
if [[ "${STAGE3B_PHOTO_SCENE:-false}" == true || "${STAGE3B_OPEN_CORRIDOR:-false}" == true ]]; then
  python3 /workspace/ros1_nav/render_photo_scene.py >/tmp/stage3b_photo_scene.launch || exit 1
  export STAGE1_LAUNCH_FILE=/tmp/stage3b_photo_scene.launch
fi
if [[ -e /workspace/output/client.jsonl ]]; then echo 'Refusing to overwrite client.jsonl' >&2; exit 1; fi
bash /workspace/ros1_nav/stage1_launch.sh >/tmp/stage2_world.log 2>&1 & world=$!
watchdog=""; arbiter=""; projector=""
cleanup() {
  [[ -n "${walker:-}" ]] && kill "$walker" 2>/dev/null || true
  [[ -n "$arbiter" ]] && kill "$arbiter" 2>/dev/null || true
  [[ -n "$projector" ]] && kill "$projector" 2>/dev/null || true
  [[ -n "$watchdog" ]] && kill "$watchdog" 2>/dev/null || true
  kill "$world" 2>/dev/null || true
  wait 2>/dev/null || true
  [[ -f /tmp/stage3b_projection.log ]] && cp /tmp/stage3b_projection.log /workspace/output/projection.log || true
  [[ -f /tmp/stage2_arbiter.log ]] && cp /tmp/stage2_arbiter.log /workspace/output/arbiter.log || true
  [[ -f /tmp/stage2_world.log ]] && cp /tmp/stage2_world.log /workspace/output/world.log || true
}
trap cleanup EXIT
ready=0
for n in $(seq 1 90); do
  if rosservice list 2>/dev/null | grep -qx '/gazebo/get_model_state'; then ready=1; break; fi
  kill -0 "$world" 2>/dev/null || break
  sleep 1
done
if [[ "$ready" != 1 ]]; then cat /tmp/stage2_world.log; exit 1; fi
if [[ "${STAGE3C_ONCOMING:-false}" == true ]]; then
  python3 /workspace/ros1_nav/oncoming_scene.py >/workspace/output/walker.log 2>&1 & walker=$!
fi
# 真实 Episode 前必须等宿主机 /health=ready（含 VLM 预热），避免冷启动污染数据。
cognition_url="${STAGE2_URL:-http://host.docker.internal:18765/decide}"
health_url="${cognition_url%/decide}/health"
if [[ "${STAGE2_ACCEPT:-mock}" == "real" ]]; then
  health_ok=0
  for n in $(seq 1 120); do
    code=$(curl -s -o /tmp/cognition_health.json -w '%{http_code}' "$health_url" || true)
    if [[ "$code" == "200" ]] && python3 -c "import json; print(json.load(open('/tmp/cognition_health.json')).get('status',''))" 2>/dev/null | grep -qx ready; then
      health_ok=1
      break
    fi
    sleep 1
  done
  if [[ "$health_ok" != 1 ]]; then
    echo "cognition /health not ready at $health_url" >&2
    cat /tmp/cognition_health.json 2>/dev/null || true
    exit 1
  fi
fi
python3 /workspace/ros1_nav/base_watchdog.py >/tmp/stage2_watchdog.log 2>&1 & watchdog=$!
if [[ "${STAGE3B_SOCIAL_LAYER:-false}" == true ]]; then
  python3 /workspace/ros1_nav/social_projection.py >/tmp/stage3b_projection.log 2>&1 & projector=$!
fi
episode="${STAGE2_EPISODE:-stage2-$(date +%s%N)}"
python3 /workspace/ros1_nav/arbiter_node.py _cognition_enabled:=true _test_enabled:="${STAGE2_TEST_ENABLED:-true}" \
  _cognition_url:="$cognition_url" \
  _cognition_feedback_url:="${STAGE2_FEEDBACK_URL:-${cognition_url%/decide}/feedback}" \
  _feedback_enabled:="${STAGE2_FEEDBACK_ENABLED:-true}" \
  _social_projection_enabled:="${STAGE3B_SOCIAL_LAYER:-false}" \
  _fast_projection_refresh:="${STAGE3B_FAST_REFRESH:-false}" \
  _photo_projection_enabled:="${STAGE3B_PHOTO_PROJECTION:-false}" \
  _simulation_social_judge_enabled:="${STAGE3B_SIM_JUDGE:-false}" \
  _social_hold_enabled:="${STAGE3B_SOCIAL_LAYER:-false}" \
  _cognition_log:=/workspace/output/client.jsonl _frame_output_dir:="${STAGE2_FRAME_DIR:-}" \
  _vlm_policy:="${STAGE2_VLM_POLICY:-combo}" \
  _vlm_min_interval_s:="${STAGE2_VLM_MIN_INTERVAL_S:-2.0}" \
  _vlm_reuse_fresh_s:="${STAGE2_VLM_REUSE_FRESH_S:-2.0}" \
  _vlm_reuse_stop:="${STAGE2_VLM_REUSE_STOP:-false}" \
  _vlm_strict_social_need:="${STAGE2_VLM_STRICT_SOCIAL:-true}" \
  _vlm_empty_reprobe_s:="${STAGE2_VLM_EMPTY_REPROBE_S:-6.0}" \
  _vlm_skip_untrusted_empty_reprobe:="${STAGE2_VLM_SKIP_UNTRUSTED_REPROBE:-true}" \
  _vlm_laser_reprobe_m:="${STAGE2_VLM_LASER_REPROBE_M:-1.2}" \
  _stop_require_evidence:="${STAGE2_STOP_REQUIRE_EVIDENCE:-true}" \
  _clear_on_no_social:="${STAGE2_CLEAR_ON_NO_SOCIAL:-true}" \
  _preemptive_slow_ttl_s:="${STAGE2_PREEMPTIVE_SLOW_TTL_S:-2.5}" \
  _stop_release_enabled:="${STAGE2_STOP_RELEASE:-true}" \
  _stop_release_wait_s:="${STAGE2_STOP_RELEASE_WAIT_S:-3.5}" \
  _stop_release_gesture_wait_s:="${STAGE2_STOP_RELEASE_GESTURE_WAIT_S:-12.0}" \
  _stop_release_gesture_cap:="${STAGE2_STOP_RELEASE_GESTURE_CAP:-0.04}" \
  _exec_window_min_s:="${STAGE2_EXEC_WINDOW_MIN_S:-2.0}" \
  _anomaly_proxemics_m:="${STAGE2_ANOMALY_PROXEMICS_M:-0.55}" \
  _stop_release_side_clear_m:="${STAGE2_STOP_RELEASE_SIDE_CLEAR_M:-0.45}" \
  _gate_max_mono_age:="${STAGE2_GATE_MAX_MONO_AGE:-3.0}" \
  _gate_static_mono_age:="${STAGE2_GATE_STATIC_MONO_AGE:-7.0}" \
  _gate_max_sim_age:="${STAGE2_GATE_MAX_SIM_AGE:-3.0}" \
  _gate_static_sim_age:="${STAGE2_GATE_STATIC_SIM_AGE:-7.0}" \
  _episode_id:="$episode" >/tmp/stage2_arbiter.log 2>&1 & arbiter=$!
rc=0
case "${STAGE2_ACCEPT:-mock}" in
  mock) accept=/workspace/ros1_nav/accept_stage2.py ;;
  real) accept=/workspace/ros1_nav/accept_stage2_real.py ;;
  projection_mock) accept=/workspace/ros1_nav/accept_stage3b_rgbd.py ;;
  projection_lease) accept=/workspace/ros1_nav/accept_stage3b_lease.py ;;
  projection_tracking) accept=/workspace/ros1_nav/accept_stage3b_tracking.py ;;
  photo_mock) accept=/workspace/ros1_nav/accept_stage3b_photo.py ;;
  goal_alignment) accept=/workspace/ros1_nav/accept_stage3b_goal.py ;;
  *) echo 'Invalid STAGE2_ACCEPT' >&2; exit 1 ;;
esac
python3 -u "$accept" || rc=$?
if [[ "$rc" != 0 ]]; then tail -n 80 /tmp/stage2_arbiter.log; fi
exit "$rc"
