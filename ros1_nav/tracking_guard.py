"""Conservative single-person A1 geometry refresh; ROS-independent checks."""
import math


def bounded_refresh_ttl(semantic_frame_mono, now_mono, *, semantic_limit=6.0, zone_ttl=2.5):
    remaining = float(semantic_frame_mono) + semantic_limit - float(now_mono)
    if not math.isfinite(remaining) or remaining <= 0:
        return 0.0
    return min(zone_ttl, remaining)


def refresh_allowed(anchor, observation, now_mono, now_sim, *, max_semantic_age=6.0,
                    max_frame_age=1.0, max_displacement=.25, max_yaw_change=math.pi / 6):
    try:
        frame_mono, frame_sim = float(observation["frame_mono_ts"]), float(observation["frame_sim_ts"])
        if not (0 <= now_mono - frame_mono <= max_frame_age and 0 <= now_sim - frame_sim <= max_frame_age):
            return False, "stale_frame"
        if not 0 <= now_mono - float(anchor["semantic_frame_mono"]) <= max_semantic_age:
            return False, "semantic_expired"
        if (observation.get("frame_id") == anchor.get("last_frame_id") or
                observation.get("person_count") != 1 or observation.get("cache_gate") is not None or
                observation.get("clip_top1") != anchor.get("clip_top1") or
                observation.get("clip_top1") in ("空走廊", "行人举手停止")):
            return False, "scene_or_frame_mismatch"
        person, prior = observation["person_xy"], anchor["person_xy"]
        values = [*person, *prior, observation["robot_yaw"], anchor["robot_yaw"], frame_mono, frame_sim]
        if len(person) != 2 or len(prior) != 2 or not all(math.isfinite(float(v)) for v in values):
            return False, "invalid_geometry"
        if math.hypot(person[0] - prior[0], person[1] - prior[1]) > max_displacement:
            return False, "person_moved_or_identity_changed"
        dyaw = math.atan2(math.sin(observation["robot_yaw"] - anchor["robot_yaw"]),
                          math.cos(observation["robot_yaw"] - anchor["robot_yaw"]))
        if abs(dyaw) > max_yaw_change:
            return False, "view_rotated"
        return True, "matched"
    except (KeyError, TypeError, ValueError, OverflowError):
        return False, "invalid_observation"
