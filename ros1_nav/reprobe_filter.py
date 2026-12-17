"""Conservative simulator-only filter for static-map returns during goal alignment."""
import math


def defer_final_approach(*, goal_distance, front_min, nav_v, odom_v, static, age):
    """Brief extra observation interval for a distant mapped wall just before rotation."""
    return (static is True and all(v is not None and math.isfinite(v)
            for v in (goal_distance, front_min, nav_v, odom_v, age))
            and 0 <= goal_distance < .2 and front_min >= .9
            and 0 <= nav_v <= .20 and -.03 <= odom_v <= .23 and 0 <= age < 1.5)


def should_suppress_alignment_reprobe(*, goal_distance, nav_v, odom_v, near_returns_static,
                                       goal_radius=0.35, speed_limit=0.03, turn_rate=None, front_min=None):
    """Unknown state fails open; never changes the independent physical safety layer."""
    vals = (goal_distance, nav_v, odom_v)
    if any(v is None or not math.isfinite(v) for v in vals):
        return False
    # DWA may still request a few cm/s while rotating within the goal tolerance.
    # Only account for this residual command when measured translation is low.
    rotating = (goal_distance < .1 and front_min is not None and math.isfinite(front_min)
                and front_min >= .9 and turn_rate is not None and math.isfinite(turn_rate)
                and abs(turn_rate) >= .15 and abs(nav_v) < .05)
    return (goal_distance >= 0 and goal_distance < goal_radius and (abs(nav_v) < speed_limit or rotating)
            and abs(odom_v) < speed_limit and near_returns_static is True)


def all_near_returns_match_static(scan, transform_xy_yaw, grid, threshold_m=1.2,
                                  half_angle=0.4, inflation_m=0.15):
    """Return None on missing/unknown evidence, False for any unmatched beam, True for all matched.

    Static-map overlap is only an approximation: an object against a wall may be indistinguishable.
    """
    if scan is None or grid is None or transform_xy_yaw is None:
        return None
    try:
        tx, ty, yaw = transform_xy_yaw
        info = grid.info
        q = info.origin.orientation
        if abs(q.x) > 1e-6 or abs(q.y) > 1e-6 or abs(q.z) > 1e-6 or abs(abs(q.w) - 1) > 1e-6:
            return None  # no silent use of a rotated map
        resolution = float(info.resolution)
        if not all(math.isfinite(v) for v in (tx, ty, yaw, resolution)) or resolution <= 0:
            return None
        width, height = int(info.width), int(info.height)
        if width <= 0 or height <= 0 or len(grid.data) != width * height:
            return None
        radius = int(math.ceil(inflation_m / resolution))
        hits = 0
        for i, distance in enumerate(scan.ranges):
            angle = (scan.angle_min + i * scan.angle_increment + math.pi) % (2 * math.pi) - math.pi
            if abs(angle) > half_angle or not math.isfinite(distance) or not (scan.range_min <= distance <= scan.range_max) or distance >= threshold_m:
                continue
            hits += 1
            x = tx + distance * math.cos(yaw + angle)
            y = ty + distance * math.sin(yaw + angle)
            mx = int(math.floor((x - info.origin.position.x) / resolution))
            my = int(math.floor((y - info.origin.position.y) / resolution))
            if mx < 0 or my < 0 or mx >= width or my >= height:
                return None
            matching = False
            for yy in range(max(0, my - radius), min(height, my + radius + 1)):
                for xx in range(max(0, mx - radius), min(width, mx + radius + 1)):
                    if (xx - mx) ** 2 + (yy - my) ** 2 <= radius ** 2 and grid.data[yy * width + xx] >= 65:
                        matching = True
                        break
                if matching:
                    break
            if not matching:
                return False
        return True if hits else None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
