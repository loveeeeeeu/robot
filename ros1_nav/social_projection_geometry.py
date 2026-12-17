"""Simulation social polygons; coordinates are in the local costmap global frame."""
import math


def _point(value):
    if len(value) != 2 or not all(math.isfinite(float(x)) and abs(float(x)) <= 100 for x in value):
        raise ValueError("invalid point")
    return float(value[0]), float(value[1])


def _convex_hull(points):
    points = sorted(set(points))
    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    def half(seq):
        result = []
        for p in seq:
            while len(result) >= 2 and cross(result[-2], result[-1], p) <= 0:
                result.pop()
            result.append(p)
        return result
    return half(points)[:-1] + half(reversed(points))[:-1]


def single_person_barrier(person, robot_yaw, preferred_side, *, half_thickness=.18,
                          blocked_width=1.5, personal_radius=.55):
    """Conservative hull of a person-centered disk and the opposite-side barrier.

    The disk is an experimental costmap exclusion, not a guarantee of robot-person
    center distance. Localization, footprint, planning and control errors still matter.
    """
    x, y = _point(person)
    if preferred_side not in ("LEFT", "RIGHT") or not math.isfinite(robot_yaw):
        raise ValueError("invalid direction or heading")
    if not .05 <= half_thickness <= .5 or not .3 <= blocked_width <= 3 or not .1 <= personal_radius <= .8:
        raise ValueError("invalid barrier dimensions")
    forward = (math.cos(robot_yaw), math.sin(robot_yaw))
    left = (-forward[1], forward[0])
    block_sign = 1 if preferred_side == "RIGHT" else -1
    lateral = (left[0] * block_sign, left[1] * block_sign)
    rectangle = [(x + a * forward[0] + b * lateral[0], y + a * forward[1] + b * lateral[1])
                 for a, b in ((-half_thickness, 0), (half_thickness, 0),
                              (half_thickness, blocked_width), (-half_thickness, blocked_width))]
    disk = [(x + personal_radius * math.cos(i * 2 * math.pi / 32),
             y + personal_radius * math.sin(i * 2 * math.pi / 32)) for i in range(32)]
    return _convex_hull(rectangle + disk)


def photo_barrier(photographer, subject, *, half_thickness=.18, subject_extension=1.0,
                  personal_radius=None):
    """Experimental forbidden sightline; explicit roles required, no automatic behind-side guarantee."""
    ax, ay = _point(photographer)
    bx, by = _point(subject)
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length < .25 or length > 5 or not .05 <= half_thickness <= .5 or not 0 <= subject_extension <= 3:
        raise ValueError("invalid photo geometry")
    ux, uy = dx / length, dy / length
    nx, ny = -uy * half_thickness, ux * half_thickness
    ex, ey = bx + ux * subject_extension, by + uy * subject_extension
    line = [(ax + nx, ay + ny), (ex + nx, ey + ny), (ex - nx, ey - ny), (ax - nx, ay - ny)]
    if personal_radius is None:
        return line
    if not .1 <= personal_radius <= .8:
        raise ValueError("invalid personal radius")
    disks = [(x + personal_radius * math.cos(i*math.pi/16), y + personal_radius * math.sin(i*math.pi/16))
             for x,y in ((ax,ay), (bx,by)) for i in range(32)]
    return _convex_hull(line + disks)


def static_clearance_behind(photographer, subject, grid, *, max_range=3.0):
    """Ray to the first known static obstacle; unknown/out-of-map is not treated as clear."""
    try:
        px, py = _point(photographer)
        sx, sy = _point(subject)
        length = math.hypot(sx - px, sy - py)
        info = grid.info
        q = info.origin.orientation
        if length < .25 or info.resolution <= 0 or abs(q.x) > 1e-6 or abs(q.y) > 1e-6 or abs(q.z) > 1e-6 or abs(abs(q.w) - 1) > 1e-6:
            return None
        dx, dy = -(sx - px) / length, -(sy - py) / length
        step = info.resolution * .5
        for n in range(1, int(max_range / step) + 1):
            distance = n * step
            x, y = px + distance * dx, py + distance * dy
            ix = int(math.floor((x - info.origin.position.x) / info.resolution))
            iy = int(math.floor((y - info.origin.position.y) / info.resolution))
            if not 0 <= ix < info.width or not 0 <= iy < info.height:
                return None
            cell = grid.data[iy * info.width + ix]
            if cell < 0:
                return None
            if cell >= 65:
                return distance
        return max_range
    except (AttributeError, TypeError, ValueError, IndexError, OverflowError):
        return None
