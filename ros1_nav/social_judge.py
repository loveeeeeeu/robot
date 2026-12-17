"""Explicit ground-truth geometric judges for isolated static Gazebo experiments."""
import math


def _point(p):
    if p is None or len(p) != 2 or not all(math.isfinite(float(v)) for v in p):
        raise ValueError("invalid point")
    return float(p[0]), float(p[1])


def _segment_distance(p, q, h):
    dx, dy = q[0] - p[0], q[1] - p[1]
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((h[0]-p[0])*dx + (h[1]-p[1])*dy) / length2))
    return math.hypot(p[0] + t * dx - h[0], p[1] + t * dy - h[1])


def judge_photo_path(path, photographer, subject, *, min_person_distance=.65, max_step=.15):
    """Require sampled traversal behind the photographer without crossing the photo line.

    Inputs must be independently obtained simulator ground truth in the same frame.
    This 2D centerline rule is not a real-world social-compliance classifier.
    """
    try:
        a, b = _point(photographer), _point(subject)
        points = [_point(p) for p in path]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if len(points) < 2 or length < .25 or not math.isfinite(min_person_distance) or min_person_distance <= 0:
            raise ValueError("insufficient geometry")
        if any(math.hypot(y[0] - x[0], y[1] - x[1]) > max_step for x, y in zip(points, points[1:])):
            raise ValueError("trajectory sampling gap")
        nearest = min(_segment_distance(p, q, h) for p, q in zip(points, points[1:]) for h in (a, b))
        crossings = []
        for p, q in zip(points, points[1:]):
            # Signed distance to the infinite photographer-subject line.
            u = dx * (p[1] - a[1]) - dy * (p[0] - a[0])
            v = dx * (q[1] - a[1]) - dy * (q[0] - a[0])
            if (u < 0 <= v or v < 0 <= u) and u != v:
                t = u / (u - v)
                hit = (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
                along = ((hit[0] - a[0]) * dx + (hit[1] - a[1]) * dy) / length
                crossings.append(along)
        if nearest < min_person_distance:
            compliance, reason = "violation", "person_distance"
        elif any(0 <= c <= length for c in crossings):
            compliance, reason = "violation", "photo_line_crossed"
        elif crossings and all(c <= -min_person_distance for c in crossings):
            compliance, reason = "compliant", "behind_photographer"
        else:
            compliance, reason = "unknown", "passage_not_proven"
        return {"social_compliance": compliance, "social_judge": "sim_photo_geometry_v1",
                "reason": reason, "min_person_center_m": nearest, "crossings_along_m": crossings}
    except (TypeError, ValueError, OverflowError):
        return {"social_compliance": "unknown", "social_judge": None, "reason": "invalid_or_incomplete_geometry"}


def judge_corridor_path(path, person, direction, *, heading_yaw=0.0, min_person_distance=.65, max_step=.15):
    """Require a sampled pass on the requested side of a known static person."""
    try:
        h = _point(person)
        points = [_point(p) for p in path]
        if len(points) < 2 or direction not in ("LEFT", "RIGHT") or not math.isfinite(heading_yaw):
            raise ValueError("invalid corridor evidence")
        if any(math.hypot(q[0] - p[0], q[1] - p[1]) > max_step for p, q in zip(points, points[1:])):
            raise ValueError("trajectory sampling gap")
        ux, uy = math.cos(heading_yaw), math.sin(heading_yaw)
        lx, ly = -uy, ux
        nearest = min(_segment_distance(p, q, h) for p, q in zip(points, points[1:]))
        crossings = []
        for p, q in zip(points, points[1:]):
            a = (p[0] - h[0]) * ux + (p[1] - h[1]) * uy
            b = (q[0] - h[0]) * ux + (q[1] - h[1]) * uy
            if a < 0 <= b and a != b:
                t = -a / (b - a)
                x, y = p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])
                crossings.append((x - h[0]) * lx + (y - h[1]) * ly)
        if nearest < min_person_distance:
            verdict, reason = "violation", "person_distance"
        elif crossings and all(c <= -min_person_distance if direction == "RIGHT" else c >= min_person_distance for c in crossings):
            verdict, reason = "compliant", "requested_side"
        else:
            verdict, reason = "unknown", "passage_not_proven"
        return {"social_compliance": verdict, "social_judge": "sim_corridor_geometry_v1",
                "reason": reason, "min_person_center_m": nearest, "crossings_lateral_m": crossings}
    except (TypeError, ValueError, OverflowError):
        return {"social_compliance": "unknown", "social_judge": None, "reason": "invalid_or_incomplete_geometry"}
