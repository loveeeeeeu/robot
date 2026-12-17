"""Gazebo static-fixture experiment. No world poses, actor names or labels as inputs.

The simulated person's laser collision shape is a vertical cylinder, radius 0.20 m.
This assumption is not valid for pedestrians or for general obstacle recognition.
"""
import math
import numpy as np


def fit_cylinders(scan, transform):
    tx, ty, yaw = transform
    if not all(math.isfinite(x) for x in (tx, ty, yaw, scan.angle_min, scan.angle_increment)):
        raise ValueError("bad_scan_transform")
    groups = [[]]
    for i, r in enumerate(scan.ranges):
        if not math.isfinite(r) or not scan.range_min <= r <= scan.range_max:
            if groups[-1]:
                groups.append([])
            continue
        a = scan.angle_min + i * scan.angle_increment + yaw
        point = np.array([r * math.cos(a), r * math.sin(a)])
        if groups[-1] and np.linalg.norm(groups[-1][-1] - point) > .13:
            groups.append([])
        groups[-1].append(point)
    if (len(groups) > 1 and groups[0] and groups[-1] and
            np.linalg.norm(groups[0][0] - groups[-1][-1]) < .13):
        groups[0] = groups.pop() + groups[0]
    centers = []
    for group in groups:
        if len(group) < 7 or not .27 <= np.linalg.norm(group[0] - group[-1]) <= .44:
            continue
        points = np.array(group)
        mid = points[len(points)//2]
        if np.linalg.norm(mid) < .1:
            continue
        center = mid + .2 * mid / np.linalg.norm(mid)
        for _ in range(6):
            delta = center - points
            dist = np.linalg.norm(delta, axis=1)
            if np.min(dist) < .01:
                break
            center += np.linalg.lstsq(delta / dist[:, None], .2 - dist, rcond=None)[0]
        errors = np.linalg.norm(center - points, axis=1) - .2
        if (np.sqrt(np.mean(errors**2)) <= .014 and np.max(np.abs(errors)) <= .035
                and np.linalg.norm(center) > np.linalg.norm(mid) + .13):
            centers.append((center + [tx, ty]).tolist())
    return centers


def associate(centers, expected, tolerance):
    matches = []
    for anchor in expected:
        candidates = [c for c in centers if math.hypot(c[0]-anchor[0], c[1]-anchor[1]) <= tolerance]
        if len(candidates) != 1 or candidates[0] in matches:
            raise ValueError("ambiguous_or_missing_cylinder")
        matches.append(candidates[0])
    return matches


def passed(position, centers, yaw):
    return all((position[0]-x)*math.cos(yaw) + (position[1]-y)*math.sin(yaw) >= .55
               for x,y in centers) and bool(centers)


def check_static_track(centers, anchors, position):
    """A fixed sightline can hide the far actor behind the near photographer.

    Require fresh photographer returns throughout, including this occlusion.
    No change of role or target is permitted.
    """
    try:
        associate(centers, anchors, .08)
        return "all_visible"
    except ValueError:
        if len(anchors) != 2:
            raise
        associate(centers, anchors[:1], .08)
        p, s = anchors
        dx, dy = s[0]-p[0], s[1]-p[1]
        length = math.hypot(dx, dy)
        rx, ry = position[0]-p[0], position[1]-p[1]
        near, far = math.hypot(rx, ry), math.hypot(rx-dx, ry-dy)
        if (length < .25 or (rx*dx + ry*dy) / length > -.5 or near < .65 or far <= near or
                any(math.hypot(x-s[0],y-s[1]) < .32 for x,y in centers)):
            raise
        # The actual occlusion cone depends on both distances. A fixed lateral
        # strip loses the far actor near the exit even with overlapping beams.
        separation = abs(math.atan2(rx*dy-ry*dx, rx*(rx-dx)+ry*(ry-dy)))
        if separation > math.asin(.20 / near) + math.asin(.20 / far):
            raise
        return "subject_occluded_static_fixture"
