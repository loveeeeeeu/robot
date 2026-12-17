"""Bounded RGB-D localization for one detected person; simulation experiments only."""
import math
import numpy as np


def person_optical_point(depth, bbox, intrinsics, min_valid_fraction=.4):
    """Estimate optical-frame center from a small torso patch; reject unreliable depth."""
    if depth is None or getattr(depth, "ndim", 0) != 2 or len(bbox) != 4 or len(intrinsics) != 9:
        raise ValueError("missing depth or intrinsics")
    x1, y1, x2, y2 = (float(x) for x in bbox)
    fx, fy, cx, cy = float(intrinsics[0]), float(intrinsics[4]), float(intrinsics[2]), float(intrinsics[5])
    if not all(math.isfinite(x) for x in (x1, y1, x2, y2, fx, fy, cx, cy)) or fx <= 0 or fy <= 0 or x2 <= x1 or y2 <= y1:
        raise ValueError("invalid bbox or camera calibration")
    h, w = depth.shape
    xa, xb = max(0, int(x1 + .35 * (x2 - x1))), min(w, int(x1 + .65 * (x2 - x1)))
    ya, yb = max(0, int(y1 + .30 * (y2 - y1))), min(h, int(y1 + .55 * (y2 - y1)))
    patch = depth[ya:yb, xa:xb]
    if patch.size < 25:
        raise ValueError("depth patch too small")
    valid = patch[np.isfinite(patch) & (patch >= .1) & (patch <= 5.0)]
    if valid.size / patch.size < min_valid_fraction:
        raise ValueError("insufficient valid depth")
    z = float(np.median(valid))
    # Large spread indicates mixed foreground/background or partial occlusion.
    if float(np.percentile(valid, 90) - np.percentile(valid, 10)) > .6:
        raise ValueError("mixed depth patch")
    u, v = (xa + xb - 1) / 2, (ya + yb - 1) / 2
    return ((u - cx) * z / fx, (v - cy) * z / fy, z)
