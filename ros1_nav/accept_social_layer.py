#!/usr/bin/env python3
"""Exercise the independent social layer in Gazebo, including expiry and physical obstacle preservation."""
import json
import math
import threading
import time
from pathlib import Path

import rospy
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from map_msgs.msg import OccupancyGridUpdate
from std_msgs.msg import String

rospy.init_node("social_layer_acceptance", anonymous=True)
lock = threading.Lock()
latest_grid = None
global_grid = None
latest_scan = None
events = []
pub = rospy.Publisher("/social_nav/projection_request", String, queue_size=5)


def grid_cb(msg):
    global latest_grid
    with lock:
        latest_grid = msg


def grid_update_cb(msg):
    with lock:
        if latest_grid is None or msg.x < 0 or msg.y < 0 or msg.x + msg.width > latest_grid.info.width or msg.y + msg.height > latest_grid.info.height:
            return
        cells = list(latest_grid.data)
        for y in range(msg.height):
            start = (msg.y + y) * latest_grid.info.width + msg.x
            cells[start:start + msg.width] = msg.data[y * msg.width:(y + 1) * msg.width]
        latest_grid.data = cells


def global_cb(msg):
    global global_grid
    with lock:
        global_grid = msg


def global_update_cb(msg):
    with lock:
        if global_grid is None or msg.x < 0 or msg.y < 0 or msg.x + msg.width > global_grid.info.width or msg.y + msg.height > global_grid.info.height:
            return
        cells = list(global_grid.data)
        for y in range(msg.height):
            start = (msg.y + y) * global_grid.info.width + msg.x
            cells[start:start + msg.width] = msg.data[y * msg.width:(y + 1) * msg.width]
        global_grid.data = cells


def status_cb(msg):
    try:
        with lock:
            events.append(json.loads(msg.data))
    except ValueError:
        pass


def scan_cb(msg):
    global latest_scan
    latest_scan = msg


rospy.Subscriber("/move_base/local_costmap/costmap", OccupancyGrid, grid_cb, queue_size=1)
rospy.Subscriber("/move_base/local_costmap/costmap_updates", OccupancyGridUpdate, grid_update_cb, queue_size=30)
rospy.Subscriber("/move_base/global_costmap/costmap", OccupancyGrid, global_cb, queue_size=1)
rospy.Subscriber("/move_base/global_costmap/costmap_updates", OccupancyGridUpdate, global_update_cb, queue_size=30)
rospy.Subscriber("/social_nav/projection_status", String, status_cb, queue_size=20)
rospy.Subscriber("/scan", LaserScan, scan_cb, queue_size=1)


def wait(predicate, timeout, label):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.05)
    raise RuntimeError("timeout: " + label)


def value_at(x, y):
    with lock:
        grid = latest_grid
    if grid is None:
        return None
    r = grid.info.resolution
    ix = int(math.floor((x - grid.info.origin.position.x) / r))
    iy = int(math.floor((y - grid.info.origin.position.y) / r))
    if not (0 <= ix < grid.info.width and 0 <= iy < grid.info.height):
        return None
    return grid.data[iy * grid.info.width + ix]


def global_value_at(x, y):
    with lock:
        grid = global_grid
    if grid is None:
        return None
    ix = int(math.floor((x - grid.info.origin.position.x) / grid.info.resolution))
    iy = int(math.floor((y - grid.info.origin.position.y) / grid.info.resolution))
    if not (0 <= ix < grid.info.width and 0 <= iy < grid.info.height):
        return None
    return grid.data[iy * grid.info.width + ix]


def physical_obstacle_max():
    with lock:
        grid = latest_grid
    if grid is None:
        return None
    r, ox, oy = grid.info.resolution, grid.info.origin.position.x, grid.info.origin.position.y
    values = []
    for y in range(grid.info.height):
        wy = oy + (y + .5) * r
        for x in range(grid.info.width):
            wx = ox + (x + .5) * r
            if (wx - 1.5) ** 2 + (wy + .25) ** 2 <= .32 ** 2:
                values.append(grid.data[y * grid.info.width + x])
    return max(values) if values else None


result = {"simulation_only": True, "failures": []}
try:
    wait(lambda: pub.get_num_connections(), 20, "projection subscriber")
    wait(lambda: value_at(1.38, .5) is not None, 25, "local costmap")
    wait(lambda: global_value_at(1.38, .5) is not None, 25, "global costmap")
    wait(lambda: physical_obstacle_max() is not None and physical_obstacle_max() >= 95, 20, "real person obstacle")
    before = value_at(1.38, .5)
    global_before = global_value_at(1.38, .5)
    if before is None or before >= 95:
        raise RuntimeError("probe point already lethal before social zone: %s" % before)
    if global_before is None or global_before >= 95:
        raise RuntimeError("global probe point already lethal: %s" % global_before)
    identity = {"episode_id": "layer_test", "epoch_id": 0, "request_seq": 1,
                "frame_sim_ts": rospy.Time.now().to_sec(), "ttl_s": 2.0, "adopted": True,
                "intent": "SLOW_DOWN", "direction": "RIGHT", "person_xy": [1.5, -.25],
                "robot_yaw": 0.0, "frame_id": "odom", "geometry_source": "simulation_ground_truth"}
    t0 = time.monotonic()
    pub.publish(String(data=json.dumps(identity)))
    wait(lambda: any(e.get("event") == "projected" for e in events), 5, "projection accepted")
    wait(lambda: value_at(1.38, .5) is not None and value_at(1.38, .5) >= 95, 6, "social zone marked")
    wait(lambda: global_value_at(1.38, .5) is not None and global_value_at(1.38, .5) >= 95, 6, "global zone marked")
    during = value_at(1.38, .5)
    physical_during = physical_obstacle_max()
    time.sleep(.7)
    pub.publish(String(data=json.dumps(identity)))  # duplicate must not extend the zone's life
    wait(lambda: any(e.get("reason") == "old_sequence" for e in events), 3, "duplicate rejected")
    wait(lambda: value_at(1.38, .5) is not None and value_at(1.38, .5) < 95, 5, "expired polygon removed")
    wait(lambda: global_value_at(1.38, .5) is not None and global_value_at(1.38, .5) < 95, 5, "expired global polygon removed")
    after, physical_after = value_at(1.38, .5), physical_obstacle_max()
    elapsed = time.monotonic() - t0
    if physical_during is None or physical_after is None or min(physical_during, physical_after) < 95:
        raise RuntimeError("physical obstacle lost when virtual zone cleared")
    if elapsed > 3.2:
        raise RuntimeError("expired polygon cleared too late: %.3f" % elapsed)
    result.update(before=before, during=during, after=after,
                  global_before=global_before, global_after=global_value_at(1.38, .5),
                  physical_during=physical_during, physical_after=physical_after,
                  cleared_after_s=elapsed, duplicate_rejected=True)
except Exception as exc:
    result["failures"].append(str(exc))
    with lock:
        grid = latest_grid
    result["last_probe_values"] = {"social_point": value_at(1.38, .5), "person_region_max": physical_obstacle_max(),
        "grid_max": max(grid.data) if grid else None, "grid_frame": grid.header.frame_id if grid else None,
        "grid_origin": [grid.info.origin.position.x, grid.info.origin.position.y] if grid else None,
        "scan_min": min((x for x in latest_scan.ranges if math.isfinite(x)), default=None) if latest_scan else None,
        "obstacle_params": rospy.get_param("/move_base/local_costmap/obstacle_layer", {})}
finally:
    result["events"] = events
    result["passed"] = not result["failures"]
    Path("/workspace/output/social_layer_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
raise SystemExit(0 if result["passed"] else 1)
