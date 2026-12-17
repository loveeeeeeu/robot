"""Single-lane Gazebo corridor. No actor state, simulator trajectory or labels."""
import math

NOMINAL = .22
HALF_ZONE = .30


def conflict_window(door, robot, speed, human, vx):
    if not all(math.isfinite(v) for v in (door,robot,speed,human,vx)):
        raise ValueError("nonfinite motion")
    # Forecast an uninterrupted approach even while stopped by the interlock.
    dr=door-robot
    dh=human-door
    v=max(speed,NOMINAL)
    tr=dr/v
    r=[max(0.,(dr-HALF_ZONE)/v),(dr+HALF_ZONE)/v]
    h=None
    if vx<-.18 and dh>=-HALF_ZONE:
        h=[max(0.,(dh-HALF_ZONE)/-vx),(dh+HALF_ZONE)/-vx]
    overlap=bool(h and max(r[0],h[0])<=min(r[1],h[1]))
    phase="observe"
    if overlap and tr<=7:
        phase="request" if tr>4 else "slow" if tr>2 else "protect"
    return dict(robot_eta_s=tr,robot_interval_s=r,human_interval_s=h,
                doorway_conflict=overlap,phase=phase)


def pending_cap(distance, locked, submitted, valid):
    # Independent staging line keeps the pedestrian's exit space free even
    # when a first request never returns. There is no expired-lease exception.
    if not valid or not math.isfinite(distance) or distance<=1.12:
        return 0.
    if not locked:
        return NOMINAL if not submitted and distance>1.43 else 0.
    if submitted:
        return .105 if distance>1.28 else .045
    return NOMINAL if distance>1.43 else .08


WAIT="WAIT_OUTSIDE_DOOR"
DOOR_KEY="bottleneck_width=narrow human_motion=oncoming doorway_conflict=true"


def actions(track):
    # Entering during overlapping occupancy is excluded even for slow travel.
    # HOLD is an abstention and must never earn a WAIT cache entry.
    if track.get("doorway_conflict") and track.get("topology")=="narrow":
        return [WAIT,"HOLD"]
    return []


def trusted(track):
    if (not track or track.get("topology")!="narrow" or not 0<track["min_width_m"]<1.3
            or track.get("visual_hits",0)<2 or track.get("scan_hits",0)<5
            or not 0<=track.get("scan_age_s",99)<=.32 or not 0<=track.get("visual_age_s",99)<=.85
            or track.get("phase") not in ("request","slow","protect")
            or not track.get("doorway_conflict") or track.get("allowed_actions")!=actions(track)
            or track["xy_m"][0]<=0 or track["velocity_m_s"][0]>=-.18):
        return False
    r,h=track.get("robot_interval_s"),track.get("human_interval_s")
    return bool(r and h and len(r)==len(h)==2 and all(math.isfinite(t) and t>=0 for t in r+h)
                and max(r[0],h[0])<=min(r[1],h[1]) and 0<track["robot_eta_s"]<=7)


def resolve(proposed,allowed):
    if WAIT not in allowed:
        raise ValueError("no verified waiting zone")
    if proposed==WAIT:
        return WAIT,None
    if proposed=="HOLD":
        return WAIT,"model_abstained"
    return WAIT,"infeasible_proposal"


def late_stop_execution(proposed,allowed,intent):
    """Late cloud replies may still stop if post-check execution is WAIT-only."""
    executed,override=resolve(proposed,allowed)
    if executed!=WAIT or not (override or intent=="STOP"):
        return None
    return executed,override
