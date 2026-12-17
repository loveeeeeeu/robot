"""Fail-closed lifetime for a projected social zone; caller holds the ROS state lock."""
import math


class ProjectionLease:
    def __init__(self):
        self.required = False
        self.pending = None
        self.deadline = None
        self.projector_confirmed = False
        self.layers = set()

    def begin(self, identity, direction, geometry_source, now, ttl, preserve_valid=False):
        if direction not in ("LEFT", "RIGHT", "PHOTO_BYPASS") or not math.isfinite(now) or not 0 < ttl <= 2.5:
            raise ValueError("invalid projection lease")
        self.required = True
        if not preserve_valid or self.deadline is None or now >= self.deadline:
            self.deadline = None
        self.projector_confirmed = False
        self.layers = set()
        self.pending = (str(identity["episode_id"]), int(identity["epoch_id"]),
                        int(identity["request_seq"]), direction, geometry_source, now, ttl)

    def confirm(self, event):
        if self.pending is None or event.get("event") != "projected":
            return False
        episode, epoch, seq, direction, source, now, ttl = self.pending
        if (event.get("episode_id"), event.get("epoch_id"), event.get("request_seq"),
                event.get("direction"), event.get("geometry_source")) != (episode, epoch, seq, direction, source):
            return False
        self.projector_confirmed = True
        self._finish_if_ready()
        return True

    def confirm_layer(self, namespace, seq, frame):
        if self.pending is None:
            return False
        episode, epoch, expected_seq, _, _, _, _ = self.pending
        if namespace != "{}:{}".format(episode, epoch) or seq != expected_seq or frame not in ("map", "odom"):
            return False
        self.layers.add(frame)
        self._finish_if_ready()
        return True

    def _finish_if_ready(self):
        if self.pending is not None and self.projector_confirmed and self.layers == {"map", "odom"}:
            self.deadline = self.pending[5] + self.pending[6]
            self.pending = None

    def invalidate(self):
        if self.required:
            self.deadline = None
            self.pending = None
            self.layers = set()
            self.projector_confirmed = False

    def clear(self):
        self.required = False
        self.pending = None
        self.deadline = None
        self.layers = set()
        self.projector_confirmed = False

    def snapshot(self):
        return self.required, self.deadline


def projection_hold(snapshot, now):
    required, deadline = snapshot or (False, None)
    return bool(required and (deadline is None or not math.isfinite(deadline) or now >= deadline))
