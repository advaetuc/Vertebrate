"""Per-person tracking: follows each detected person so a fall is confirmed
for ONE person, not across the whole scene. Pure NumPy, same on Windows and macOS."""
from .common import *  # shared Qt imports, constants, and helpers
from .fallanalysis import PoseHistory, PostFallWatch, joint_midpoint, torso_upright, visible_joints, watch_summary

# Per-person tracking -------------------------------------------------------
# Detections are linked to people from frame to frame so a fall is confirmed for
# ONE person (five consecutive fallen frames of that person), not for the scene.
TRACK_MIN_IOU = 0.2           # box overlap that links a detection to a known person
TRACK_MAX_CENTER_SHIFT = 0.35  # or: an anchor (box centre, floor point or hip centre) moved
                               # less than this share of the larger box diagonal (a falling
                               # person's box changes shape, so overlap alone is weak)
TRACK_MAX_MISSES = 15         # frames a person may go undetected before their ID is dropped
ALERT_HOLD_MISSES = 3         # a confirmed person stays confirmed through this many missed frames
WATCH_UNCONFIRMED_EXPIRE_S = 2.0  # a post-fall watch with no recovery ends after this long
                                  # unconfirmed ("Posture cleared"), matching END_GRACE_S, so
                                  # the person's next fall starts with a fresh watch

# Fall Engine v2 Phase 1: hit confirmation and the fall-aware matching gate --------
MIN_TRACK_HITS = 3            # a track matched on fewer frames is tentative: its fall streak
                              # still grows, but it cannot be anyone's bystander
VELOCITY_ALPHA = 0.35         # EMA weight of the newest box-centre velocity
PREDICT_MAX_S = 0.5           # a prediction never extrapolates further than this
FALL_CENTER_SHIFT = 0.55      # widened anchor gate for a person who is falling or watched...
FALL_SIZE_TOLERANCE = 0.35    # ...if the new box's long side is within this share of their
                              # standing box height, and the match is one-to-one
NOMINAL_FPS = 15.0            # frame clock when update() gets no timestamps


def box_iou(a, b) -> float:
    """Intersection over union of two xyxy boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def box_center(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def box_diagonal(box) -> float:
    return float(np.hypot(box[2] - box[0], box[3] - box[1]))


def shifted(box, dx: float, dy: float) -> tuple:
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def anchors(box, hip) -> list[tuple[float, float]]:
    """Box centre, floor point (bottom centre; barely moves in a fall) and hip centre."""
    points = [box_center(box), ((box[0] + box[2]) / 2, box[3])]
    if hip is not None:
        points.append((float(hip[0]), float(hip[1])))
    return points


def anchor_shift(box_a, hip_a, box_b, hip_b) -> float:
    """Smallest move of a matching anchor, as a share of the larger box diagonal
    (the hip centre counts only when both boxes have one)."""
    diagonal = max(box_diagonal(box_a), box_diagonal(box_b))
    if diagonal <= 0:
        return 1.0
    pairs = list(zip(anchors(box_a, hip_a), anchors(box_b, hip_b)))
    return min(float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in pairs) / diagonal


def center_shift(a, b) -> float:
    """Distance between box centres, as a share of the larger box diagonal."""
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    diagonal = max(np.hypot(a[2] - a[0], a[3] - a[1]), np.hypot(b[2] - b[0], b[3] - b[1]))
    return float(np.hypot(ax - bx, ay - by) / diagonal) if diagonal > 0 else 1.0


class Track:
    """One person followed across frames, with their own fallen-frame streak
    and the last few seconds of their poses (for fall analysis)."""
    __slots__ = ("id", "box", "streak", "misses", "history", "watch", "helping", "unconfirmed_since",
                 "hits", "vx", "vy", "last_t", "hip", "stand_h", "floor_y")

    def __init__(self, track_id: int, box):
        self.id = track_id
        self.box = tuple(map(float, box))
        self.streak = 0   # consecutive fallen frames of THIS person, capped at CONSECUTIVE_FRAMES
        self.misses = 0   # consecutive frames this person was not detected
        self.history = PoseHistory()  # last ~8 s of this person's keypoints (fallanalysis.py)
        self.watch: PostFallWatch | None = None  # what they do after a confirmed fall
        self.helping = False  # kneeling/crouching beside someone who fell (not a fall)
        self.unconfirmed_since: float | None = None  # when a watched, unrecovered fall stopped being confirmed
        self.hits = 0          # frames this person was matched (MIN_TRACK_HITS = no longer tentative)
        self.vx = self.vy = 0.0  # EMA of the box-centre velocity, pixels per second
        self.last_t: float | None = None  # when last matched
        self.hip: np.ndarray | None = None  # last seen hip centre, pixels
        self.stand_h: float | None = None   # box height while standing (EMA), pixels
        self.floor_y: float | None = None   # lowest box bottom seen (largest image y), pixels

    def observe(self, box, hip, standing: bool, t: float) -> None:
        """Record a matched detection: velocity, anchors, standing height, floor."""
        if self.last_t is not None and t > self.last_t:
            dt = t - self.last_t
            (ox, oy), (nx, ny) = box_center(self.box), box_center(box)
            self.vx += VELOCITY_ALPHA * ((nx - ox) / dt - self.vx)
            self.vy += VELOCITY_ALPHA * ((ny - oy) / dt - self.vy)
        self.box, self.last_t, self.hip = box, t, hip
        self.hits += 1
        self.floor_y = box[3] if self.floor_y is None else max(self.floor_y, box[3])
        if standing:
            height = box[3] - box[1]
            self.stand_h = height if self.stand_h is None else self.stand_h + VELOCITY_ALPHA * (height - self.stand_h)

    def predicted_shift(self, t: float) -> tuple[float, float]:
        """Where the person should be now: last velocity, at most PREDICT_MAX_S
        ahead, never with the box bottom below the floor already seen."""
        if self.last_t is None:
            return 0.0, 0.0
        dt = min(max(t - self.last_t, 0.0), PREDICT_MAX_S)
        dx, dy = self.vx * dt, self.vy * dt
        if self.floor_y is not None and self.box[3] + dy > self.floor_y:
            dy = self.floor_y - self.box[3]
        return dx, dy

    @property
    def confirmed(self) -> bool:
        return self.streak >= CONSECUTIVE_FRAMES and self.misses <= ALERT_HOLD_MISSES


class PersonTracker:
    """Lightweight per-person tracker in pure NumPy (no extra packages, same on
    Windows and macOS). Worker thread only; one instance per camera session.

    Each frame, detections are matched greedily to known people by box overlap
    (IoU), falling back to centre distance when a fall changes the box shape.
    A matched person's streak grows on a fallen frame and resets on a normal
    one. A frame where a person is not detected is not evidence either way, so
    their streak is kept; after TRACK_MAX_MISSES missed frames the ID is dropped.
    """

    def __init__(self):
        self.tracks: list[Track] = []
        self._next_id = 1
        self._frame = 0  # frame count, the clock when no timestamps are given

    def update(self, boxes, fallen, keypoints=None, states=None, timestamp=None, confs=None) -> list[Track]:
        """Match this frame's detections; return the Track for each detection.
        With a timestamp (time.monotonic()), each matched person's keypoints and
        posture state are also added to their pose history. `confs` (optional,
        per detection: 17 keypoint confidences or None) hides low-confidence
        joints in that history and in the hip anchor; posture is not affected."""
        boxes = [tuple(map(float, box)) for box in boxes]
        self._frame += 1
        now = float(timestamp) if timestamp is not None else self._frame / NOMINAL_FPS
        helpers = self.helper_ids()  # people helping someone who fell (previous frame)

        def joints_of(di):
            return keypoints[di] if keypoints is not None and di < len(keypoints) else None

        def confs_of(di):
            return confs[di] if confs is not None and di < len(confs) else None

        hips = [joint_midpoint(visible_joints(joints_of(di), confs_of(di)), HIPS) for di in range(len(boxes))]
        # Each known person is compared at their last box and at their predicted box.
        views = []
        for track in self.tracks:
            dx, dy = track.predicted_shift(now)
            hip_pred = None if track.hip is None else track.hip + np.array([dx, dy], dtype=np.float32)
            views.append(((track.box, track.hip), (shifted(track.box, dx, dy), hip_pred)))
        gates = {}  # (track index, detection index) -> (best IoU, smallest anchor shift)
        for ti, track_views in enumerate(views):
            for di, box in enumerate(boxes):
                gates[ti, di] = (max(box_iou(view_box, box) for view_box, _ in track_views),
                                 min(anchor_shift(view_box, view_hip, box, hips[di])
                                     for view_box, view_hip in track_views))
        candidates = sorted((-iou, shift, ti, di) for (ti, di), (iou, shift) in gates.items()
                            if iou >= TRACK_MIN_IOU or shift <= TRACK_MAX_CENTER_SHIFT)
        assigned: list[Track | None] = [None] * len(boxes)
        used_tracks = set()
        for _neg_iou, _shift, ti, di in candidates:  # best overlap first, then nearest anchor
            if ti in used_tracks or assigned[di] is not None:
                continue
            used_tracks.add(ti)
            assigned[di] = self.tracks[ti]
        # Widened gate for someone falling or watched after a fall, whose box can
        # jump (a fast fall, a missed frame): only a one-to-one, size-consistent match.
        options = {}
        for ti, track in enumerate(self.tracks):
            if ti in used_tracks or not (track.streak > 0 or track.watch is not None):
                continue
            options[ti] = [di for di, box in enumerate(boxes) if assigned[di] is None
                           and gates[ti, di][1] <= FALL_CENTER_SHIFT and self._size_fits(track, box)]
        for ti, dis in options.items():
            if len(dis) == 1 and sum(dis[0] in other for other in options.values()) == 1:
                used_tracks.add(ti)
                assigned[dis[0]] = self.tracks[ti]
        for di, box in enumerate(boxes):
            track = assigned[di]
            if track is None:
                track = Track(self._next_id, box)  # a new ID never inherits a watch
                self._next_id += 1
                self.tracks.append(track)
                assigned[di] = track
            state = states[di] if states is not None else ("fallen" if fallen[di] else "standing")
            track.observe(box, hips[di], state == "standing", now)
            track.misses = 0
            # A helper kneeling or crouching beside someone who fell is not a new
            # fall -- but only while their torso stays upright: a helper who
            # collapses and ends up lying down is counted as usual.
            joints = joints_of(di)
            track.helping = bool(fallen[di] and track.id in helpers and not track.confirmed
                                 and torso_upright(joints))
            counts = fallen[di] and not track.helping  # tentative tracks count at once
            track.streak = min(track.streak + 1, CONSECUTIVE_FRAMES) if counts else 0
            if timestamp is not None:
                track.history.append(timestamp, box, joints, state, confs_of(di))
        seen = {id(track) for track in assigned}
        for track in self.tracks:
            if id(track) not in seen:
                track.misses += 1
                if timestamp is not None:
                    track.history.trim(timestamp)  # a missed frame is a gap, not a sample
        self.tracks = [track for track in self.tracks if track.misses <= TRACK_MAX_MISSES]
        if timestamp is not None:
            self._update_watches(timestamp, seen)
        return assigned

    @staticmethod
    def _size_fits(track: Track, box) -> bool:
        """The box's long side is within FALL_SIZE_TOLERANCE of the person's
        standing height (lying, they are about as long as they were tall)."""
        if not track.stand_h:
            return True  # never seen standing: nothing to compare
        long_side = max(box[2] - box[0], box[3] - box[1])
        return abs(long_side - track.stand_h) <= FALL_SIZE_TOLERANCE * track.stand_h

    def _update_watches(self, t: float, seen: set) -> None:
        """Start watching a person when their fall is confirmed (again, if they
        had got up), and follow what they do until they get up, and who else
        is around them."""
        others_all = [(track.id, track.box, track.history.body_scale(), track.history.latest.state)
                      for track in self.tracks
                      if id(track) in seen and track.hits >= MIN_TRACK_HITS  # no transient detections
                      and track.history.latest is not None and track.history.latest.t == t]
        for track in self.tracks:
            # A fall whose posture cleared without the person getting up ends once
            # unconfirmed for WATCH_UNCONFIRMED_EXPIRE_S (the fall log ends it after
            # END_GRACE_S): otherwise their next fall would reuse this watch and
            # inherit its stillness, bystanders and confirmation time.
            if track.confirmed:
                track.unconfirmed_since = None
            elif track.watch is not None and track.watch.recovered_at is None:
                if track.unconfirmed_since is None:
                    track.unconfirmed_since = t
                if t - track.unconfirmed_since >= WATCH_UNCONFIRMED_EXPIRE_S:
                    track.watch = None
                    track.unconfirmed_since = None
                    continue
            if track.confirmed and (track.watch is None or track.watch.recovered_at is not None):
                track.watch = PostFallWatch(t, track.history)
            elif track.watch is not None:
                track.watch.update(t, track.history, id(track) in seen)
                if track.watch.expired(t):
                    track.watch = None
                    continue
            else:
                continue
            # People around them: everyone else seen in this frame
            track.watch.update_bystanders(t, track.box, [o for o in others_all if o[0] != track.id])
            if track.watch.type_final and not track.watch.announced:
                track.watch.announced = True  # once per fall: what was decided, and why
                print(watch_summary(track.id, track.watch), file=sys.stderr, flush=True)

    def helper_ids(self) -> set[int]:
        """IDs of people near someone who fell, who came over standing."""
        ids = set()
        for track in self.tracks:
            if track.watch is not None:
                ids |= track.watch.helper_ids(track.watch.last_t)
        return ids

    def aftermath(self) -> dict:
        """{person ID: report} for everyone being watched after a fall."""
        return {track.id: track.watch.report(track.watch.last_t) for track in self.tracks if track.watch}

    def confirmed_ids(self) -> list[int]:
        return sorted(track.id for track in self.tracks if track.confirmed)

    def leader(self) -> Track | None:
        """The person closest to a confirmed fall (highest streak, recently seen)."""
        present = [t for t in self.tracks if t.misses <= ALERT_HOLD_MISSES and t.streak > 0]
        return max(present, key=lambda t: (t.streak, -t.id)) if present else None
