"""Fall analysis: per-person pose history and frame-rate measurement (phase 0),
the watch after a confirmed fall: is the person moving, lying still, or
back on their feet? (phase 1), who else is around them: nearby, coming
over, or already with them (phase 2), and how the fall happened -- sudden or
gradual -- with a priority for each fall (phase 3), and the pattern of a
sudden fall: collapse, slip or trip (phase 5A), and of a gradual fall: hand to
chest, unsteady, or a controlled descent (phase 5B).
Pure Python + NumPy, same on Windows and macOS. Worker thread only."""
from .common import *  # shared Qt imports, constants, and helpers
import warnings

from . import kinematics as kin

# Pose history ---------------------------------------------------------------
HISTORY_SECONDS = 8.0        # how far back each person's pose history reaches (a slow fall fits)
HISTORY_MAX_SAMPLES = 480    # hard cap per person (60 fps x 8 s), whatever the frame rate
SHOULDERS = (5, 6)           # COCO keypoint indices (HIPS is in common.py)
MIN_TORSO_PX = 8.0           # a shorter shoulder-hip distance is too unreliable to scale by

# Frame rate -------------------------------------------------------------------
FPS_WINDOW_SECONDS = 2.0     # the live rate is measured over this window
FPS_LOG_EVERY_SECONDS = 10.0 # how often the rate is printed to the terminal
PERFORMANCE_LOG_DIR = APP_DIR / "runtime" / "logs" / "performance"  # Git-ignored
PERFORMANCE_FIELDS = (
    "session_start", "seconds", "median_fps", "slowest_fps", "inference_ms", "frames",
    "history_frames", "frame_size", "system", "python", "device",
)


# Keypoint confidence gate (Fall Engine v2 Phase 1). Applied only to the pose
# history used by the analysis; posture_state() still sees every joint.
CORE_KP_CONF = 0.40               # nose, shoulders, hips below this = not visible
LIMB_KP_CONF = 0.35               # elbows, wrists, knees, ankles below this = not visible
CORE_JOINTS = (0, 5, 6, 11, 12)
LIMB_JOINTS = (7, 8, 9, 10, 13, 14, 15, 16)
KP_CONF_MIN = np.zeros(17, dtype=np.float32)  # eyes and ears (1-4) are not gated
KP_CONF_MIN[list(CORE_JOINTS)] = CORE_KP_CONF
KP_CONF_MIN[list(LIMB_JOINTS)] = LIMB_KP_CONF


def visible_joints(keypoints, confs=None) -> np.ndarray:
    """17 x 2 float array with NaN for every joint the model did not find
    (YOLO reports a missing joint as 0, 0). With per-joint confidences, core
    joints below CORE_KP_CONF and limb joints below LIMB_KP_CONF are NaN too;
    a NaN confidence (none reported) never hides a joint."""
    joints = np.full((17, 2), np.nan, dtype=np.float32)
    if keypoints is None:
        return joints
    points = np.asarray(keypoints, dtype=np.float32)[:17, :2]
    ok = np.isfinite(points).all(axis=1) & (points[:, 0] > 0) & (points[:, 1] > 0)
    if confs is not None:
        conf = np.asarray(confs, dtype=np.float32).reshape(-1)[: len(points)]
        low = np.isfinite(conf) & (conf < KP_CONF_MIN[: len(conf)])
        ok[: len(conf)] &= ~low
    joints[: len(points)][ok] = points[ok]
    return joints


def joint_midpoint(joints: np.ndarray, indices) -> np.ndarray | None:
    """Mean of the visible joints among `indices`, or None if none is visible."""
    chosen = joints[list(indices)]
    chosen = chosen[np.isfinite(chosen).all(axis=1)]
    return chosen.mean(axis=0) if len(chosen) else None


def torso_length(joints: np.ndarray) -> float | None:
    """Shoulder-centre to hip-centre distance in pixels: the body's own ruler.
    It stays about the same whether the person stands or lies sideways, and
    shrinks or grows with distance to the camera, so movement measured in
    torso lengths means the same near and far."""
    shoulders, hips = joint_midpoint(joints, SHOULDERS), joint_midpoint(joints, HIPS)
    if shoulders is None or hips is None:
        return None
    length = float(np.hypot(*(shoulders - hips)))
    return length if length >= MIN_TORSO_PX else None


UPRIGHT_MIN = 0.7  # vertical share of the shoulder-to-hip line for an upright torso (~45°)


def torso_upright(keypoints) -> bool:
    """Shoulders clearly above hips: kneeling, crouching, sitting or standing,
    as opposed to lying. False when shoulders or hips are not visible."""
    joints = visible_joints(keypoints)
    shoulders, hips = joint_midpoint(joints, SHOULDERS), joint_midpoint(joints, HIPS)
    if shoulders is None or hips is None:
        return False
    dx, dy = hips - shoulders  # image y points down: upright means hips below shoulders
    length = float(np.hypot(dx, dy))
    return length >= MIN_TORSO_PX and dy / length >= UPRIGHT_MIN


class PoseSample:
    """One person in one frame."""
    __slots__ = ("t", "box", "joints", "state", "torso", "confs")

    def __init__(self, t: float, box, joints: np.ndarray, state: str, confs=None):
        self.t = t                         # time.monotonic() seconds
        self.box = tuple(map(float, box))  # x1, y1, x2, y2 in pixels
        self.joints = joints               # 17 x 2 pixels, NaN = not visible
        self.state = state                 # "standing" / "fallen" / "too_close" / "partial" (not judged)
        self.torso = torso_length(joints)  # pixels, or None
        # 17 per-joint confidences from the model, or None (kept for Phase 2)
        self.confs = None if confs is None else np.asarray(confs, dtype=np.float32).reshape(-1)[:17].copy()


class PoseHistory:
    """The last HISTORY_SECONDS of one person's poses (a ring buffer by time).

    Positions can be read in pixels, or in torso lengths ("body units") from
    where the person's hips were at the start of the window, so a drop of
    1.5 means the same whether the person is 2 m or 6 m from the camera."""

    def __init__(self, seconds: float = HISTORY_SECONDS):
        self.seconds = seconds
        self._samples: deque[PoseSample] = deque(maxlen=HISTORY_MAX_SAMPLES)

    def append(self, t: float, box, keypoints, state: str = "standing", confs=None) -> None:
        """Add one frame; with `confs`, low-confidence joints are stored as NaN."""
        self._samples.append(PoseSample(t, box, visible_joints(keypoints, confs), state, confs))
        self.trim(t)

    def trim(self, now: float) -> None:
        while self._samples and now - self._samples[0].t > self.seconds:
            self._samples.popleft()

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def samples(self) -> list[PoseSample]:
        return list(self._samples)

    @property
    def latest(self) -> PoseSample | None:
        return self._samples[-1] if self._samples else None

    @property
    def duration(self) -> float:
        """Seconds between the oldest and newest sample."""
        return self._samples[-1].t - self._samples[0].t if len(self._samples) > 1 else 0.0

    def times(self) -> np.ndarray:
        return np.array([s.t for s in self._samples], dtype=np.float64)

    def joints(self) -> np.ndarray:
        """n x 17 x 2 pixel positions, NaN where a joint was not visible."""
        if not self._samples:
            return np.empty((0, 17, 2), dtype=np.float32)
        return np.stack([s.joints for s in self._samples])

    def body_scale(self) -> float | None:
        """Typical torso length in pixels over the window. Standing frames are
        preferred: a person lying towards the camera looks shorter."""
        upright = [s.torso for s in self._samples if s.torso and s.state == "standing"]
        lengths = upright or [s.torso for s in self._samples if s.torso]
        if lengths:
            return float(np.median(lengths))
        heights = [s.box[3] - s.box[1] for s in self._samples if s.state == "standing"]
        # Fallback: a standing person's torso is roughly a third of their height.
        return float(np.median(heights)) / 3.0 if heights and np.median(heights) > 0 else None

    def scale_source(self) -> str | None:
        """Where body_scale() came from: 'standing' (reliable), 'lying' (a torso
        lying towards the camera looks short), 'box' (a guess from height) or None."""
        if any(s.torso and s.state == "standing" for s in self._samples):
            return "standing"
        if any(s.torso for s in self._samples):
            return "lying"
        return "box" if self.body_scale() else None

    def origin(self) -> np.ndarray | None:
        """Hip centre in the oldest sample that shows the hips (pixels)."""
        for sample in self._samples:
            hips = joint_midpoint(sample.joints, HIPS)
            if hips is not None:
                return hips
        return None

    def normalized(self) -> np.ndarray | None:
        """n x 17 x 2 positions in torso lengths from origin(); NaN where not
        visible. Image y points down, so a fall shows as y increasing.
        None until the history holds a usable body scale and origin."""
        scale, origin = self.body_scale(), self.origin()
        if not scale or origin is None:
            return None
        return (self.joints() - origin) / scale

    def summary(self) -> dict:
        """Small, readable description of the window (for logs and tests)."""
        scale = self.body_scale()
        return {
            "samples": len(self._samples),
            "seconds": round(self.duration, 2),
            "body_scale_px": round(scale, 1) if scale else None,
            "fallen_samples": sum(s.state == "fallen" for s in self._samples),
        }


class FrameRateMeter:
    """Frames the detector actually processes per second, measured in the
    camera thread. (The window may show fewer: it skips frames when busy.)
    Also keeps a per-second record of the session for the performance log."""

    def __init__(self, window: float = FPS_WINDOW_SECONDS):
        self.window = window
        self._times: deque[float] = deque()
        self._inference: deque[float] = deque(maxlen=120)
        self._per_second: deque[float] = deque(maxlen=7200)  # up to 2 hours of 1-s readings
        self._last_sample_t = None
        self.frames = 0
        self.started = None

    def tick(self, t: float, inference_seconds: float | None = None) -> None:
        if self.started is None:
            self.started = t
        self.frames += 1
        self._times.append(t)
        while self._times and t - self._times[0] > self.window:
            self._times.popleft()
        if inference_seconds is not None:
            self._inference.append(inference_seconds)
        if self._last_sample_t is None:
            self._last_sample_t = t
        elif t - self._last_sample_t >= 1.0:
            self._last_sample_t = t
            if self.fps > 0:
                self._per_second.append(self.fps)

    @property
    def fps(self) -> float:
        if len(self._times) < 2 or self._times[-1] <= self._times[0]:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])

    @property
    def inference_ms(self) -> float:
        return float(np.median(self._inference)) * 1000.0 if self._inference else 0.0

    def history_frames(self, fps: float | None = None) -> int:
        """How many frames a HISTORY_SECONDS window holds at this rate."""
        rate = self.fps if fps is None else fps
        return min(HISTORY_MAX_SAMPLES, int(round(rate * HISTORY_SECONDS)))

    def session_summary(self, now: float) -> dict | None:
        """Median and slowest (10th percentile) rate of the session, or None if
        it was too short to say anything."""
        if not self._per_second or self.started is None:
            return None
        readings = np.array(self._per_second)
        median = float(np.median(readings))
        return {
            "seconds": round(now - self.started, 1),
            "median_fps": round(median, 1),
            "slowest_fps": round(float(np.percentile(readings, 10)), 1),
            "inference_ms": round(self.inference_ms),
            "frames": self.frames,
            "history_frames": self.history_frames(median),
        }


def write_performance_log(device: str, started: datetime, summary: dict, frame_size: str) -> Path | None:
    """Append one row per camera session to runtime/logs/performance/<device>.csv,
    so teammates can compare laptops. Numbers only; never images."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", device).strip("._") or "this-device"
    path = PERFORMANCE_LOG_DIR / f"{safe}.csv"
    row = {
        "session_start": started.isoformat(timespec="seconds"),
        **summary,
        "frame_size": frame_size,
        "system": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": platform.python_version(),
        "device": device,
    }
    try:
        PERFORMANCE_LOG_DIR.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=PERFORMANCE_FIELDS, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        return path
    except OSError as exc:
        print(f"[performance] could not write {path}: {exc}", file=sys.stderr, flush=True)
        return None


# Movement after a fall (phase 1) -----------------------------------------------
MOVE_SPAN_S = 1.0          # movement is measured between now and about 1 s ago
MOVE_AVERAGE_S = 0.5       # ...comparing the average pose over this long at each end
MOVE_THRESHOLD = 0.15      # torso lengths a core joint must move in that time to count
MOVE_MIN_JOINTS = 3        # joints that must be visible in both frames to judge at all
MOVE_MAX_GAP_S = 0.5       # longer gaps between frames do not add to "still" time
STILL_CRITICAL_S = 15.0    # lying still this long after a confirmed fall -> critical
MOVING_RECENT_S = 3.0      # moved within this long -> "moving"
RECOVER_S = 1.0            # standing this long after a fall -> got up
RECOVER_RISE = 0.8         # ...with the hips this many torso lengths above where they were
WATCH_KEEP_S = 10.0        # a recovery is still reported this long afterwards
LANDING_S = 1.5            # movement in this long after confirmation is the landing itself: ignored
# Fall Engine v2 Phase 2: core-weighted movement, jitter floor, time-based debounce.
# Core joints (CORE_JOINTS: nose, shoulders, hips) decide on their own; limbs
# (LIMB_JOINTS) need two joints over their own, higher threshold.
LIMB_MOVE_CONF = 0.45      # a limb joint with a known confidence below this is ignored for movement
LIMB_MOVE_THRESHOLD = 0.22 # torso lengths each of two limb joints must move to count
JITTER_WINDOW_S = 1.5      # keypoint jitter is measured over this recent window...
JITTER_MULT = 2.5          # ...and thresholds are at least this many times the jitter
JITTER_CAP_TORSOS = 0.20   # jitter estimate cap (torso lengths per frame)
MOVE_SUSTAIN_S = 0.35      # movement frames in a row for this long = "moving"
PURPOSEFUL_MOVE_S = 1.2    # still time resets only after moving this long...
PURPOSEFUL_CORE_SHIFT = 0.35  # ...or a sustained core shift this large (torso lengths)
STILL_CRITICAL_BY_PATTERN = {"default": STILL_CRITICAL_S}  # per-pattern stillness for critical

# Sudden vs gradual (phase 3) ------------------------------------------------------
# Descent time = how long the hips take to go from standing height to the floor,
# timed between 10 % and 90 % of the drop (then scaled up to the whole drop), so
# a slow start or a bounce on landing does not distort it. Real falls speed up
# (and gradual ones also slow down at the end), so the middle 80 % of the drop
# takes about 65 % of the whole descent, not 80 %.
DESCENT_SHARE = 0.65       # share of the whole descent spent between 10 % and 90 % of the drop
SUDDEN_MAX_S = 1.5         # whole descent shorter than this = sudden, longer = gradual
BORDERLINE_S = (1.0, 2.0)  # descents in this range are labelled "borderline"
MIN_DROP_TORSOS = 0.6      # the hips must drop at least this much to judge the speed
MAX_FRAME_GAP_S = 0.75     # a longer gap between frames during the drop = cannot time it
TYPE_SETTLE_S = 1.5        # the type is re-measured for this long after confirmation
# Fall Engine v2 Phase 3: velocities and tilt on 3-point median-filtered joints.
GRADUAL_MAX_V = 1.25       # torso lengths/s: peak hip speed below this (and slow tilt) = gradual
GRADUAL_MAX_OMEGA = 65.0   # deg/s: ...with the torso tilting no faster than this
CONTROLLED_MAX_OMEGA = 60.0  # deg/s: a controlled descent tilts no faster than this
KIN_PAD_S = 0.3            # peak speeds are read from 10 % - 0.3 s to 90 % + 0.3 s of the drop
TILT_RATE_MIN_DEG = 20.0   # tilt speed is read only from frames tilted at least this far:
                           # near upright arccos is ill-conditioned (1 px can read as ~8 deg)
SIT_TILT_MAX = 35.0        # deg: torso this upright, with the hips low, = sitting
SIT_HIP_ANKLE_MAX = 1.0    # torso lengths: hips less than this above the ankles = low (sitting)

# Priority of a fall, highest first. The emoji and words are used on Discord.
PRIORITIES = ("critical", "urgent", "check", "recovered")
PRIORITY_STYLE = {          # emoji, word, Discord colour, colour in the window
    "critical":  ("🔴", "CRITICAL", 0xB0102A, DANGER),
    "urgent":    ("🟠", "URGENT", 0xFF8A4C, WARN),
    "check":     ("🟡", "CHECK", 0xF5B83D, AMBER),
    "recovered": ("🟢", "RECOVERED", 0x34D399, OK),
}
# Fall Engine v2 Phase 4: pattern escalations, downgrade dwell, posture now.
COLLAPSE_STILL_S = 4.0     # a collapse still this long (and not moving) -> critical
CHEST_STILL_S = 8.0        # a hand-to-chest fall still this long (and not moving) -> critical
PRIORITY_DWELL_S = 1.5     # a lower priority must hold this long before the shown one drops
SIT_HOLD_S = 1.0           # seen not fallen for this long (and not got up) = sitting now
POSTURE_SEEN_S = 1.0       # not seen for this long = posture now unknown


def _filtered(history: PoseHistory):
    """(samples, times, 3-point median-filtered joints n x 17 x 2) of a history."""
    samples = history.samples
    joints = kin.median_filter_3(history.joints()) if samples else np.empty((0, 17, 2))
    return samples, history.times(), joints


def _start_frames(samples, joints, scale) -> tuple[str, list[int]]:
    """'standing' / 'sitting' / 'unknown' and the indices of those frames.
    Standing = posture 'standing' (hips not low above the ankles when visible);
    sitting = not fallen, torso within SIT_TILT_MAX of upright, hips low."""
    standing, sitting = [], []
    with np.errstate(invalid="ignore"):
        low = (kin.midpoints(joints, (15, 16))[:, 1] - kin.midpoints(joints, HIPS)[:, 1]) / scale < SIT_HIP_ANKLE_MAX
        upright = kin.torso_tilt_series(joints, scale) < SIT_TILT_MAX  # False where unknown
    for i, sample in enumerate(samples):
        if sample.state == "fallen":
            continue
        if sample.state == "standing" and not low[i]:
            standing.append(i)
        elif low[i] and upright[i]:
            sitting.append(i)
    if standing:
        return "standing", standing
    if sitting:
        return "sitting", sitting
    return "unknown", []


def descent_analysis(history: PoseHistory) -> dict:
    """How fast this person went down, from their pose history (Fall Engine v2
    Phase 3: 3-point median-filtered joints; every case gets exactly one type).

    Returns {"type": "sudden" | "gradual" | "unclear", "descent_s": seconds or
    None, "drop": torso lengths, "borderline": bool, "reason": text,
    "start_posture": "standing" | "sitting" | "unknown", "v_hip_peak": peak
    downward hip speed (torso lengths/s) or None, "omega_peak": peak torso
    tilt speed (deg/s) or None, "view_quality": see kinematics.view_quality},
    plus "t_start" / "t_end" (hips at 10 % / 90 % of the drop) when timed.

    Unclear: not seen upright first, the hips dropped < MIN_DROP_TORSOS, no
    complete 10-90 % crossing, or a frame gap > MAX_FRAME_GAP_S. Otherwise
    gradual if v_hip_peak < GRADUAL_MAX_V and the tilt speed is unknown or
    < GRADUAL_MAX_OMEGA; else sudden if descent_s < SUDDEN_MAX_S; else gradual."""
    samples, times, joints = _filtered(history)
    scale = history.body_scale()
    view = kin.view_quality(samples, scale)
    posture = "unknown"

    def unclear(reason, drop=0.0):
        return {"type": "unclear", "descent_s": None, "drop": round(drop, 2), "borderline": False,
                "reason": reason, "start_posture": posture, "v_hip_peak": None, "omega_peak": None,
                "view_quality": view}
    hip_ys = kin.midpoints(joints, HIPS)[:, 1] if len(joints) else np.empty(0)
    ok = np.isfinite(hip_ys)
    if ok.sum() < 4:
        return unclear("too few frames with the hips visible")
    if not scale:
        return unclear("body size unknown")
    posture, start = _start_frames(samples, joints, scale)
    upright = [float(hip_ys[i]) for i in start if ok[i]]
    if not upright:
        posture = "unknown" if not start else posture
        return unclear("not seen standing before the fall")
    pts_t, pts_y = times[ok], hip_ys[ok]
    floor_y = float(np.median(pts_y[-3:]))
    top = min(upright)
    stand_y = float(np.median([y for y in upright if y <= top + 0.3 * scale]))
    drop = (floor_y - stand_y) / scale
    if drop < MIN_DROP_TORSOS:
        return unclear("the hips hardly dropped (sitting, or already low)", drop)
    low = stand_y + 0.1 * (floor_y - stand_y)    # image y grows downwards
    high = stand_y + 0.9 * (floor_y - stand_y)
    crossing, last_low = None, None
    for i, y in enumerate(pts_y):
        if y <= low:
            last_low = i
        elif y >= high and last_low is not None:
            crossing = (last_low, i)  # keep the last complete descent
            last_low = None
    if crossing is None:
        return unclear("the start of the fall is not in view", drop)
    i10, i90 = crossing
    if float(np.max(np.diff(pts_t[i10:i90 + 1]))) > MAX_FRAME_GAP_S:
        return unclear("too few frames during the fall (low frame rate)", drop)

    def when(i, level):  # interpolated time the hips passed `level` between samples i and i+1
        t0, y0, t1, y1 = pts_t[i], pts_y[i], pts_t[i + 1], pts_y[i + 1]
        return float(t0 if y1 == y0 else t0 + (t1 - t0) * (level - y0) / (y1 - y0))
    i10_end = next(i for i in range(i10, i90) if pts_y[i + 1] > low)
    i90_start = max(i for i in range(i10, i90) if pts_y[i] < high)
    t_low, t_high = when(i10_end, low), when(i90_start, high)
    seconds = max((t_high - t_low) / DESCENT_SHARE, 0.0)

    # Peak speeds around the drop: least-squares slopes over >= 0.3 s.
    near = (pts_t >= t_low - KIN_PAD_S) & (pts_t <= t_high + KIN_PAD_S)
    speeds = kin.windowed_slope(pts_t, pts_y / scale)[near]
    v_peak = float(np.nanmax(speeds)) if np.isfinite(speeds).any() else None
    tilt = kin.torso_tilt_series(joints, scale)
    tilt[tilt < TILT_RATE_MIN_DEG] = np.nan
    tilt_rate = np.abs(kin.windowed_slope(times, tilt))[(times >= t_low - KIN_PAD_S) & (times <= t_high + KIN_PAD_S)]
    omega = float(np.nanmax(tilt_rate)) if np.isfinite(tilt_rate).any() else None
    if v_peak is not None and v_peak < GRADUAL_MAX_V and (omega is None or omega < GRADUAL_MAX_OMEGA):
        kind = "gradual"
    else:
        kind = "sudden" if seconds < SUDDEN_MAX_S else "gradual"
    return {
        "t_start": t_low, "t_end": t_high,  # when the hips passed 10 % and 90 % of the drop
        "type": kind,
        "descent_s": round(seconds, 2),
        "drop": round(drop, 2),
        "borderline": BORDERLINE_S[0] <= seconds <= BORDERLINE_S[1],
        "reason": "",
        "start_posture": posture,
        "v_hip_peak": None if v_peak is None else round(v_peak, 3),
        "omega_peak": None if omega is None else round(omega, 1),
        "view_quality": view,
    }


def fall_type_text(report: dict) -> str:
    """'Sudden fall (down in 0.6 s)', 'Gradual fall (down in 3.2 s)', 'Fall type unclear'.
    With a pattern: 'Possible slip — sudden fall (down in 0.6 s)'."""
    kind = report.get("fall_type", "unclear")
    if kind == "unclear" or report.get("descent_s") is None:
        return "Fall type unclear"
    text = f"{kind.capitalize()} fall (down in {report['descent_s']:.1f} s"
    text += ", borderline)" if report.get("borderline") else ")"
    pattern = report.get("pattern")
    if pattern in PATTERN_TEXT:
        text = f"{PATTERN_TEXT[pattern][0]} — {text[0].lower()}{text[1:]}"
    return text


def pattern_detail(report: dict) -> str:
    """One line on why: 'Hips went down first; fell backwards; arms reached out.'
    For an unclear pattern on a front-on (or unknown) camera angle, says so."""
    view = report.get("view_quality")
    gated = view in ("front_on", "unknown")
    if report.get("pattern") not in PATTERN_TEXT:
        if gated and report.get("pattern") == "unclear":  # why the pattern could not be read
            return ("Camera angle front-on: forward and backward movement not visible." if view == "front_on"
                    else "Camera angle unknown: forward and backward movement not judged.")
        return ""
    parts = []
    first = report.get("first_contact")
    if first:
        parts.append(f"{PART_NAMES[first]} went down first")
    if report.get("direction"):
        parts.append(f"fell {report['direction']}")
    arms = report.get("arms")
    if arms is True:
        parts.append("arms reached out")
    elif arms is False:
        parts.append("no arm movement to break the fall")
    if report.get("chest_s"):
        if report["chest_s"] >= CHEST_MIN_S:
            parts.append(f"hand held to the chest for {report['chest_s']:.1f} s")
    if report.get("ankle_slide"):
        parts.append("feet slid forwards")
    if report.get("sway"):
        parts.append("swaying before the fall")
    if report.get("reaching"):
        parts.append("arms out, as if reaching for support")
    if report.get("pattern") == "controlled":
        parts.append("sat down first" if report.get("sat_first") else "went down slowly and smoothly")
    if gated:
        parts.append("camera angle front-on" if view == "front_on" else "camera angle unknown")
    text = "; ".join(parts) + "." if parts else ""
    return text[:1].upper() + text[1:]


def _known_false(value) -> bool:
    """False only when known to be false: a missing or unknown (None) flag is
    never benign evidence, so it can never open the way to "check"."""
    return value is not None and not value


def _stillness_critical(report: dict) -> bool:
    return report.get("status") == "still" or bool(report.get("critical") and report.get("status") != "moving")


def _kinetic_critical(report: dict) -> bool:
    """Critical from the pattern: a collapse (possible loss of consciousness) or a
    hand held to the chest (possible chest pain), followed by lying still."""
    if report.get("status") == "moving":
        return False
    still_s = report.get("still_s") or 0.0
    pattern = report.get("pattern")
    return ((pattern == "collapse" and still_s >= COLLAPSE_STILL_S)
            or (pattern == "chest" and still_s >= CHEST_STILL_S))


def priority_of(report: dict) -> str:
    """Priority for one fallen person (Fall Engine v2 Phase 4; pure, reads only):
    got up -> recovered; lying still (stillness), or a collapse still for
    COLLAPSE_STILL_S / hand to chest still for CHEST_STILL_S -> critical; only
    positive evidence of a slow, controlled fall from standing with nobody
    failing to respond -> check; everything else, including anything unknown
    or unclear -> urgent (the floor for an unexplained fall)."""
    if report.get("status") == "recovered":
        return "recovered"
    if _stillness_critical(report) or _kinetic_critical(report):
        return "critical"
    if (report.get("fall_type") == "gradual" and report.get("pattern") == "controlled"
            and _known_false(report.get("borderline")) and report.get("start_posture") == "standing"
            and _known_false(report.get("no_response"))
            and report.get("critical") is not None):  # stillness flag unknown: never benign
        return "check"
    return "urgent"


def critical_basis(report: dict) -> str | None:
    """Why a fall is critical: "stillness" (lay still long enough), "kinetics"
    (only through the collapse / chest pattern rules) or None (not critical)."""
    if report.get("status") == "recovered":
        return None
    if _stillness_critical(report):
        return "stillness"
    if priority_of(report) == "critical":
        return "kinetics"
    return None


def highest_priority(priorities) -> str | None:
    found = [p for p in priorities if p in PRIORITIES]
    return min(found, key=PRIORITIES.index) if found else None


# Patterns of a sudden fall (phase 5A) -------------------------------------------
# Which body part goes down first, whether the arms reach out to break the fall,
# the direction, and whether the feet slid. Each part's "floor" is where that
# part ends up when lying, so this works whatever the camera angle; a part's
# time is when it covers half of its own drop (Fall Engine v2 Phase 3: on
# 3-point median-filtered joints). Every observation is True / False / None
# (unknown); sideways (x) observations are unknown on a front-on view.
PARTS = {"hips": (11, 12), "knees": (13, 14), "hands": (9, 10), "upper": (0, 5, 6)}
PART_NAMES = {"hips": "hips", "knees": "knees", "hands": "hands", "upper": "head or shoulders"}
MIN_PART_DROP = 0.4        # torso lengths a part must drop to be timed at all
LEAD_MIN_S = 0.08          # a part leads another only if half-way down this much earlier
OBLIQUE_MARGIN = 1.25      # oblique view: sideways observations need this much more evidence
ANKLE_SLIDE_TORSOS = 0.5   # ankles moved this far sideways in the image = feet slid
ANKLE_STILL_TORSOS = 0.25  # ...this little = feet stayed (between: unknown)
COLLAPSE_HIP_SHIFT = 0.45  # torso lengths: a collapse drops nearly straight down
ARM_OUT_TORSOS = 0.8       # wrist this far from the shoulder-hip segment = arm out
ARM_OUT_FRAMES = 2         # ...on at least this many frames of the fall
FACING_MIN = 0.15          # nose this far ahead of the shoulders (profile view) = facing that way
DIRECTION_MIN = 0.8        # head must end this far from the hips' start, sideways in the image
PATTERN_PRE_S, PATTERN_POST_S = 0.4, 0.6  # analysed window around the drop of the hips

PATTERN_TEXT = {           # label, what it may mean (always "possible": camera analysis only)
    "collapse": ("Collapse", "possible loss of consciousness (fainting, seizure or a heart problem)"),
    "slip": ("Possible slip", "fell backwards or onto the hips"),
    "trip": ("Possible trip", "fell forwards and tried to break the fall"),
    "chest": ("Hand to chest", "possible chest pain or breathing trouble"),
    "unsteady": ("Unsteady before falling", "possible dizziness, weakness, or low blood pressure or sugar"),
    "controlled": ("Slow, controlled descent", "may have sat or lain down on purpose, or felt faint"),
}

VIDEO_LABEL = {"chest": "hand to chest"}  # pattern names on the video (ASCII only)

# Patterns of a gradual fall (phase 5B) ------------------------------------------
GRADUAL_PRE_S = 3.0        # how long before the hips start dropping is looked at
CHEST_SPOT = 0.35          # chest = this far from the shoulders towards the hips
CHEST_RADIUS = 0.40        # a wrist this close (torso lengths) to that spot = hand on chest
CHEST_MIN_S = 1.2          # ...held at least this long (before or while going down)
CHEST_SLUMP_DEG = 15.0     # ...with the torso leaning this far while the hand is there,
DECEL_MIN_SPEED = 0.3      # ...or walking (torso lengths/s, hips sideways in the image)
DECEL_SHARE = 0.5          # ...and slowing to this share of that speed before going down
CHEST_GAP_S = 0.3          # a gap this short (a missed wrist) does not break the hold
SWAY_STEP = 0.2            # torso lengths the hips move one way, then back, to count a sway
SWAY_MIN_REVERSALS = 2     # left-right-left (walking in one direction is not swaying)
REACH_MIN_S = 0.6          # arms out (ARM_OUT_TORSOS) this long before half-way down = reaching
SMOOTH_MAX_SPEED = 1.6     # torso lengths/s: a descent never faster than this is smooth
SIT_PAUSE_S = 0.6          # hips resting this long part-way down = sat first
SIT_PAUSE_MOVE = 0.1       # ...moving no more than this (torso lengths)


def _distance_to_segment(point, a, b) -> float:
    """Distance (pixels) from `point` to the segment a-b: an arm hanging along the
    body is close to the shoulder-hip segment; an arm reaching forwards, sideways
    or up over the head is far from it."""
    ab, ap = b - a, point - a
    u = float(np.clip(np.dot(ap, ab) / max(float(np.dot(ab, ab)), 1e-9), 0.0, 1.0))
    return float(np.hypot(*(ap - u * ab)))


def _part_track(samples, indices):
    """(time, x, y) of the mean of the visible joints in `indices`, per sample."""
    track = []
    for sample in samples:
        point = joint_midpoint(sample.joints, indices)
        if point is not None:
            track.append((sample.t, float(point[0]), float(point[1])))
    return track


def _arm_out(sample: PoseSample, scale: float, margin: float = 1.0) -> bool | None:
    """A wrist well away from the shoulder-hip segment (None if not visible);
    `margin` > 1 asks for more distance (oblique views)."""
    shoulders, hips = joint_midpoint(sample.joints, SHOULDERS), joint_midpoint(sample.joints, HIPS)
    wrists = [sample.joints[i] for i in (9, 10) if np.isfinite(sample.joints[i]).all()]
    if shoulders is None or hips is None or not wrists or np.hypot(*(hips - shoulders)) < MIN_TORSO_PX:
        return None
    return max(_distance_to_segment(w, shoulders, hips) for w in wrists) / scale >= ARM_OUT_TORSOS * margin


def _hand_on_chest(sample: PoseSample, scale: float) -> bool | None:
    shoulders, hips = joint_midpoint(sample.joints, SHOULDERS), joint_midpoint(sample.joints, HIPS)
    wrists = [sample.joints[i] for i in (9, 10) if np.isfinite(sample.joints[i]).all()]
    if shoulders is None or hips is None or not wrists:
        return None
    chest = shoulders + CHEST_SPOT * (hips - shoulders)
    return min(float(np.hypot(*(w - chest))) for w in wrists) / scale <= CHEST_RADIUS


def _longest_hold(samples, test) -> float:
    """Longest stretch of time (s) for which test(sample) is True, bridging short gaps."""
    best, start, last_true = 0.0, None, None
    for sample in samples:
        ok = test(sample)
        if ok:
            if start is None or sample.t - last_true > CHEST_GAP_S:
                start = sample.t
            last_true = sample.t
            best = max(best, last_true - start)
    return best


def _reversals(values, step) -> int:
    """How many times a series turns back after moving at least `step` (a zigzag count).
    Walking steadily one way gives 0; left-right-left gives 2."""
    if not values:
        return 0
    turns, direction, extreme = 0, 0, values[0]
    for v in values[1:]:
        if direction == 0:                      # not moved far enough yet to have a direction
            if abs(v - values[0]) >= step:
                direction, extreme = (1 if v > values[0] else -1), v
        elif (v - extreme) * direction > 0:
            extreme = v                         # still going the same way
        elif abs(v - extreme) >= step:
            turns += 1                          # turned back far enough
            direction, extreme = -direction, v
    return turns


def _view_of(history: PoseHistory, descent: dict, scale) -> tuple[str, bool, float]:
    """(view quality, sideways observations allowed, evidence margin)."""
    view = descent.get("view_quality") or kin.view_quality(history.samples, scale)
    observable = view in ("side_on", "oblique")
    return view, observable, OBLIQUE_MARGIN if view == "oblique" else 1.0


def _with_joints(samples, joints, keep):
    """PoseSample copies carrying filtered joints (same t, box, state, confs) for
    the samples where keep(sample) is true (only those: building one is not free)."""
    return [PoseSample(s.t, s.box, j.astype(np.float32), s.state, s.confs)
            for s, j in zip(samples, joints) if keep(s)]


def _arm_out_ternary(frames, scale, margin) -> bool | None:
    """Did a wrist reach well away from the shoulder-hip line during `frames`?
    True / False, or None when not visible enough or between the margins."""
    distances = []
    for sample in frames:
        shoulders, hips = joint_midpoint(sample.joints, SHOULDERS), joint_midpoint(sample.joints, HIPS)
        wrists = [sample.joints[i] for i in (9, 10) if np.isfinite(sample.joints[i]).all()]
        if shoulders is None or hips is None or not wrists or np.hypot(*(hips - shoulders)) < MIN_TORSO_PX:
            continue
        distances.append(max(_distance_to_segment(w, shoulders, hips) for w in wrists) / scale)
    if len(distances) < max(2, len(frames) // 2):
        return None
    if sum(d >= ARM_OUT_TORSOS * margin for d in distances) >= ARM_OUT_FRAMES:
        return True
    if sum(d >= ARM_OUT_TORSOS / margin for d in distances) < ARM_OUT_FRAMES:
        return False
    return None


def gradual_pattern(history: PoseHistory, descent: dict) -> dict:
    """Pattern of a GRADUAL fall from the seconds before and during the descent
    (Fall Engine v2 Phase 3, in this order): a hand held to the chest with the
    torso slumping or walking slowing into the descent -> 'chest'; on a view
    that shows sideways movement, swaying or arms out reaching for support ->
    'unsteady'; started standing with a slow descent and slow tilt, or sat
    first -> 'controlled'; otherwise 'unclear'."""
    out = {"pattern": "unclear", "chest_s": None, "sway": None,
           "reaching": None, "sat_first": None, "smooth": None}
    scale = history.body_scale()
    if not scale or len(history) < 6:
        return out
    raw_samples, times, joints = _filtered(history)
    view, observable, margin = _view_of(history, descent, scale)
    t_start, t_end = descent["t_start"], descent["t_end"]
    window = _with_joints(raw_samples, joints, lambda s: t_start - GRADUAL_PRE_S <= s.t <= t_end + 0.5)
    pre = [s for s in window if s.t <= t_start]
    early = [s for s in window if s.t <= t_start + 0.5 * (t_end - t_start)]  # before half-way down
    if len(window) < 6:
        return out

    # 1. Hand to the chest, before or while going down
    seen = [s for s in window if _hand_on_chest(s, scale) is not None]
    chest_held = False
    if len(seen) >= len(window) // 2:
        out["chest_s"] = round(_longest_hold(window, lambda s: bool(_hand_on_chest(s, scale))), 1)
        chest_held = out["chest_s"] >= CHEST_MIN_S
    slump = decel = False
    if chest_held:
        # Not a phone or cup held upright: the torso leans while the hand is on the chest...
        leaning = [s for s in pre if _hand_on_chest(s, scale)
                   and (kin.torso_tilt_deg(s.joints, scale) or 0.0) >= CHEST_SLUMP_DEG]
        slump = len(leaning) >= 2
        # ...or walking slows down into the descent (sideways hip speed, observable views only)
        hips_x = [(s.t, float(p[0]) / scale) for s, p in ((s, joint_midpoint(s.joints, HIPS)) for s in pre) if p is not None]
        if observable and len(hips_x) >= 8:
            ts = np.array([t for t, _ in hips_x]); xs = np.array([x for _, x in hips_x])
            speed = np.abs(kin.windowed_slope(ts, xs))
            first, last = speed[ts <= ts[0] + (ts[-1] - ts[0]) / 2], speed[ts >= ts[-1] - 0.5]
            if np.isfinite(first).any() and np.isfinite(last).any():
                early_v, late_v = float(np.nanmedian(first)), float(np.nanmedian(last))
                decel = early_v >= DECEL_MIN_SPEED and late_v <= DECEL_SHARE * early_v

    # 2. Unsteady: hips swaying side to side, or arms out (reaching for support);
    #    unknown when the view hides sideways movement.
    if observable:
        hip_x = np.array([float(p[0]) / scale for p in (joint_midpoint(s.joints, HIPS) for s in pre) if p is not None])
        if len(hip_x) >= 4:
            out["sway"] = _reversals(list(kin.median_filter_3(hip_x)), SWAY_STEP * margin) >= SWAY_MIN_REVERSALS
        arms_seen = [s for s in early if _arm_out(s, scale) is not None]
        if len(arms_seen) >= max(3, len(early) // 2):
            out["reaching"] = _longest_hold(
                early, lambda s: bool(_arm_out(s, scale, margin))) >= REACH_MIN_S

    # 3. Controlled: never fast, or a pause part-way down (sat first)
    hips = [(s.t, float(p[1]) / scale) for s, p in ((s, joint_midpoint(s.joints, HIPS)) for s in window)
            if p is not None and t_start - 0.2 <= s.t <= t_end + 0.2]
    if len(hips) >= 4:
        ys = np.array([y for _, y in hips]); ts = np.array([t for t, _ in hips])
        ys = np.convolve(ys, np.ones(3) / 3, mode="same") if len(ys) >= 5 else ys
        speeds = np.diff(ys[1:-1]) / np.maximum(np.diff(ts[1:-1]), 1e-3) if len(ys) >= 5 else np.diff(ys) / np.maximum(np.diff(ts), 1e-3)
        out["smooth"] = bool(len(speeds)) and float(np.max(speeds)) <= SMOOTH_MAX_SPEED
        sat = False
        for i in range(len(hips)):
            j = i
            while j + 1 < len(hips) and abs(hips[j + 1][1] - hips[i][1]) <= SIT_PAUSE_MOVE:
                j += 1
            if hips[j][0] - hips[i][0] >= SIT_PAUSE_S and i > 0 and j < len(hips) - 1:
                sat = True
                break
        out["sat_first"] = sat
    v_peak, omega = descent.get("v_hip_peak"), descent.get("omega_peak")
    slow = (descent.get("start_posture") == "standing" and v_peak is not None and v_peak <= GRADUAL_MAX_V
            and (omega is None or omega <= CONTROLLED_MAX_OMEGA))

    if chest_held and (slump or decel):
        out["pattern"] = "chest"
    elif out["sway"] or out["reaching"]:
        out["pattern"] = "unsteady"
    elif slow or out["sat_first"]:
        out["pattern"] = "controlled"
    return out


def fall_pattern(history: PoseHistory, descent: dict) -> dict:
    """Pattern of the fall. Sudden: 'collapse', 'slip', 'trip' or 'unclear';
    gradual: 'chest', 'unsteady', 'controlled' or 'unclear'; type unclear: None.
    Also returns the observations behind it, each True / False / None
    (unknown): first_contact (the PARTS key that went half-way down at least
    LEAD_MIN_S before every other timed part, or None), direction ('forward' /
    'backward' / None), arms (reached out); for sudden falls ankle_slide (the
    feet slid); for gradual falls chest_s (seconds a hand was on the chest),
    sway, reaching, sat_first, smooth. On a front-on or unknown view the
    sideways observations (direction, arms, ankle_slide, sway) are None, never
    False. Sudden rules (more than one match = 'unclear'):
      collapse  went down vertically first (knees or head/shoulders before the
                hips, or all together), arms did not reach out, hips moved less
                than COLLAPSE_HIP_SHIFT sideways; on a front-on/unknown view only
                if the knees clearly went down before the hips and the upper body
      trip      sideways observable, fell forwards, hands before the hips or arms
                out, feet did not slide
      slip      sideways observable, fell backwards, or hips before the upper body
                with the feet sliding"""
    result = {"pattern": None, "first_contact": None, "direction": None, "arms": None,
              "chest_s": None, "sway": None, "reaching": None, "sat_first": None, "smooth": None}
    if descent.get("type") == "gradual" and "t_start" in descent:
        return {**result, **gradual_pattern(history, descent)}
    if descent.get("type") != "sudden" or "t_start" not in descent:
        return result
    result["pattern"] = "unclear"
    result["ankle_slide"] = None
    scale = history.body_scale()
    if not scale or len(history) < 4:
        return result
    raw_samples, times, joints = _filtered(history)
    view, observable, margin = _view_of(history, descent, scale)
    t0, t1 = descent["t_start"] - PATTERN_PRE_S, descent["t_end"] + PATTERN_POST_S
    upright_t = [s.t for s in raw_samples if s.t < descent["t_start"]
                 and s.state not in ("fallen", "partial")][-4:]
    last_t = [s.t for s in raw_samples[-3:]]
    picked = _with_joints(raw_samples, joints, lambda s: s.t in upright_t or s.t in last_t or t0 <= s.t <= t1)
    before = [s for s in picked if s.t in upright_t]  # the last 4 upright frames before the drop
    during = [s for s in picked if t0 <= s.t <= t1]
    after = [s for s in picked if s.t in last_t]
    if not before or len(during) < 3:
        return result

    def x_shift(indices):
        start, end = _part_track(before[-4:], indices), _part_track(after, indices)
        if not start or not end:
            return None
        return (float(np.median([x for _, x, _ in end])) - float(np.median([x for _, x, _ in start]))) / scale

    # 1. When each part was half-way down its own drop.
    crossed = {}
    for name, indices in PARTS.items():
        start, end = _part_track(before[-4:], indices), _part_track(after, indices)
        track = _part_track(during, indices)
        if not start or not end or len(track) < 3:
            continue
        y_start = float(np.median([y for _, _, y in start]))
        y_end = float(np.median([y for _, _, y in end]))
        hit = kin.crossing_time_50([t for t, _, _ in track], [y for _, _, y in track],
                                   y_start, y_end, MIN_PART_DROP * scale)
        if hit is not None:
            crossed[name] = hit

    def leads(a, b):
        if a not in crossed or b not in crossed:
            return None
        return crossed[b] - crossed[a] >= LEAD_MIN_S

    def together(a, b):
        return a in crossed and b in crossed and abs(crossed[a] - crossed[b]) < LEAD_MIN_S
    for name in crossed:
        others = [o for o in crossed if o != name]
        if others and all(leads(name, o) for o in others):
            result["first_contact"] = name

    # 2. Sideways observations, only where the view shows them.
    if observable:
        result["arms"] = _arm_out_ternary(during, scale, margin)
        facing = []
        for sample in before[-4:]:
            nose, shoulders = sample.joints[0], joint_midpoint(sample.joints, SHOULDERS)
            if np.isfinite(nose).all() and shoulders is not None:
                facing.append((float(nose[0]) - float(shoulders[0])) / scale)
        head_end = _part_track(after, PARTS["upper"])
        hip_start = _part_track(before[-4:], HIPS)
        if facing and head_end and hip_start and abs(float(np.median(facing))) >= FACING_MIN * margin:
            side = float(np.median([x for _, x, _ in head_end])) - float(np.median([x for _, x, _ in hip_start]))
            if abs(side) / scale >= DIRECTION_MIN * margin:
                result["direction"] = "forward" if np.sign(side) == np.sign(np.median(facing)) else "backward"
        slide = x_shift((15, 16))
        if slide is not None:
            if abs(slide) >= ANKLE_SLIDE_TORSOS * margin:
                result["ankle_slide"] = True
            elif abs(slide) <= ANKLE_STILL_TORSOS:
                result["ankle_slide"] = False

    # 3. Ternary rules: a pattern needs positive evidence; a conflict is unclear.
    hip_shift = x_shift(HIPS)
    compact = hip_shift is not None and abs(hip_shift) < COLLAPSE_HIP_SHIFT
    arms, direction, slid = result["arms"], result["direction"], result["ankle_slide"]
    if observable:
        crumple = (leads("knees", "hips") is True or leads("upper", "hips") is True
                   or (together("hips", "upper") and ("knees" not in crossed or together("knees", "hips"))))
        collapse = crumple and arms is False and compact
    else:  # never from unknown arms: only knees clearly first, straight down
        collapse = leads("knees", "hips") is True and leads("knees", "upper") is True and compact
    trip = (observable and direction == "forward"
            and (leads("hands", "hips") is True or arms is True) and slid is not True)
    slip = (observable and (direction == "backward" or (leads("hips", "upper") is True and slid is True))
            and not trip)
    found = [name for name, hit in (("collapse", collapse), ("trip", trip), ("slip", slip)) if hit]
    result["pattern"] = found[0] if len(found) == 1 else "unclear"
    return result


# People around a fallen person (phase 2) ---------------------------------------
# Distances are between the people's floor points (bottom centre of each box),
# in the fallen person's torso lengths. A standing adult is about 3 torso lengths
# tall, so 6 torso lengths is roughly two body lengths.
NEARBY_TORSOS = 6.0        # closer than this = "nearby"
WITH_THEM_TORSOS = 2.5     # closer than this (about arm's reach + kneeling) ...
WITH_THEM_S = 2.0          # ...for this long = "with them" (someone is helping)
APPROACH_TORSOS = 1.0      # got this much closer ...
APPROACH_S = 2.0           # ...within this many seconds = "coming over"
NO_RESPONSE_S = 20.0       # people nearby this long and nobody with them = "not responded"
DEPTH_RATIO = 2.0          # torso sizes differing more than this = different depth, not near
BYSTANDER_FORGET_S = 3.0   # a bystander unseen this long is dropped from the list
REKEY_S = 1.5              # a new ID appearing this soon after a bystander vanished ...
REKEY_TORSOS = 1.5         # ...about this close to where they were is the same person


def movement_score(history: PoseHistory, span: float = MOVE_SPAN_S) -> float | None:
    """How far the person moved in the last `span` seconds, in torso lengths.

    Compares the average pose of the last MOVE_AVERAGE_S with the average pose
    `span` seconds earlier, so keypoint wobble on a still person averages out.
    Uses the second-largest joint movement: one jittery keypoint is ignored,
    while a moving arm (wrist and elbow) or a turning head still counts.
    None when there is not enough to judge (too few frames or joints, a gap)."""
    samples = history.samples
    if len(samples) < 2:
        return None
    now = samples[-1].t
    recent = [s for s in samples if now - s.t <= MOVE_AVERAGE_S]
    before = [s for s in samples if span <= now - s.t <= span + MOVE_AVERAGE_S]
    if not before:
        return None
    # a gap: the newest "before" frame must be close to `span` ago
    if min(now - s.t for s in before) > span * 1.5:
        return None
    scale = history.body_scale()
    if not scale:
        return None
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN joints are expected
        pose_now = np.nanmean(np.stack([s.joints for s in recent]), axis=0)
        pose_before = np.nanmean(np.stack([s.joints for s in before]), axis=0)
    moved = np.hypot(*(pose_now - pose_before).T) / scale  # NaN where either is missing
    moved = moved[np.isfinite(moved)]
    if len(moved) < MOVE_MIN_JOINTS:
        return None
    return float(np.sort(moved)[-2])


def _mean_pose(samples, ignore_low_limbs: bool) -> np.ndarray:
    """Average joints (NaN-aware); limb joints with a known confidence below
    LIMB_MOVE_CONF are left out of each sample when asked."""
    poses = []
    for sample in samples:
        joints = sample.joints
        if ignore_low_limbs and sample.confs is not None:
            joints = joints.copy()
            conf = sample.confs
            limbs = [i for i in LIMB_JOINTS if i < len(conf) and np.isfinite(conf[i]) and conf[i] < LIMB_MOVE_CONF]
            joints[limbs] = np.nan
        poses.append(joints)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN joints are expected
        return np.nanmean(np.stack(poses), axis=0)


def keypoint_jitter(history: PoseHistory, scale: float, window: float = JITTER_WINDOW_S) -> float:
    """Median frame-to-frame move of the visible core joints over the last
    `window` seconds, in torso lengths, clamped to [0, JITTER_CAP_TORSOS]."""
    samples = history.samples
    now = samples[-1].t if samples else 0.0
    recent = [s for s in samples if now - s.t <= window]
    steps = []
    core = list(CORE_JOINTS)
    for a, b in zip(recent, recent[1:]):
        d = np.hypot(*(b.joints[core] - a.joints[core]).T)
        steps.extend(d[np.isfinite(d)].tolist())
    if not steps or not scale:
        return 0.0
    return float(min(max(np.median(steps) / scale, 0.0), JITTER_CAP_TORSOS))


def movement_assessment(history: PoseHistory, span: float = MOVE_SPAN_S) -> dict | None:
    """Core-weighted movement over the last `span` seconds (Fall Engine v2
    Phase 2). Same windows as movement_score(): the mean pose of the last
    MOVE_AVERAGE_S against the mean pose `span` seconds earlier.

    Returns {"core_shift": second-largest core joint move (largest when only two
    are visible; None below two), "limb_shifts": moves of limb joints whose
    confidence is unknown or >= LIMB_MOVE_CONF, "jitter_torso", "core_thresh",
    "limb_thresh", "moving": core_shift >= core_thresh or two limbs >=
    limb_thresh}, all in torso lengths; None when there is not enough to judge."""
    samples = history.samples
    if len(samples) < 2:
        return None
    now = samples[-1].t
    recent = [s for s in samples if now - s.t <= MOVE_AVERAGE_S]
    before = [s for s in samples if span <= now - s.t <= span + MOVE_AVERAGE_S]
    if not before or min(now - s.t for s in before) > span * 1.5:  # none, or a gap
        return None
    scale = history.body_scale()
    if not scale:
        return None
    moved = np.hypot(*(_mean_pose(recent, True) - _mean_pose(before, True)).T) / scale  # NaN = missing
    core = moved[list(CORE_JOINTS)]
    core = np.sort(core[np.isfinite(core)])
    limbs = moved[list(LIMB_JOINTS)]
    limb_shifts = [float(v) for v in limbs[np.isfinite(limbs)]]
    if len(core) + len(limb_shifts) < MOVE_MIN_JOINTS:
        return None
    core_shift = float(core[-2]) if len(core) >= 3 else float(core[-1]) if len(core) == 2 else None
    jitter = keypoint_jitter(history, scale)
    core_thresh = max(MOVE_THRESHOLD, JITTER_MULT * jitter)
    limb_thresh = max(LIMB_MOVE_THRESHOLD, JITTER_MULT * jitter)
    moving = ((core_shift is not None and core_shift >= core_thresh)
              or sum(v >= limb_thresh for v in limb_shifts) >= 2)
    return {"core_shift": core_shift, "limb_shifts": limb_shifts, "jitter_torso": jitter,
            "core_thresh": core_thresh, "limb_thresh": limb_thresh, "moving": moving}


class PostFallWatch:
    """What one person does after their fall is confirmed.

    Still time only grows on frames where the person is actually seen and can
    be judged, so being hidden behind furniture never counts as lying still."""
    __slots__ = ("confirmed_at", "last_t", "still_s", "longest_still_s", "moved", "last_move_t",
                 "critical_at", "moved_after_critical", "standing_since", "recovered_at",
                 "fall_hip_y", "scale", "move_start_t", "move_run_s", "bystanders", "helpers", "helped_at",
                 "nearby_since", "ever_nearby", "descent", "type_final", "pattern",
                 "scale_reliable", "bystander_debug", "announced",
                 "_priority_held", "_downgrade_since", "_last_seen_t", "_not_fallen_since")

    def __init__(self, t: float, history: PoseHistory):
        self.confirmed_at = self.last_t = t
        self.still_s = self.longest_still_s = 0.0
        self.moved = False
        self.last_move_t = None
        self.critical_at = None           # when still time first reached STILL_CRITICAL_S
        self.moved_after_critical = False
        self.standing_since = None
        self.recovered_at = None
        latest = history.latest
        hips = joint_midpoint(latest.joints, HIPS) if latest is not None else None
        self.fall_hip_y = float(hips[1]) if hips is not None else None  # pixels, at confirmation
        self.scale = history.body_scale()
        # A fallen person never seen standing is measured lying down; lying towards
        # the camera, their torso looks short and is a poor ruler for distances.
        self.scale_reliable = history.scale_source() == "standing"
        self.bystander_debug: dict[int, str] = {}  # person ID -> why near / not near (console)
        self.announced = False                     # analysis summary printed once
        self.move_start_t = None  # first frame of the current run of movement frames
        self.move_run_s = 0.0     # how long that run has lasted (time, not frames)
        self.bystanders: dict[int, dict] = {}  # person ID -> first/current distance, times
        self.helpers: list[int] = []           # who has been with them, in order of arrival
        self.helped_at = None                  # when the first helper reached them
        self.nearby_since = None               # when someone was first nearby
        self.ever_nearby: set[int] = set()
        self.descent = descent_analysis(history)  # sudden / gradual, measured at confirmation
        self.pattern = fall_pattern(history, self.descent)  # collapse / slip / trip (sudden falls)
        self.type_final = False                   # re-measured for TYPE_SETTLE_S, then fixed
        self._priority_held = None                # priority shown (downgrades wait PRIORITY_DWELL_S)
        self._downgrade_since = None              # when the raw priority first fell below it
        self._last_seen_t = t                     # last frame the person was seen (posture now)
        self._not_fallen_since = None             # start of the current run of non-fallen frames

    def update(self, t: float, history: PoseHistory, seen: bool) -> None:
        dt = min(max(t - self.last_t, 0.0), MOVE_MAX_GAP_S)
        self.last_t = t
        if not self.type_final:
            # The hips may still be settling when the fall is confirmed: re-measure briefly.
            if seen:
                self.descent = descent_analysis(history)
                self.pattern = fall_pattern(history, self.descent)
            self.type_final = t - self.confirmed_at >= TYPE_SETTLE_S
        latest = history.latest
        if not seen or latest is None or latest.t != t or self.recovered_at is not None:
            return
        self._last_seen_t = t
        if latest.state == "fallen":
            self._not_fallen_since = None
        elif latest.state != "partial" and self._not_fallen_since is None:
            self._not_fallen_since = t  # a partly visible frame is no evidence of sitting up
        if latest.state == "standing" and self._hips_risen(latest):
            self.standing_since = self.standing_since if self.standing_since is not None else t
            if t - self.standing_since >= RECOVER_S:
                self.recovered_at = t
                return
        else:
            self.standing_since = None
        if t - self.confirmed_at < LANDING_S:
            return  # still landing: settling on the floor is not "moving"
        movement = movement_assessment(history)
        if movement is None:
            return  # not enough to judge: neither moving nor still
        if movement["moving"]:
            self.move_start_t = self.move_start_t if self.move_start_t is not None else t
            self.move_run_s = t - self.move_start_t
        else:
            self.move_start_t, self.move_run_s = None, 0.0
        sustained = self.move_run_s >= MOVE_SUSTAIN_S  # brief twitches never count
        if sustained:
            self.moved = True
            self.last_move_t = t
        core_shift = movement["core_shift"]
        purposeful = sustained and (self.move_run_s >= PURPOSEFUL_MOVE_S
                                    or (core_shift is not None and core_shift >= PURPOSEFUL_CORE_SHIFT))
        if purposeful:
            self.still_s = 0.0  # honest: seconds since the last purposeful movement
            if self.critical_at is not None:
                self.moved_after_critical = True  # same movement that resets still time
            return
        self.still_s += dt
        self.longest_still_s = max(self.longest_still_s, self.still_s)
        if self.still_s >= self.still_critical_s() and self.critical_at is None:
            self.critical_at = t

    def still_critical_s(self) -> float:
        """Stillness that makes this fall critical (STILL_CRITICAL_BY_PATTERN)."""
        pattern = self.pattern.get("pattern") if isinstance(self.pattern, dict) else None
        return STILL_CRITICAL_BY_PATTERN.get(pattern, STILL_CRITICAL_BY_PATTERN["default"])

    def update_bystanders(self, t: float, fallen_box, others) -> None:
        """`others`: (person ID, box, torso px or None, posture state) for every
        other person seen in this frame. A new bystander must be standing when
        first seen (so someone else who fell is not a helper); after that they
        count whatever their posture, because a helper kneels or crouches."""
        if self.recovered_at is not None:
            return
        fx, fy = (fallen_box[0] + fallen_box[2]) / 2, fallen_box[3]
        scale = self.scale
        if not scale:
            return
        seen_now = {o[0] for o in others}
        for pid, box, torso, state in others:
            known = self.bystanders.get(pid)
            if self.scale_reliable:
                unit = scale
                if torso and max(torso, scale) / min(torso, scale) > DEPTH_RATIO:
                    self.bystander_debug[pid] = (f"skipped: body size {max(torso, scale) / min(torso, scale):.1f}x "
                                                 "different (different distance from the camera)")
                    continue  # much nearer to or farther from the camera: not really close
            else:
                # The fallen person was never seen standing: measure in the other
                # person's own torso lengths instead (their size is reliable when
                # they are standing), and skip the depth check, which needs both.
                unit = torso or scale
            bx, by = (box[0] + box[2]) / 2, box[3]
            distance = float(np.hypot(bx - fx, by - fy)) / unit
            self.bystander_debug[pid] = (f"{distance:.1f} torso lengths away"
                                         + (" (nearby)" if distance <= NEARBY_TORSOS else " (not nearby)"))
            if known is None and state != "standing":
                # Kneeling down can change a helper's box so much that the tracker
                # gives them a new ID: take over a bystander who just vanished here.
                lost = [old for old, b in self.bystanders.items() if old not in seen_now
                        and t - b["last_t"] <= REKEY_S and abs(b["d"] - distance) <= REKEY_TORSOS]
                if not lost:
                    continue  # never seen standing: someone else who fell is not a helper
                old = min(lost, key=lambda o: abs(self.bystanders[o]["d"] - distance))
                known = self.bystanders[pid] = self.bystanders.pop(old)
                self.helpers = [pid if h == old else h for h in self.helpers]
                if old in self.ever_nearby:
                    self.ever_nearby.discard(old)
                    self.ever_nearby.add(pid)
            if known is None:
                known = self.bystanders[pid] = {"trail": deque(), "close_since": None}
            known["d"], known["last_t"] = distance, t
            trail = known["trail"]  # (time, distance) over the last APPROACH_S + 1 s
            trail.append((t, distance))
            while trail and t - trail[0][0] > APPROACH_S + 1.0:
                trail.popleft()
            if distance <= NEARBY_TORSOS:
                self.ever_nearby.add(pid)
                if self.nearby_since is None:
                    self.nearby_since = t
            if distance <= WITH_THEM_TORSOS:
                known["close_since"] = known["close_since"] if known["close_since"] is not None else t
                if t - known["close_since"] >= WITH_THEM_S and pid not in self.helpers:
                    self.helpers.append(pid)
                    if self.helped_at is None:
                        self.helped_at = t
            else:
                known["close_since"] = None
        for pid in [pid for pid, b in self.bystanders.items() if t - b["last_t"] > BYSTANDER_FORGET_S]:
            del self.bystanders[pid]

    @staticmethod
    def _closing_in(bystander: dict, t: float) -> bool:
        """Distance dropped by APPROACH_TORSOS within the last APPROACH_S seconds."""
        recent = [d for when, d in bystander["trail"] if t - when <= APPROACH_S]
        return bool(recent) and max(recent) - bystander["d"] >= APPROACH_TORSOS

    def helper_ids(self, t: float) -> set[int]:
        """Bystanders (seen standing when they came) now near this person. While
        their torso stays upright, their kneeling or crouching is not counted as
        a fall of their own (see PersonTracker.update)."""
        if self.recovered_at is not None:
            return set()
        return {pid for pid, b in self._current(t).items() if b["d"] <= NEARBY_TORSOS}

    def _current(self, t: float) -> dict[int, dict]:
        return {pid: b for pid, b in self.bystanders.items() if t - b["last_t"] <= 0.5}

    def _hips_risen(self, sample: PoseSample) -> bool:
        """Standing posture AND hips clearly higher than at the fall, so a person
        lying towards the camera (which can look upright) is not called 'got up'."""
        hips = joint_midpoint(sample.joints, HIPS)
        if hips is None or self.fall_hip_y is None or not self.scale:
            return True  # nothing to compare: trust the posture rule
        return (self.fall_hip_y - float(hips[1])) / self.scale >= RECOVER_RISE

    def status(self, t: float) -> str:
        """'recovered', 'still' (critical), 'moving', or 'watching' (not judged yet)."""
        if self.recovered_at is not None:
            return "recovered"
        if self.still_s >= self.still_critical_s():
            return "still"
        if self.last_move_t is not None and t - self.last_move_t <= MOVING_RECENT_S:
            return "moving"
        return "watching"

    def report(self, t: float) -> dict:
        """Plain values for the GUI thread (sent with each frame)."""
        report = {
            "status": self.status(t),
            "still_s": round(self.still_s, 1),
            "longest_still_s": round(self.longest_still_s, 1),
            "since_fall_s": round(t - self.confirmed_at, 1),
            "moved": self.moved,
            "critical": self.critical_at is not None,
            "moved_after_critical": self.moved_after_critical,
            "down_s": round((self.recovered_at or t) - self.confirmed_at, 1),
            "fall_type": self.descent["type"],
            "descent_s": self.descent["descent_s"],
            "borderline": self.descent["borderline"],
            "type_note": self.descent["reason"],
            "start_posture": self.descent.get("start_posture"),
            "v_hip_peak": self.descent.get("v_hip_peak"),
            "omega_peak": self.descent.get("omega_peak"),
            "view_quality": self.descent.get("view_quality"),
            "type_final": self.type_final,
            **self.pattern,
            **self.bystander_report(t),
        }
        report["critical_basis"] = critical_basis(report)
        report["posture_now"] = self.posture_now(t)
        report["priority"] = self.held_priority(t, priority_of(report))
        return report

    def held_priority(self, t: float, raw: str) -> str:
        """Upgrades and "recovered" apply at once; a lower raw priority must hold
        for PRIORITY_DWELL_S before the shown priority drops (no flicker). The
        same time gives the same answer, so reporting twice changes nothing."""
        held = self._priority_held
        if held is None or raw == "recovered" or raw == held or held == "recovered" \
                or PRIORITIES.index(raw) < PRIORITIES.index(held):
            self._priority_held, self._downgrade_since = raw, None
            return raw
        if self._downgrade_since is None:
            self._downgrade_since = t
        if t - self._downgrade_since >= PRIORITY_DWELL_S:
            self._priority_held, self._downgrade_since = raw, None
            return raw
        return held

    def posture_now(self, t: float) -> str:
        """'standing' (got up), 'unknown' (not seen for POSTURE_SEEN_S), 'sitting'
        (seen not fallen for SIT_HOLD_S, not got up) or 'lying'."""
        if self.recovered_at is not None:
            return "standing"
        if t - self._last_seen_t >= POSTURE_SEEN_S:
            return "unknown"
        if self._not_fallen_since is not None and self._last_seen_t - self._not_fallen_since >= SIT_HOLD_S:
            return "sitting"
        return "lying"

    def bystander_report(self, t: float) -> dict:
        current = self._current(t)
        nearby = sorted(pid for pid, b in current.items() if b["d"] <= NEARBY_TORSOS)
        with_them = sorted(pid for pid, b in current.items()
                           if b["close_since"] is not None and t - b["close_since"] >= WITH_THEM_S)
        approaching = sorted(pid for pid, b in current.items() if pid not in with_them
                             and self._closing_in(b, t) and b["d"] <= NEARBY_TORSOS * 1.5)
        no_response = (self.helped_at is None and self.nearby_since is not None
                       and t - self.nearby_since >= NO_RESPONSE_S and not approaching)
        return {
            "nearby": nearby,              # other people within ~2 body lengths now
            "with_them": with_them,        # within reach for 2 s or more now
            "approaching": approaching,    # coming closer, not with them yet
            "helpers": list(self.helpers), # everyone who has been with them
            "help_after_s": round(self.helped_at - self.confirmed_at, 1) if self.helped_at is not None else None,
            "ever_nearby": sorted(self.ever_nearby),
            "no_response": no_response,    # people nearby for 20 s, nobody came
        }

    def expired(self, t: float) -> bool:
        return self.recovered_at is not None and t - self.recovered_at > WATCH_KEEP_S


def watch_label(report: dict | None) -> str:
    """Short text added to a person's label on the video."""
    if not report:
        return ""
    status = report["status"]
    kind = report.get("fall_type")
    prefix = f" ({kind})" if kind in ("sudden", "gradual") else ""
    if kind in ("sudden", "gradual") and report.get("pattern") == "unclear" and report.get("type_final"):
        prefix = f" ({kind}, pattern unclear)"
    if report.get("pattern") in PATTERN_TEXT:
        prefix = f" ({VIDEO_LABEL.get(report['pattern'], report['pattern'])})"
    elif kind == "unclear" and report.get("type_final"):
        prefix = f" (type unclear: {SHORT_REASON.get(report.get('type_note', ''), 'see console')})"
    return prefix + _status_label(report, status)


# Why a fall type is unclear, in a few ASCII words for the video label.
SHORT_REASON = {
    "too few frames with the hips visible": "hips not visible",
    "body size unknown": "body not visible",
    "not seen standing before the fall": "not seen standing first",
    "the hips hardly dropped (sitting, or already low)": "hips hardly dropped",
    "the start of the fall is not in view": "start not in view",
    "too few frames during the fall (low frame rate)": "frame rate too low",
}


def watch_summary(person_id: int, watch: "PostFallWatch") -> str:
    """One console line explaining what the analysis decided for a fallen person."""
    report = watch.report(watch.last_t)
    kind = report["fall_type"]
    how = (f"{kind} ({report['descent_s']:.2f} s)" if report.get("descent_s") is not None
           else f"unclear ({report.get('type_note') or 'no reason'})")
    pattern = report.get("pattern")
    if pattern:
        signs = pattern_detail(report)
        how += f", pattern {pattern}" + (f" [{signs}]" if signs else "")
    scale = f"{watch.scale:.0f} px" if watch.scale else "unknown"
    ruler = "standing frames" if watch.scale_reliable else "not seen standing: other people's own size"
    others = "; ".join(f"#{pid} {text}" for pid, text in sorted(watch.bystander_debug.items())) or "nobody else seen"
    return (f"[analysis] #{person_id}: {how}; priority {report['priority']}; "
            f"body scale {scale} ({ruler}); others: {others}")


def _status_label(report: dict, status: str) -> str:
    if status == "still":
        return f" - NO MOVEMENT {report['still_s']:.0f} s"
    if status == "moving":
        return " - moving"
    if status == "recovered":
        return " - got up"
    if report.get("with_them"):
        return " - helper with them"
    return ""


def bystander_label(fallen_reports: dict, person_id: int) -> str:
    """Label suffix for a person who is with, or coming to, someone who fell."""
    for fallen_id, report in fallen_reports.items():
        if person_id in report.get("with_them", ()):
            return f" - with #{fallen_id}"
        if person_id in report.get("approaching", ()):
            return f" - going to #{fallen_id}"
    for fallen_id, report in fallen_reports.items():
        if person_id in report.get("nearby", ()):
            return f" - near #{fallen_id}"
    return ""

