"""Synthetic 3-D stick-figure falls seen from different camera angles (test
helper, no camera or model). Not a test module itself.

Body coordinates (metres): f = the way the person faces, l = their left,
u = up. The camera is orthographic; `azimuth` is the angle between the camera
axis and the person's facing direction: 90 = side-on (forward movement is
sideways on screen), 0 = front-on (forward movement is towards the camera).
Image x = f * sin(azimuth) + l * cos(azimuth); image y = floor - u.
Torso (shoulder centre to hip centre) = 0.5 m = 90 px.
"""
import numpy as np

PX_PER_M = 180.0
FLOOR_Y, CENTER_X = 650.0, 640.0
SCENARIOS = ("collapse", "slip", "trip", "sit_down", "controlled")
EXPECTED = {  # (fall type, pattern)
    "collapse": ("sudden", "collapse"), "slip": ("sudden", "slip"), "trip": ("sudden", "trip"),
    "sit_down": ("gradual", "controlled"), "controlled": ("gradual", "controlled"),
}
NOSE, SHOULDERS, ELBOWS, WRISTS, HIPS, KNEES, ANKLES = 0, (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)


def standing_pose():
    """17 x 3 (f, l, u); eyes and ears (1-4) are NaN (not detected)."""
    p = np.full((17, 3), np.nan)
    p[NOSE] = (0.10, 0.0, 1.62)
    for side, sign in ((0, 1), (1, -1)):  # COCO: odd index = left, even = right
        p[SHOULDERS[side]] = (0.0, 0.19 * sign, 1.40)
        p[ELBOWS[side]] = (0.0, 0.21 * sign, 1.12)
        p[WRISTS[side]] = (0.02, 0.21 * sign, 0.86)
        p[HIPS[side]] = (0.0, 0.10 * sign, 0.90)
        p[KNEES[side]] = (0.02, 0.10 * sign, 0.48)
        p[ANKLES[side]] = (0.0, 0.10 * sign, 0.06)
    return p


def _pair(p, idx, f, l, u, spread=None):
    """Set a left/right joint pair at (f, +/-l, u); `spread` overrides l per side."""
    for side, sign in ((0, 1), (1, -1)):
        p[idx[side]] = (f, l * sign if spread is None else spread[side], u)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class Motion:
    """Joints move from pose A to pose B, each group with its own delay and
    duration (as shares of the motion), optionally through a control point."""

    def __init__(self, start, end, duration, timing, via=None):
        self.start, self.end, self.duration = start, end, duration
        self.timing = timing          # joint index -> (delay share, duration share)
        self.via = via or {}          # joint index -> control point (f, l, u) of a quadratic curve

    def at(self, t):
        pose = self.start.copy()
        for j in range(17):
            delay, share = self.timing.get(j, (0.0, 1.0))
            g = smoothstep((t / self.duration - delay) / share) if self.duration > 0 else 1.0
            a, b = self.start[j], self.end[j]
            if j in self.via:
                c = np.asarray(self.via[j], dtype=float)
                pose[j] = (1 - g) ** 2 * a + 2 * (1 - g) * g * c + g * g * b
            else:
                pose[j] = a + (b - a) * g
        return pose


def _timing(groups):
    out = {}
    for joints, value in groups:
        for j in (joints if isinstance(joints, tuple) else (joints,)):
            out[j] = value
    return out


def scenario(name):
    """List of (Motion, start time) phases after 1.2 s of standing."""
    s = standing_pose()
    if name == "trip":       # forwards, hands reach out and land first, feet stay
        e = s.copy()
        e[NOSE] = (1.60, 0.0, 0.12)
        _pair(e, SHOULDERS, 1.38, 0.19, 0.15)
        _pair(e, ELBOWS, 1.62, 0.25, 0.15)
        _pair(e, WRISTS, 1.80, 0.25, 0.04)
        _pair(e, HIPS, 0.88, 0.10, 0.12)
        _pair(e, KNEES, 0.45, 0.10, 0.10)
        timing = _timing([(WRISTS, (0.0, 0.55)), (ELBOWS, (0.0, 0.7)), (HIPS, (0.15, 0.85)),
                          ((NOSE,) + SHOULDERS, (0.1, 0.9)), (KNEES, (0.15, 0.85))])
        via = {9: (0.75, 0.25, 1.00), 10: (0.75, -0.25, 1.00), 7: (0.6, 0.25, 1.25), 8: (0.6, -0.25, 1.25)}
        return [(Motion(s, e, 0.65, timing, via), 1.2)]
    if name == "slip":       # feet slide forwards, hips drop first, falls backwards; the hands
                             # go back to the floor only just after the hips (the case the old
                             # "hands win a 0.1 s tie" rule read as a trip)
        e = s.copy()
        e[NOSE] = (-0.85, 0.0, 0.15)
        _pair(e, SHOULDERS, -0.65, 0.19, 0.12)
        _pair(e, ELBOWS, -0.75, 0.40, 0.10)
        _pair(e, WRISTS, -0.85, 0.55, 0.05)
        _pair(e, HIPS, -0.15, 0.10, 0.12)
        _pair(e, KNEES, 0.30, 0.10, 0.14)
        _pair(e, ANKLES, 0.75, 0.10, 0.06)
        timing = _timing([(ANKLES, (0.0, 0.45)), (HIPS, (0.0, 0.6)), (KNEES, (0.1, 0.65)),
                          ((NOSE,) + SHOULDERS, (0.3, 0.7)), (ELBOWS, (0.05, 0.6)), (WRISTS, (0.05, 0.55))])
        via = {9: (-0.45, 0.45, 0.7), 10: (-0.45, -0.45, 0.7), 7: (-0.35, 0.35, 1.0), 8: (-0.35, -0.35, 1.0)}
        return [(Motion(s, e, 0.6, timing, via), 1.2)]
    if name == "collapse":   # knees buckle first, drops straight down, topples to the left, arms limp
        e = s.copy()
        e[NOSE] = (0.15, 0.95, 0.15)
        _pair(e, SHOULDERS, 0.12, 0.0, 0.15, spread=(0.80, 0.55))
        _pair(e, ELBOWS, 0.18, 0.0, 0.10, spread=(0.62, 0.42))
        _pair(e, WRISTS, 0.20, 0.0, 0.06, spread=(0.45, 0.30))
        _pair(e, HIPS, 0.08, 0.0, 0.14, spread=(0.32, 0.18))
        _pair(e, KNEES, 0.28, 0.0, 0.08, spread=(0.20, 0.02))
        _pair(e, ANKLES, 0.0, 0.0, 0.05, spread=(0.10, -0.10))
        timing = _timing([(KNEES, (0.0, 0.45)), (HIPS, (0.2, 0.7)), (WRISTS + ELBOWS, (0.25, 0.75)),
                          ((NOSE,) + SHOULDERS, (0.3, 0.7))])
        return [(Motion(s, e, 0.85, timing), 1.2)]
    if name == "sit_down":   # sits on the floor over 2.5 s, pauses, rolls back to lying
        sit = s.copy()
        sit[NOSE] = (0.0, 0.0, 0.85)
        _pair(sit, SHOULDERS, -0.10, 0.19, 0.65)
        _pair(sit, ELBOWS, -0.02, 0.21, 0.42)
        _pair(sit, WRISTS, 0.10, 0.21, 0.30)
        _pair(sit, HIPS, -0.10, 0.10, 0.15)
        _pair(sit, KNEES, 0.35, 0.10, 0.40)
        _pair(sit, ANKLES, 0.55, 0.10, 0.05)
        lie = sit.copy()
        lie[NOSE] = (-0.80, 0.0, 0.12)
        _pair(lie, SHOULDERS, -0.60, 0.19, 0.12)
        _pair(lie, ELBOWS, -0.40, 0.24, 0.08)
        _pair(lie, WRISTS, -0.15, 0.24, 0.05)
        _pair(lie, HIPS, -0.10, 0.10, 0.12)
        return [(Motion(s, sit, 2.5, {}), 1.2), (Motion(sit, lie, 1.0, {}), 4.7)]
    if name == "controlled":  # kneels over 1.6 s, then lowers onto the left side over 3 s
        kneel = s.copy()
        kneel[NOSE] = (0.12, 0.0, 1.18)
        _pair(kneel, SHOULDERS, 0.02, 0.19, 0.98)
        _pair(kneel, ELBOWS, 0.02, 0.21, 0.72)
        _pair(kneel, WRISTS, 0.06, 0.21, 0.48)
        _pair(kneel, HIPS, 0.0, 0.10, 0.50)
        _pair(kneel, KNEES, 0.20, 0.10, 0.08)
        _pair(kneel, ANKLES, -0.25, 0.10, 0.05)
        side = kneel.copy()
        side[NOSE] = (0.12, 0.92, 0.12)
        _pair(side, SHOULDERS, 0.10, 0.0, 0.12, spread=(0.80, 0.62))
        _pair(side, ELBOWS, 0.12, 0.0, 0.08, spread=(0.55, 0.40))
        _pair(side, WRISTS, 0.15, 0.0, 0.05, spread=(0.40, 0.28))
        _pair(side, HIPS, 0.05, 0.0, 0.14, spread=(0.30, 0.15))
        _pair(side, KNEES, 0.35, 0.0, 0.08, spread=(0.15, 0.02))
        _pair(side, ANKLES, 0.0, 0.0, 0.05, spread=(0.05, -0.10))
        return [(Motion(s, kneel, 1.6, {}), 1.2), (Motion(kneel, side, 3.0, {}), 2.8)]
    raise ValueError(name)


def pose_at(name, t, phases=None):
    phases = phases or scenario(name)
    pose = standing_pose()
    for motion, start in phases:
        if t >= start:
            pose = motion.at(t - start)
    return pose


def project(pose, azimuth_deg):
    """17 x 2 pixels; joints not detected are 0, 0 (as YOLO reports them)."""
    a = np.radians(azimuth_deg)
    out = np.zeros((17, 2), np.float32)
    ok = np.isfinite(pose).all(axis=1)
    x = pose[:, 0] * np.sin(a) + pose[:, 1] * np.cos(a)
    out[ok, 0] = CENTER_X + PX_PER_M * x[ok]
    out[ok, 1] = FLOOR_Y - PX_PER_M * pose[ok, 2]
    return out


def clip_frames(name, azimuth_deg, fps, seed, noise_px=1.5, seconds=None):
    """(times, keypoints per frame) for a whole clip, with Gaussian keypoint noise."""
    phases = scenario(name)
    end = max(start + motion.duration for motion, start in phases)
    seconds = seconds or end + 3.0
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(int(seconds * fps)):
        t = i / fps
        k = project(pose_at(name, t, phases), azimuth_deg)
        seen = k[:, 0] > 0
        k[seen] += rng.normal(0, noise_px, (int(seen.sum()), 2)).astype(np.float32)
        frames.append((t, k))
    return frames
