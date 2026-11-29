"""Pure-NumPy kinematics for the fall analysis (Fall Engine v2 Phase 3).

No Qt and no other app module: every function takes arrays (or objects with
`joints` and `state`) and returns plain values. Image y grows downwards.
Joints are COCO-17 in pixels, NaN where not visible.

At 15 fps a fall spans only 6-15 frames, so (blueprint §2.2): velocities are
least-squares slopes over >= 0.3 s, part timings use the 50 % crossing of
each part's own drop (where its slope is steepest), and joints are smoothed
with a centred 3-point median (the same one-frame lag for every joint, so the
order in which body parts move is preserved).
"""
from __future__ import annotations

import warnings

import numpy as np

SHOULDERS = (5, 6)
HIPS = (11, 12)
MIN_SLOPE_WINDOW_S = 0.30  # least-squares velocity window
TILT_MIN_PROJECTED = 0.35  # torso shorter than this share of l0 on screen: tilt unknown
VIEW_SIDE_MAX = 0.42       # standing shoulder width / l0 at or below this = side-on
VIEW_FRONT_MIN = 0.60      # ...at or above this = front-on; between = oblique


def _nanmedian(stack: np.ndarray, axis: int = 0) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices are expected
        return np.nanmedian(stack, axis=axis)


def median_filter_3(arr) -> np.ndarray:
    """Centred 3-point median along axis 0 (time) of any shape (n, ...).

    NaN-aware: missing neighbours are ignored, but a missing value stays NaN
    (nothing is invented). The first and last samples are kept (edges are
    padded by repeating them), so every joint has the same lag."""
    a = np.asarray(arr, dtype=np.float64)
    if a.shape[0] < 3:
        return a.copy()
    prev = np.concatenate([a[:1], a[:-1]])
    nxt = np.concatenate([a[1:], a[-1:]])
    out = _nanmedian(np.stack([prev, a, nxt]), axis=0)
    out[np.isnan(a)] = np.nan
    return out


def windowed_slope(times, values, min_window_s: float = MIN_SLOPE_WINDOW_S) -> np.ndarray:
    """Least-squares slope (units per second) at every sample, over a centred
    window that grows until it covers at least `min_window_s` (counting one
    frame interval per sample: 5 frames at 15 fps, 9 at 30 fps). Near the ends
    the window extends to one side. NaN values are skipped; fewer than 3
    finite points, or a clip shorter than the window, give NaN.

    `values` may be (n,) or (n, ...): each column gets its own slope."""
    t = np.asarray(times, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    n = len(t)
    flat = v.reshape(n, -1)
    out = np.full(flat.shape, np.nan)
    if n < 3:
        return out.reshape(v.shape)
    step = float(np.median(np.diff(t))) if n > 1 else 0.0
    for i in range(n):
        lo = hi = i
        while (t[hi] - t[lo]) + step < min_window_s - 1e-9 and (lo > 0 or hi < n - 1):
            lo, hi = max(lo - 1, 0), min(hi + 1, n - 1)
        if (t[hi] - t[lo]) + step < min_window_s - 1e-9:
            continue
        ts = t[lo:hi + 1]
        for c in range(flat.shape[1]):
            ys = flat[lo:hi + 1, c]
            ok = np.isfinite(ys)
            if ok.sum() < 3:
                continue
            x = ts[ok] - ts[ok].mean()
            denom = float(np.dot(x, x))
            if denom > 0:
                out[i, c] = float(np.dot(x, ys[ok] - ys[ok].mean()) / denom)
    return out.reshape(v.shape)


def _midpoint(joints: np.ndarray, indices) -> np.ndarray | None:
    chosen = np.asarray(joints, dtype=np.float64)[list(indices)]
    chosen = chosen[np.isfinite(chosen).all(axis=1)]
    return chosen.mean(axis=0) if len(chosen) else None


def torso_tilt_deg(joints, l0: float | None) -> float | None:
    """Torso angle from vertical in degrees, independent of the view:
    arccos(clip((hip_y - shoulder_y) / L, -1, 1)) with L = l0, the standing
    torso length, or the torso's length on screen when that is longer (the
    real torso is never shorter than its projection, so a torso rotating in
    the image plane gets its exact angle, and one foreshortened towards the
    camera is measured against l0). 0 = upright, 90 = lying flat. None when
    shoulders or hips are missing, l0 is unknown, or the torso on screen is
    shorter than TILT_MIN_PROJECTED * l0 (pointing at the camera: unreliable)."""
    if not l0 or l0 <= 0:
        return None
    shoulders, hips = _midpoint(joints, SHOULDERS), _midpoint(joints, HIPS)
    if shoulders is None or hips is None:
        return None
    projected = float(np.hypot(*(hips - shoulders)))
    if projected < TILT_MIN_PROJECTED * l0:
        return None
    return float(np.degrees(np.arccos(np.clip((hips[1] - shoulders[1]) / max(l0, projected), -1.0, 1.0))))


def midpoints(joints_seq, indices) -> np.ndarray:
    """(n, 2) mean of the visible joints in `indices` per frame; NaN if none."""
    chosen = np.asarray(joints_seq, dtype=np.float64)[:, list(indices), :]
    visible = np.isfinite(chosen).all(axis=2, keepdims=True)
    count = visible.sum(axis=1)
    total = np.where(visible, chosen, 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def torso_tilt_series(joints_seq, l0: float | None) -> np.ndarray:
    """torso_tilt_deg for each frame of an (n, 17, 2) array; NaN where unknown."""
    seq = np.asarray(joints_seq, dtype=np.float64)
    if not l0 or l0 <= 0 or len(seq) == 0:
        return np.full(len(seq), np.nan)
    d = midpoints(seq, HIPS) - midpoints(seq, SHOULDERS)
    projected = np.hypot(d[:, 0], d[:, 1])
    with np.errstate(invalid="ignore"):
        tilt = np.degrees(np.arccos(np.clip(d[:, 1] / np.maximum(l0, projected), -1.0, 1.0)))
        tilt[~(projected >= TILT_MIN_PROJECTED * l0)] = np.nan  # also NaN where unknown
    return tilt


def view_quality(samples, l0: float | None) -> str:
    """How sideways the camera sees the person, from standing frames with both
    shoulders visible: median |x5 - x6| / l0 <= VIEW_SIDE_MAX -> 'side_on'
    (forward/backward movement is visible), >= VIEW_FRONT_MIN -> 'front_on'
    (it is not), between -> 'oblique'; no such frames or no l0 -> 'unknown'.
    `samples`: objects with `joints` (17 x 2) and `state` ('standing', ...)."""
    if not l0 or l0 <= 0:
        return "unknown"
    widths = []
    for sample in samples:
        if getattr(sample, "state", None) != "standing":
            continue
        a, b = np.asarray(sample.joints, dtype=np.float64)[[5, 6]]
        if np.isfinite(a).all() and np.isfinite(b).all():
            widths.append(abs(a[0] - b[0]) / l0)
    if not widths:
        return "unknown"
    ratio = float(np.median(widths))
    if ratio <= VIEW_SIDE_MAX:
        return "side_on"
    if ratio >= VIEW_FRONT_MIN:
        return "front_on"
    return "oblique"


def crossing_time_50(times, ys, y_start: float, y_end: float, min_drop_px: float) -> float | None:
    """Interpolated time at which `ys` first passes half-way from y_start down
    to y_end (image y grows downwards). None if the part dropped less than
    `min_drop_px` (0.4 torso lengths in the analysis) or never crossed."""
    if y_end - y_start < min_drop_px:
        return None
    level = y_start + 0.5 * (y_end - y_start)
    t = np.asarray(times, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    prev = None
    for i in range(len(t)):
        if not np.isfinite(y[i]):
            continue
        if prev is not None and y[prev] < level <= y[i]:
            return float(t[prev] + (t[i] - t[prev]) * (level - y[prev]) / (y[i] - y[prev]))
        prev = i
    return None
