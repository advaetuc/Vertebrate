"""Fall Engine v2 Phase 2: core-weighted movement, adaptive jitter floor,
time-based debounce and honest elapsed stillness (synthetic, no camera).

Run from the project folder:
    Windows  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
    macOS    .venv/bin/python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app_modules import fallanalysis as fa  # noqa: E402

FPS = 15
T0 = 1000.0
CONFIRM_FRAME = 5
# Phase 1 code on the clean series below: critical 16.467 s after confirmation
# (247 frames at 15 fps). Phase 2 must match it to within one frame.
CLEAN_CRITICAL_AFTER_S = 16.467
REPORT_KEYS = {
    "status", "still_s", "longest_still_s", "since_fall_s", "moved", "critical",
    "moved_after_critical", "down_s", "fall_type", "descent_s", "borderline", "type_note",
    "type_final", "first_contact", "direction", "arms", "nearby", "with_them", "approaching",
    "helpers", "help_after_s", "ever_nearby", "no_response", "priority",
    "start_posture", "v_hip_peak", "omega_peak", "view_quality",  # added in Phase 3
    "critical_basis", "posture_now",  # added in Phase 4
}
WRIST_ELBOW = [7, 9]


def lying_pose(s, cx=600.0, y=500.0):
    """Someone lying on their side, head to the left; torso length exactly s px.
    Eyes and ears (1-4) are left at 0, 0 (not detected)."""
    k = np.zeros((17, 2), np.float32)
    k[0] = (cx - 1.4 * s, y)
    k[5], k[6] = (cx - s, y - 0.1 * s), (cx - s, y + 0.1 * s)
    k[7], k[8] = (cx - 0.6 * s, y - 0.15 * s), (cx - 0.6 * s, y + 0.15 * s)
    k[9], k[10] = (cx - 0.2 * s, y - 0.15 * s), (cx - 0.2 * s, y + 0.15 * s)
    k[11], k[12] = (cx, y - 0.08 * s), (cx, y + 0.08 * s)
    k[13], k[14] = (cx + 0.9 * s, y - 0.08 * s), (cx + 0.9 * s, y + 0.08 * s)
    k[15], k[16] = (cx + 1.8 * s, y - 0.08 * s), (cx + 1.8 * s, y + 0.08 * s)
    return k


def watch_lying(s=90, seconds=25.0, jitter=0.0, seed=0, fps=FPS, pose_at=None, confs=None, probe=None):
    """Feed a lying person to a PoseHistory and a PostFallWatch started at frame
    CONFIRM_FRAME. pose_at(t, base) may change the pose at clip time t;
    probe(t, watch) is called after each update."""
    rng = np.random.default_rng(seed)
    history, watch, base = fa.PoseHistory(), None, lying_pose(s)
    for i in range(int(seconds * fps)):
        t = i / fps
        k = base.copy() if pose_at is None else pose_at(t, base.copy())
        if jitter:
            k = k + rng.normal(0, jitter, k.shape).astype(np.float32)
        k[1:5] = 0
        seen = k[(k[:, 0] > 0) & (k[:, 1] > 0)]
        box = (*(seen.min(0) - 10), *(seen.max(0) + 10))
        history.append(T0 + t, box, k, "fallen", confs)
        if i == CONFIRM_FRAME:
            watch = fa.PostFallWatch(T0 + t, history)
        elif watch is not None:
            watch.update(T0 + t, history, True)
            if probe:
                probe(t, watch)
    return watch


def critical_after(watch):
    return None if watch.critical_at is None else watch.critical_at - watch.confirmed_at


class JitterTest(unittest.TestCase):
    def test_still_person_with_jitter_reaches_critical_at_every_size(self):
        """5 px of keypoint jitter is 0.125 torso lengths on a 40 px torso: the
        Phase 1 rule (fixed 0.15 threshold, 2 frames) kept resetting it."""
        for s in (40, 80, 160):
            for seed in range(3):
                with self.subTest(torso_px=s, seed=seed):
                    watch = watch_lying(s, jitter=5.0, seed=seed)
                    self.assertGreaterEqual(watch.longest_still_s, fa.STILL_CRITICAL_S)
                    self.assertIsNotNone(watch.critical_at)
                    self.assertFalse(watch.moved)
                    self.assertEqual(watch.report(watch.last_t)["priority"], "critical")

    def test_clean_still_series_keeps_its_timing(self):
        for fps in (15, 30):
            with self.subTest(fps=fps):
                after = critical_after(watch_lying(jitter=0.0, fps=fps))
                self.assertAlmostEqual(after, CLEAN_CRITICAL_AFTER_S, delta=1.0 / fps + 1e-6)

    def test_jitter_floor_raises_thresholds(self):
        history = fa.PoseHistory()
        rng = np.random.default_rng(0)
        for i in range(60):
            k = lying_pose(40) + rng.normal(0, 5.0, (17, 2)).astype(np.float32)
            k[1:5] = 0
            history.append(T0 + i / FPS, (0, 0, 10, 10), k, "fallen")
        result = fa.movement_assessment(history)
        self.assertGreater(result["jitter_torso"], 0.1)
        self.assertLessEqual(result["jitter_torso"], fa.JITTER_CAP_TORSOS)
        self.assertGreater(result["core_thresh"], fa.MOVE_THRESHOLD)
        self.assertFalse(result["moving"])


class DebounceTest(unittest.TestCase):
    def test_brief_twitch_does_not_reset_stillness(self):
        """Wrist and elbow jump 0.6 torso lengths for 0.2 s, then go back."""
        def twitch(t, k):
            if 8.0 <= t < 8.2:
                k[WRIST_ELBOW, 1] -= 0.6 * 90
            return k
        log = {}
        watch = watch_lying(seconds=12, pose_at=twitch, probe=lambda t, w: log.setdefault(round(t, 3), w.still_s))
        before, after = log[round(7.0 + 14 / FPS, 3)], log[round(11.0 + 14 / FPS, 3)]
        self.assertGreater(after, before + 3.5)  # kept counting through the twitch
        self.assertAlmostEqual(watch.still_s, watch.longest_still_s)

    def test_sustained_purposeful_movement_resets_and_marks_moved(self):
        """After critical, the arm moves steadily for 2 s (limbs only)."""
        def reach(t, k):
            progress = min(max(t - 20.0, 0.0), 2.0)
            k[WRIST_ELBOW, 1] -= 0.6 * 90 * progress  # 0.6 torso lengths per second
            return k
        resets = []
        def probe(t, w):
            if 20.0 < t and w.still_s == 0.0 and not resets:
                resets.append((t, w.move_run_s))
        watch = watch_lying(seconds=22.5, pose_at=reach, probe=probe)
        self.assertTrue(resets)
        self.assertGreaterEqual(resets[0][1], fa.PURPOSEFUL_MOVE_S)  # via the 1.2 s rule
        self.assertTrue(watch.moved)
        self.assertTrue(watch.moved_after_critical)
        self.assertGreater(watch.longest_still_s, fa.STILL_CRITICAL_S)
        self.assertLess(watch.still_s, 1.0)

    def test_large_core_shift_resets_before_1_2_s(self):
        """The whole body shifts 0.6 torso lengths in 0.3 s (rolled over)."""
        def roll(t, k):
            k[:, 1] += 0.6 * 90 * min(max((t - 10.0) / 0.3, 0.0), 1.0)
            return k
        resets = []
        def probe(t, w):
            if t > 10.0 and w.still_s == 0.0 and not resets:
                resets.append(w.move_run_s)
        watch = watch_lying(seconds=13, pose_at=roll, probe=probe)
        self.assertTrue(resets)
        self.assertGreaterEqual(resets[0], fa.MOVE_SUSTAIN_S)
        self.assertLess(resets[0], fa.PURPOSEFUL_MOVE_S)  # the core-shift rule, not the time rule
        self.assertTrue(watch.moved)
        self.assertFalse(watch.moved_after_critical)  # it was before critical

    def test_low_confidence_limb_wobble_is_ignored(self):
        """Limb joints wobble 0.5 torso lengths with confidence 0.40 (kept in the
        history, above LIMB_KP_CONF, but below LIMB_MOVE_CONF)."""
        conf = np.full(17, 0.9, np.float32)
        conf[list(fa.LIMB_JOINTS)] = 0.40
        rng = np.random.default_rng(3)
        def wobble(t, k):
            k[list(fa.LIMB_JOINTS)] += rng.normal(0, 0.5 * 90, (8, 2)).astype(np.float32)
            return k
        watch = watch_lying(seconds=20, pose_at=wobble, confs=conf)
        self.assertFalse(watch.moved)
        self.assertIsNotNone(watch.critical_at)
        # The same wobble with confident limbs is movement.
        rng = np.random.default_rng(3)
        self.assertTrue(watch_lying(seconds=20, pose_at=wobble, confs=np.full(17, 0.9, np.float32)).moved)


class CompatibilityTest(unittest.TestCase):
    def test_report_keys_unchanged(self):
        watch = watch_lying(seconds=4)
        report = watch.report(watch.last_t)
        pattern_keys = set(watch.pattern)
        self.assertEqual(set(report) - pattern_keys, REPORT_KEYS - {"first_contact", "direction", "arms"})
        self.assertTrue({"first_contact", "direction", "arms"} <= set(report))

    def test_movement_score_still_available(self):
        history = fa.PoseHistory()
        for i in range(30):
            history.append(T0 + i / FPS, (0, 0, 10, 10), lying_pose(90), "fallen")
        self.assertAlmostEqual(fa.movement_score(history), 0.0)
        self.assertEqual(fa.STILL_CRITICAL_BY_PATTERN["default"], fa.STILL_CRITICAL_S)


if __name__ == "__main__":
    unittest.main()
