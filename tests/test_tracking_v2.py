"""Fall Engine v2 Phase 1: keypoint confidence gating, bystander hit
confirmation and the fall-aware matching gate (synthetic, no camera or model).

Run from the project folder:
    Windows  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
    macOS    .venv/bin/python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

from app_modules import fallanalysis as fa  # noqa: E402
from app_modules.common import CONSECUTIVE_FRAMES, posture_state  # noqa: E402
from app_modules.tracking import MIN_TRACK_HITS, PersonTracker  # noqa: E402
from test_fall_analysis import H, W, box_of, lying, standing  # noqa: E402

S = 90  # torso length in pixels


def mirror(k, cx):
    """The same pose reflected left-right about x = cx (zero joints stay zero)."""
    m = k.copy()
    m[:, 0] = np.where(k[:, 0] > 0, 2 * cx - k[:, 0], 0)
    return m


def fall_poses(feet_x, side):
    """Standing, and lying after pivoting about the feet towards `side`."""
    up = standing(feet_x, 650, S)
    down = lying(feet_x - 1.8 * S, 650, S)  # hips land 1.8 torso lengths from the feet
    return up, (down if side == "left" else mirror(down, feet_x))


class Scene:
    """Feeds frames through the same seam as annotate(): posture_state, then update."""

    def __init__(self, fps):
        self.fps, self.i = fps, 0
        self.rng = np.random.default_rng(0)
        self.tracker = PersonTracker()

    def frame(self, people, confs=None):
        kps = [np.where(k > 0, k + self.rng.normal(0, 1.0, k.shape), 0).astype(np.float32) for k in people]
        boxes = [box_of(k, S) for k in kps]
        states = [posture_state(b, k, W, H) for b, k in zip(boxes, kps)]
        tracks = self.tracker.update(boxes, [s == "fallen" for s in states], kps, states,
                                     1000 + self.i / self.fps, confs=confs)
        self.i += 1
        return tracks


def fall(scene, feet_x, side, fall_s=0.3, dropout=(), others=(), seconds=5.0):
    """Person A stands, falls from 1.5 s over `fall_s` seconds and lies down.
    Frames numbered in `dropout` (counted from the start of the fall) miss A.
    Returns the set of IDs A had and, per other person, their set of IDs."""
    up, down = fall_poses(feet_x, side)
    a_ids, other_ids = set(), [set() for _ in others]
    for n in range(int(seconds * scene.fps)):
        t = n / scene.fps
        f = min(max((t - 1.5) / fall_s, 0), 1)
        hidden = 0 < f < 1 and round((t - 1.5) * scene.fps) in dropout
        people = ([] if hidden else [up * (1 - f) + down * f]) + list(others)
        tracks = scene.frame(people)
        if not hidden:
            a_ids.add(tracks[0].id)
        for ids, track in zip(other_ids, tracks[0 if hidden else 1:]):
            ids.add(track.id)
    return a_ids, other_ids


class HitConfirmationTest(unittest.TestCase):
    def fallen_scene(self):
        scene = Scene(15)
        fall(scene, 400, "left", fall_s=0.5)  # A falls and lies still; confirmed and watched
        self.assertEqual(scene.tracker.confirmed_ids(), [1])
        return scene

    def lying_a(self):
        return fall_poses(400, "left")[1]

    def test_transient_detection_never_becomes_a_bystander(self):
        scene = self.fallen_scene()
        for _ in range(MIN_TRACK_HITS - 1):  # 2 frames: a pose-model false positive
            scene.frame([self.lying_a(), standing(560, 650, S)])
        for _ in range(int(2 * scene.fps)):
            scene.frame([self.lying_a()])
        report = scene.tracker.aftermath()[1]
        self.assertEqual(report["ever_nearby"], [])
        self.assertEqual(report["nearby"], [])

    def test_bystander_seen_three_frames_counts(self):
        scene = self.fallen_scene()
        tracks = []
        for _ in range(MIN_TRACK_HITS):
            tracks = scene.frame([self.lying_a(), standing(560, 650, S)])
        bystander = tracks[1].id
        self.assertEqual(scene.tracker.aftermath()[1]["ever_nearby"], [bystander])

    def test_tentative_track_counts_its_fall_at_once(self):
        scene = Scene(15)
        down = lying(500, 650, S)
        for n in range(1, CONSECUTIVE_FRAMES + 1):
            track = scene.frame([down])[0]
            self.assertEqual((track.hits, track.streak), (n, n))  # hits < 3 does not delay the streak
        self.assertTrue(track.confirmed)  # confirmed on the 5th frame, as before Phase 1


class FallMatchingTest(unittest.TestCase):
    def test_single_id_through_a_fast_fall_with_a_two_frame_dropout(self):
        """0.3 s fall, the pose model missing A for 2 frames mid-fall. At 15 fps
        the Phase 0 matcher gave A a new ID here; the new gate keeps one."""
        for fps in (15, 30):
            for side in ("left", "right"):
                for start in (0, 1, 2):
                    with self.subTest(fps=fps, side=side, dropout_from=start):
                        scene = Scene(fps)
                        ids, _ = fall(scene, 400, side, dropout=(start, start + 1))
                        self.assertEqual(ids, {1})
                        self.assertEqual(scene.tracker.confirmed_ids(), [1])
                        self.assertEqual(sorted(scene.tracker.aftermath()), [1])  # the watch stayed with #1

    def test_two_people_close_together_do_not_swap(self):
        """B stands 1.0 or 1.5 torso lengths from A; A falls towards or away from B."""
        for gap in (1.0, 1.5):
            for side in ("left", "right"):
                for dropout in ((), (1, 2)):
                    with self.subTest(gap=gap, side=side, dropout=dropout):
                        scene = Scene(15)
                        a_ids, (b_ids,) = fall(scene, 400, side, dropout=dropout,
                                               others=[standing(400 + gap * S, 650, S)])
                        self.assertEqual(len(a_ids), 1)
                        self.assertEqual(len(b_ids), 1)
                        self.assertNotEqual(a_ids, b_ids)
                        self.assertEqual(scene.tracker.confirmed_ids(), sorted(a_ids))


class WidenedGateTest(unittest.TestCase):
    """The FALL_CENTER_SHIFT gate on bare boxes (no keypoints, no velocity)."""
    STAND = (400.0, 300.0, 460.0, 600.0)  # 60 x 300 px; diagonal ~306 px

    def falling_tracker(self):
        tracker = PersonTracker()
        for _ in range(3):
            tracker.update([self.STAND], [False])  # standing: stand_h = 300 px
        tracker.update([self.STAND], [True])        # first fallen frame: streak 1
        return tracker

    @staticmethod
    def moved(box, dx, height=None):
        x1, y1, x2, y2 = box
        return (x1 + dx, y2 - (height or y2 - y1), x2 + dx, y2)

    def test_one_size_consistent_candidate_is_matched(self):
        tracker = self.falling_tracker()
        track = tracker.update([self.moved(self.STAND, 140)], [True])[0]  # shift ~0.46: beyond 0.35
        self.assertEqual((track.id, track.streak), (1, 2))

    def test_ambiguous_candidates_are_not_forced(self):
        tracker = self.falling_tracker()
        tracks = tracker.update([self.moved(self.STAND, 140), self.moved(self.STAND, -140)], [True, True])
        self.assertEqual(sorted(t.id for t in tracks), [2, 3])  # both new; #1 keeps nothing of theirs
        self.assertTrue(all(t.watch is None for t in tracks))

    def test_box_of_a_different_size_is_not_matched(self):
        tracker = self.falling_tracker()
        # 500 px tall (+67 % of stand_h): its larger diagonal puts the shift at ~0.44,
        # outside the normal gate and inside the widened one, which the size check refuses.
        track = tracker.update([self.moved(self.STAND, 220, height=500)], [True])[0]
        self.assertEqual(track.id, 2)

    def test_standing_person_does_not_get_the_widened_gate(self):
        tracker = PersonTracker()
        for _ in range(3):
            tracker.update([self.STAND], [False])  # streak 0, no watch
        self.assertEqual(tracker.update([self.moved(self.STAND, 140)], [False])[0].id, 2)


class ConfidenceMaskingTest(unittest.TestCase):
    def confs(self):
        c = np.full(17, 0.9, np.float32)
        c[[0, 5]] = (0.39, 0.40)   # core: nose just below the gate, a shoulder exactly on it
        c[[9, 13]] = (0.34, 0.35)  # limbs: a wrist just below, a knee exactly on it
        c[1] = 0.01                # eyes and ears are not gated
        return c

    def test_low_confidence_joints_are_not_visible(self):
        k = standing(400, 650, S)
        k[1] = (410, 330)
        history = fa.PoseHistory()
        history.append(1.0, box_of(k, S), k, "standing", confs=self.confs())
        sample = history.latest
        hidden = [i for i in range(17) if np.isnan(sample.joints[i]).any()]
        self.assertEqual(hidden, [0, 2, 3, 4, 9])  # nose, wrist; 2-4 were never detected (0, 0)
        np.testing.assert_allclose(sample.confs, self.confs())  # kept for Phase 2
        self.assertIsNot(sample.confs, None)

    def test_no_confidences_changes_nothing(self):
        k = standing(400, 650, S)
        history = fa.PoseHistory()
        history.append(1.0, box_of(k, S), k, "standing")
        np.testing.assert_array_equal(history.latest.joints, fa.visible_joints(k))
        self.assertIsNone(history.latest.confs)
        nan_conf = np.full(17, np.nan, np.float32)  # none reported by the model
        np.testing.assert_array_equal(fa.visible_joints(k, nan_conf), fa.visible_joints(k))

    def test_tracker_masks_the_history_but_not_the_posture(self):
        scene = Scene(15)
        low = np.full(17, 0.9, np.float32)
        low[[5, 6]] = 0.2  # both shoulders unreliable
        track = scene.frame([lying(500, 650, S)], confs=[low])[0]
        self.assertTrue(np.isnan(track.history.latest.joints[[5, 6]]).all())
        self.assertEqual(track.streak, 1)  # posture_state() still saw every joint: a fallen frame


if __name__ == "__main__":
    unittest.main()
