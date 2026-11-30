"""A fall seen partly: after the fall some of the body is hidden (legs behind
furniture or out of view), and the pose model switches between a box around
the whole body and a box around only the visible joints, sometimes returning
both boxes in one frame. One fall must stay one person and one fall.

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

from app_modules import common  # noqa: E402
from app_modules.common import CONSECUTIVE_FRAMES, END_GRACE_S, posture_state  # noqa: E402
from app_modules.tracking import (PersonTracker, anchor_shift, box_iou, posture_unjudged,  # noqa: E402
                                  same_person_duplicates)
from app_modules.fallanalysis import visible_joints  # noqa: E402
from test_fall_analysis import FPS, H, W, box_of, lying, standing  # noqa: E402

S = 90
HIDDEN = {"ankles": [15, 16], "legs": [13, 14, 15, 16], "legs and hips": [11, 12, 13, 14, 15, 16],
          "head and shoulders": [0, 5, 6, 7, 8]}


def hide(k, joints):
    p = k.copy()
    p[joints] = 0  # YOLO reports a joint it cannot see as 0, 0
    return p


def detector_plan(n, seed):
    """What the pose model returns on each frame after the fall: 'full',
    'part' (visible joints only) or 'both', in irregular runs of 2-8 frames."""
    rng = np.random.default_rng(100 + seed)
    plan = []
    while len(plan) < n:
        plan += [rng.choice(["full", "part", "both"], p=[0.45, 0.4, 0.15])] * int(rng.integers(2, 9))
    return plan[:n]


def partly_seen_fall(hidden, seed, seconds=14.0):
    """Stands, falls at 2 s, lies down; from 3.5 s the detector struggles.
    Returns (tracker, confirmed IDs per frame after 3.5 s, fall log events,
    number of post-fall watches, IDs ever confirmed)."""
    rng = np.random.default_rng(seed)
    tracker = PersonTracker()
    up, down = standing(400, 650, S), lying(400, 650, S)
    n = int(seconds * FPS)
    plan = detector_plan(n, seed)
    watches, ever, after = [], set(), []
    alert, off_since, events = False, None, 0
    for i in range(n):
        t = i / FPS
        f = min(max((t - 2) / 0.5, 0), 1) ** 2
        k = up * (1 - f) + down * f
        kind = plan[i] if t > 3.5 else "full"
        people = {"full": [k], "part": [hide(k, hidden)], "both": [k, hide(k, hidden)]}[kind]
        kps = [np.where(p > 0, p + rng.normal(0, 1.0, p.shape), 0).astype(np.float32) for p in people]
        boxes = [box_of(p, S) for p in kps]
        states = [posture_state(b, p, W, H) for b, p in zip(boxes, kps)]
        tracker.update(boxes, [s == "fallen" for s in states], kps, states, 1000 + t)
        for track in tracker.tracks:
            if track.watch is not None and all(track.watch is not w for w in watches):
                watches.append(track.watch)
        confirmed = tracker.confirmed_ids()
        ever |= set(confirmed)
        if t > 3.5:
            after.append(confirmed)
        # As FallLog: an event ends once the alert has been off for END_GRACE_S.
        if confirmed:
            events += 0 if alert or off_since is not None else 1
            alert, off_since = True, None
        else:
            if alert:
                off_since = t
            alert = False
            if off_since is not None and t - off_since >= END_GRACE_S:
                off_since = None
    return tracker, after, events, len(watches), ever


class PartlySeenFallTest(unittest.TestCase):
    def test_one_person_one_fall_one_event(self):
        """Before this fix 14 of these 16 runs gave 2-4 person IDs and person-falls,
        and 2 split into two fall log events."""
        for name, joints in HIDDEN.items():
            for seed in range(4):
                with self.subTest(hidden=name, seed=seed):
                    tracker, after, events, falls, ever = partly_seen_fall(joints, seed)
                    self.assertEqual(ever, {1})
                    self.assertEqual(falls, 1)
                    self.assertEqual(events, 1)
                    self.assertTrue(all(ids == [1] for ids in after))  # the alert never dropped
                    self.assertEqual(sorted(tracker.aftermath()), [1])


class DuplicateBoxTest(unittest.TestCase):
    def test_whole_body_and_visible_joints_boxes_are_one_person(self):
        k = lying(400, 650, S)
        part = hide(k, HIDDEN["legs"])
        boxes = [box_of(k, S), box_of(part, S)]
        joints = [visible_joints(k), visible_joints(part)]
        self.assertEqual(same_person_duplicates(boxes, joints), {1: 0})  # keeps the more complete one
        tracker = PersonTracker()
        tracks = tracker.update(boxes, [True, False], [k, part], ["fallen", "standing"], 1000.0)
        self.assertIs(tracks[0], tracks[1])
        self.assertEqual((len(tracker.tracks), tracks[0].hits, tracks[0].streak), (1, 1, 1))

    def test_two_people_one_behind_the_other_are_not_merged(self):
        front, behind = standing(400, 650, S), standing(415, 600, S * 0.8)  # boxes nested, joints apart
        boxes = [box_of(front, S), box_of(behind, S * 0.8)]
        self.assertEqual(same_person_duplicates(boxes, [visible_joints(front), visible_joints(behind)]), {})
        tracks = PersonTracker().update(boxes, [False, False], [front, behind], None, 1000.0)
        self.assertIsNot(tracks[0], tracks[1])

    def test_boxes_without_joints_are_never_merged(self):
        box = (100.0, 100.0, 200.0, 400.0)
        self.assertEqual(same_person_duplicates([box, (110.0, 110.0, 190.0, 390.0)], [None, None]), {})


def lying_towards_camera(cx=640.0):
    """Lying with the feet towards the camera: vertical on screen, foreshortened."""
    k = np.zeros((17, 2), np.float32)
    k[0] = (cx, 380)
    k[1], k[2], k[3], k[4] = (cx - 8, 372), (cx + 8, 372), (cx - 16, 378), (cx + 16, 378)
    k[5], k[6] = (cx - 45, 405), (cx + 45, 405)
    k[7], k[8] = (cx - 60, 450), (cx + 60, 450)
    k[9], k[10] = (cx - 55, 495), (cx + 55, 495)
    k[11], k[12] = (cx - 30, 500), (cx + 30, 500)
    k[13], k[14] = (cx - 30, 585), (cx + 30, 585)
    k[15], k[16] = (cx - 30, 670), (cx + 30, 670)
    return k


class JointMatchTest(unittest.TestCase):
    def test_box_change_from_hidden_joints_keeps_the_id(self):
        """Only the head and shoulders stay visible (lying under a table, feet
        towards the camera): the visible-joints box overlaps the whole-body box
        too little and its anchors moved too far, but the joints agree. Without
        joint matching these runs gave 2-4 IDs."""
        full = lying_towards_camera()
        part = hide(full, list(range(7, 17)))
        full_box, part_box = tuple(box_of(full, S)), tuple(box_of(part, S))
        self.assertLess(box_iou(full_box, part_box), 0.2)                  # the box gates fail...
        self.assertGreater(anchor_shift(full_box, None, part_box, None), 0.35)
        for seed in range(8):
            with self.subTest(seed=seed):
                rng, plan_rng = np.random.default_rng(seed), np.random.default_rng(200 + seed)
                plan = []
                while len(plan) < 10 * FPS:
                    plan += [plan_rng.choice(["full", "part"])] * int(plan_rng.integers(2, 9))
                tracker, ids = PersonTracker(), set()
                for i in range(10 * FPS):
                    k = full if (i < 2 * FPS or plan[i] == "full") else part
                    k = np.where(k > 0, k + rng.normal(0, 1.0, k.shape), 0).astype(np.float32)
                    box = box_of(k, S)
                    state = posture_state(box, k, W, H)
                    tracker.update([box], [state == "fallen"], [k], [state], 1000 + i / FPS)
                    ids |= {track.id for track in tracker.tracks}
                self.assertEqual(ids, {1})                                 # ...the joints keep one ID


class UnjudgedPostureTest(unittest.TestCase):
    def test_lying_with_hidden_legs_is_not_judged(self):
        part = visible_joints(hide(lying(400, 650, S), HIDDEN["legs"]))
        box = box_of(hide(lying(400, 650, S), HIDDEN["legs"]), S)
        self.assertEqual(posture_state(box, part, W, H), "standing")  # the posture rule cannot see a fall...
        self.assertTrue(posture_unjudged(part, "standing"))          # ...so the frame is no evidence

    def test_upright_person_with_hidden_legs_still_counts_as_standing(self):
        k = hide(standing(400, 650, S), HIDDEN["legs"])  # behind a sofa, torso upright
        self.assertFalse(posture_unjudged(visible_joints(k), "standing"))
        tracker = PersonTracker()
        down = lying(400, 650, S)
        for i in range(CONSECUTIVE_FRAMES):
            tracker.update([box_of(down, S)], [True], [down], ["fallen"], 1000 + i / FPS)
        self.assertEqual(tracker.confirmed_ids(), [1])
        track = tracker.update([box_of(k, S)], [False], [k], ["standing"], 1000 + 6 / FPS)[0]
        self.assertEqual(track.streak, 0)  # got up behind the sofa: the streak resets as before

    def test_hidden_legs_keep_the_fall_lying_not_sitting(self):
        tracker = PersonTracker()
        down = lying(400, 650, S)
        part = hide(down, HIDDEN["legs"])
        t = 1000.0
        for _ in range(3 * FPS):
            tracker.update([box_of(down, S)], [True], [down], ["fallen"], t)
            t += 1 / FPS
        for _ in range(3 * FPS):
            track = tracker.update([box_of(part, S)], [False], [part], ["standing"], t)[0]
            t += 1 / FPS
        self.assertTrue(track.partial)
        self.assertEqual((track.streak, tracker.confirmed_ids()), (CONSECUTIVE_FRAMES, [1]))
        self.assertEqual(track.history.latest.state, "partial")
        report = tracker.aftermath()[1]
        self.assertEqual(report["posture_now"], "lying")
        self.assertNotEqual(report["status"], "recovered")


class _Array:
    def __init__(self, a):
        self.a = np.asarray(a, np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class AnnotateTest(unittest.TestCase):
    def test_duplicate_boxes_count_as_one_person(self):
        k = lying(400, 650, S)
        part = hide(k, HIDDEN["legs"])
        boxes = type("Boxes", (), {"xyxy": _Array([box_of(k, S), box_of(part, S)])})()
        points = type("Keypoints", (), {"xy": _Array([k, part]), "conf": None})()
        result = type("Result", (), {"boxes": boxes, "keypoints": points})()
        frame = np.zeros((H, W, 3), np.uint8)
        _confirmed, _streak, _leader, people = common.annotate(frame, result, PersonTracker(), 1000.0)
        self.assertEqual(people, 1)


if __name__ == "__main__":
    unittest.main()
