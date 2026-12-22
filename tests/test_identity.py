"""Experimental demo identities (app_modules/identity.py): cautious matching,
profile lifecycle, face-to-person linking, failure handling and independence
from the fall pipeline. No camera and no face-model files are needed: the
OpenCV models are replaced by small fakes.

Run from the project folder:
    macOS    .venv/bin/python -m unittest tests.test_identity -v
"""
import json
import re
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app_modules import identity  # noqa: E402
from app_modules.identity import (  # noqa: E402
    IDENTITY_INTERVAL_S, STRANGER_DROP, MATCH_MIN, MAX_PROFILES, VOTES_NEEDED, VOTE_WINDOW,
    IdentityControl, IdentityEngine, IdentityMatcher, ProfileStore, assign_faces, clean_label, decide,
    draw_identity_labels, enrolment_descriptor, similarities,
)
from app_modules.tracking import PersonTracker  # noqa: E402

RNG = np.random.default_rng(7)


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def orthonormal(n):
    q, _r = np.linalg.qr(RNG.normal(size=(128, n)))
    return [unit(q[:, i]) for i in range(n)]


A, B, C, OTHER = orthonormal(4)


def near(base, similarity, other=OTHER):
    """A unit vector whose cosine similarity to `base` is `similarity` (other is orthogonal to base)."""
    return unit(similarity * base + np.sqrt(1 - similarity ** 2) * other)


PROFILES = (("pa", "Alex", np.array([A])), ("pb", "Bea", np.array([B])), ("pc", "Chen", np.array([C])))


class MatcherTest(unittest.TestCase):
    def setUp(self):
        self.m = IdentityMatcher()
        self.m.set_profiles(PROFILES)

    def feed(self, tid, vectors, t0=0.0):
        for i, v in enumerate(vectors):
            self.m.observe(tid, t0 + i * 0.5, v)
        return t0 + (len(vectors) - 1) * 0.5

    def test_one_strong_observation_never_names(self):
        t = self.feed(1, [near(A, 0.8)])
        self.assertEqual(self.m.labels([1], t), {1: None})

    def test_agreeing_observations_name_the_person(self):
        t = self.feed(1, [near(A, 0.7)] * VOTES_NEEDED)
        self.assertEqual(self.m.labels([1], t), {1: "pa"})

    def test_below_the_absolute_threshold_stays_unknown(self):
        t = self.feed(1, [near(A, MATCH_MIN - 0.05)] * VOTE_WINDOW)
        self.assertEqual(self.m.labels([1], t), {1: None})

    def test_ambiguous_between_two_profiles_stays_unknown(self):
        both = unit(A + B)  # equally like Alex and Bea
        self.assertIsNone(decide(similarities(both, PROFILES))[0])
        t = self.feed(1, [both] * VOTE_WINDOW)
        self.assertEqual(self.m.labels([1], t), {1: None})

    def test_conflicting_votes_block_a_label(self):
        t = self.feed(1, [near(A, 0.7), near(B, 0.7), near(A, 0.7), near(A, 0.7)])
        self.assertEqual(self.m.labels([1], t), {1: None})

    def test_one_profile_names_at_most_one_person(self):
        self.feed(1, [near(A, 0.9)] * VOTES_NEEDED)
        t = self.feed(2, [near(A, 0.6)] * VOTES_NEEDED)
        labels = self.m.labels([1, 2], t)
        self.assertEqual(labels, {1: "pa", 2: None})  # stronger evidence keeps the name
        self.assertGreaterEqual(self.m.conflicts, 1)

    def test_a_single_different_match_does_not_rename(self):
        t = self.feed(1, [near(A, 0.7)] * VOTES_NEEDED)
        self.assertEqual(self.m.labels([1], t), {1: "pa"})
        self.m.observe(1, t + 0.5, near(B, 0.9))
        self.assertEqual(self.m.labels([1], t + 0.5), {1: "pa"})
        # Only once the window holds only Bea's votes does the name switch.
        t = self.feed(1, [near(B, 0.8)] * VOTE_WINDOW, t + 1.0)
        self.assertEqual(self.m.labels([1], t), {1: "pb"})

    def test_a_shown_name_is_dropped_when_the_face_keeps_not_matching(self):
        t = self.feed(1, [near(A, 0.7)] * VOTES_NEEDED)
        self.assertEqual(self.m.labels([1], t), {1: "pa"})
        t = self.feed(1, [OTHER] * VOTE_WINDOW, t + 0.5)
        self.assertGreaterEqual(VOTE_WINDOW, STRANGER_DROP)
        self.assertEqual(self.m.labels([1], t), {1: None})

    def test_deleting_a_profile_clears_its_name_at_once(self):
        t = self.feed(1, [near(A, 0.7)] * VOTES_NEEDED)
        self.assertEqual(self.m.labels([1], t), {1: "pa"})
        self.m.set_profiles(PROFILES[1:])
        self.assertEqual(self.m.labels([1], t), {1: None})

    def test_tracks_that_left_are_forgotten(self):
        self.feed(1, [near(A, 0.7)] * VOTES_NEEDED)
        self.m.labels([2], 1.0)
        self.assertNotIn(1, self.m.tracks)


class LinkFacesTest(unittest.TestCase):
    @staticmethod
    def joints(nose):
        j = np.full((17, 2), np.nan, dtype=np.float32)
        j[0] = nose
        return j

    def test_face_goes_to_the_person_whose_nose_it_holds(self):
        faces = np.array([[120, 40, 40, 50] + [0] * 10 + [0.95]], dtype=np.float32)
        people = [(1, (100, 20, 180, 300), self.joints((140, 65))), (2, (300, 20, 380, 300), self.joints((340, 65)))]
        self.assertEqual(assign_faces(faces, people), {1: 0})

    def test_face_without_the_persons_nose_is_not_theirs(self):
        faces = np.array([[120, 40, 40, 50] + [0] * 10 + [0.95]], dtype=np.float32)
        people = [(1, (100, 20, 180, 300), self.joints((150, 250)))]  # nose far below the face
        self.assertEqual(assign_faces(faces, people), {})

    def test_face_fitting_two_overlapping_people_is_skipped(self):
        faces = np.array([[120, 40, 40, 50] + [0] * 10 + [0.95]], dtype=np.float32)
        people = [(1, (100, 20, 180, 300), None), (2, (110, 10, 200, 320), None)]
        self.assertEqual(assign_faces(faces, people), {})


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "identity"

    def test_lifecycle_add_rename_disable_delete_and_delete_all(self):
        store = ProfileStore(self.dir)
        a = store.add("Alex", [A, near(A, 0.9)])
        store.add("Bea", [B])
        self.assertTrue(store.path.is_file())
        reloaded = ProfileStore(self.dir)
        self.assertEqual([p.display_label for p in reloaded.profiles], ["Alex", "Bea"])
        self.assertEqual(reloaded.profiles[0].embeddings.shape, (2, 128))
        store.rename(a.profile_id, "Alex P")
        store.set_enabled(a.profile_id, False)
        self.assertEqual([label for _pid, label, _e in store.snapshot()], ["Bea"])
        store.delete(a.profile_id)
        self.assertEqual([p.display_label for p in ProfileStore(self.dir).profiles], ["Bea"])
        store.delete_all()
        self.assertFalse(self.dir.exists(), "delete all must remove descriptors and metadata")
        self.assertEqual(ProfileStore(self.dir).profiles, [])

    def test_deleting_the_last_profile_removes_the_folder(self):
        store = ProfileStore(self.dir)
        p = store.add("Alex", [A])
        store.delete(p.profile_id)
        self.assertFalse(self.dir.exists())

    def test_limits_and_validation(self):
        store = ProfileStore(self.dir)
        for name, v in zip(("A1", "B1", "C1"), (A, B, C)):
            store.add(name, [v])
        with self.assertRaises(ValueError):
            store.add("D1", [OTHER])  # at most three
        self.assertEqual(len(store.profiles), MAX_PROFILES)
        other = ProfileStore(Path(self.tmp.name) / "x")
        other.add("Alex", [A])
        with self.assertRaises(ValueError):
            other.add("alex", [B])  # names are unique, ignoring case
        self.assertIsNone(clean_label("")[0])
        self.assertIsNone(clean_label("नाव")[0])  # the video font is ASCII only
        self.assertIsNone(clean_label("x" * 40)[0])
        self.assertEqual(clean_label("  Participant   A ")[0], "Participant A")
        with self.assertRaises(ValueError):
            ProfileStore(Path(self.tmp.name) / "y").add("Alex", [])

    def test_file_holds_descriptors_and_metadata_only(self):
        ProfileStore(self.dir).add("Alex", [A])
        data = json.loads((self.dir / "profiles.json").read_text(encoding="utf-8"))
        profile = data["profiles"][0]
        self.assertEqual(set(profile), {"profile_id", "display_label", "created_at", "consent_at",
                                        "model_id", "enabled", "embeddings"})
        self.assertTrue(re.fullmatch(r"[0-9a-f]{16}", profile["profile_id"]))
        self.assertEqual([p.name for p in self.dir.iterdir()], ["profiles.json"])  # no photos, no temp file

    def test_descriptors_from_another_model_are_not_used(self):
        store = ProfileStore(self.dir)
        store.add("Alex", [A])
        data = json.loads(store.path.read_text(encoding="utf-8"))
        data["profiles"][0]["model_id"] = "some-other-model"
        store.path.write_text(json.dumps(data), encoding="utf-8")
        reloaded = ProfileStore(self.dir)
        self.assertFalse(reloaded.profiles[0].compatible)
        self.assertEqual(reloaded.snapshot(), ())

    def test_a_damaged_file_is_reported_not_fatal(self):
        self.dir.mkdir(parents=True)
        (self.dir / "profiles.json").write_text("{not json", encoding="utf-8")
        store = ProfileStore(self.dir)
        self.assertEqual(store.profiles, [])
        self.assertTrue(store.error)


class _FakeEnrolModels:
    def __init__(self, faces, vector=A):
        self.faces, self.vector = faces, vector

    def detect(self, image):
        return np.array(self.faces, dtype=np.float32).reshape(-1, 15)

    def embed(self, image, row):
        return self.vector


def face(w, score=0.95, x=10):
    return [x, 10, w, w * 1.2] + [0] * 10 + [score]


class EnrolmentTest(unittest.TestCase):
    image = np.zeros((400, 400, 3), np.uint8)

    def test_guidance_for_unusable_photos(self):
        for faces, words in (([], "No face"), ([face(120), face(110, x=200)], "More than one face"),
                             ([face(40)], "too small"), ([face(120, score=0.7)], "unclear")):
            with self.subTest(words=words):
                descriptor, reason = enrolment_descriptor(_FakeEnrolModels(faces), self.image)
                self.assertIsNone(descriptor)
                self.assertIn(words, reason)
        self.assertIn("Could not open", enrolment_descriptor(_FakeEnrolModels([]), None)[1])

    def test_a_good_photo_gives_a_descriptor(self):
        descriptor, reason = enrolment_descriptor(_FakeEnrolModels([face(120), face(20, x=300)]), self.image)
        self.assertEqual(reason, "")
        self.assertEqual(descriptor.shape, (128,))


class _Track:
    def __init__(self, tid, box, nose):
        self.id, self.box, self.misses = tid, box, 0
        self.joints = np.full((17, 2), np.nan, dtype=np.float32)
        self.joints[0] = nose


class _FakeLiveModels:
    """One face per track (at its nose); each face embeds to that track's vector."""
    def __init__(self, tracks, vectors):
        self.tracks, self.vectors, self.detects = tracks, vectors, 0

    def detect(self, image):
        self.detects += 1
        rows = [[tr.joints[0][0] - 30, tr.joints[0][1] - 30, 60, 70] + [0] * 10 + [0.95] for tr in self.tracks]
        return np.array(rows, dtype=np.float32).reshape(-1, 15)

    def embed(self, image, row):
        for tr in self.tracks:
            if abs(row[0] + 30 - tr.joints[0][0]) < 1:
                return self.vectors[tr.id]
        return OTHER


# -- A small synthetic scene for the engine (no real face models) --------------
# Each face is a textured disc in its person's colour with white eyes and a red
# nose; each person also has COCO keypoints (nose, eyes, shoulders, hips) in the
# track's PoseHistory. _FaceFinder plays YuNet: it finds the markers but, like a
# frontal face detector, misses faces whose eye line is more than 15 degrees off
# level. Its embed() plays SFace: the face colour picks the profile vector.

FACE_COLOURS = {"Alex": (200, 90, 60), "Bea": (60, 170, 90), "Zed": (150, 150, 40)}
FACE_VECTORS = {"Alex": near(A, 0.75), "Bea": near(B, 0.75)}


def _rot(v, deg):
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([v[0] * c - v[1] * s_, v[0] * s_ + v[1] * c], dtype=np.float32)


class _SceneTrack:
    def __init__(self, tid, box):
        from app_modules.fallanalysis import PoseHistory
        self.id, self.box, self.misses = tid, box, 0
        self.joints = np.full((17, 2), np.nan, dtype=np.float32)
        self.history = PoseHistory()


class ScenePerson:
    def __init__(self, tid, face, who="Alex", size=80, roll=0.0, torso_roll=None, eyes_conf=0.9,
                 face_visible=True, head_conf=0.9, box=None):
        self.face, self.who, self.size, self.roll = np.array(face, np.float32), who, size, roll
        self.torso_roll = roll if torso_roll is None else torso_roll
        self.eyes_conf, self.head_conf, self.face_visible = eyes_conf, head_conf, face_visible
        x, y = face
        self.track = _SceneTrack(tid, box or (x - 1.5 * size, y - 0.6 * size, x + 1.5 * size, y + 3.2 * size))
        self._box = box

    def keypoints(self):
        c, s = self.face, self.size
        k = np.zeros((17, 2), np.float32)
        k[0] = c + _rot((0, 0.1 * s), self.roll)
        k[1] = c + _rot((0.2 * s, -0.1 * s), self.roll)   # person's left eye: image right when upright
        k[2] = c + _rot((-0.2 * s, -0.1 * s), self.roll)
        k[5] = c + _rot((0.6 * s, 0.9 * s), self.torso_roll)
        k[6] = c + _rot((-0.6 * s, 0.9 * s), self.torso_roll)
        k[11] = c + _rot((0.4 * s, 2.9 * s), self.torso_roll)
        k[12] = c + _rot((-0.4 * s, 2.9 * s), self.torso_roll)
        return k

    def confs(self):
        c = np.full(17, 0.9, np.float32)
        c[1] = c[2] = self.eyes_conf
        c[0] = self.head_conf
        return c

    def observe(self, t, stale_keypoints=None):
        from app_modules.fallanalysis import visible_joints
        x, y, s = float(self.face[0]), float(self.face[1]), self.size
        tr = self.track
        if self._box is None:
            tr.box = (x - 1.5 * s, y - 0.6 * s, x + 1.5 * s, y + 3.2 * s)
        kps, confs = (self.keypoints() if stale_keypoints is None else stale_keypoints), self.confs()
        tr.joints = visible_joints(kps, confs)
        tr.history.append(t, tr.box, kps, "standing", confs)

    def draw(self, frame):
        if not self.face_visible:
            return
        s, c = self.size, self.face
        r = int(s / 2)
        rng = np.random.default_rng(int(c[0] * 7 + c[1]))
        patch = np.clip(np.array(FACE_COLOURS[self.who], np.float32) + rng.normal(0, 25, (2 * r + 1, 2 * r + 1, 3)),
                        0, 180).astype(np.uint8)
        mask = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
        cv2.circle(mask, (r, r), r, 255, -1)
        x0, y0 = int(c[0]) - r, int(c[1]) - r
        region = frame[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1]
        region[mask > 0] = patch[mask > 0]
        k = self.keypoints()
        dot = max(2, int(round(0.06 * s)))
        for i in (1, 2):
            cv2.circle(frame, tuple(int(v) for v in np.round(k[i])), dot, (255, 255, 255), -1)
        cv2.circle(frame, tuple(int(v) for v in np.round(k[0])), dot, (0, 0, 255), -1)


def render(people, shape=(480, 640)):
    frame = np.full((*shape, 3), 90, np.uint8)
    for person in people:
        person.draw(frame)
    return frame


def _blobs(mask):
    n, _labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return [cents[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 3]


class _FaceFinder:
    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        eyes = _blobs(image.min(axis=2) >= 200)
        noses = _blobs((image[:, :, 2] >= 200) & (image[:, :, 1] <= 90) & (image[:, :, 0] <= 90))
        rows = []
        for n in noses:
            if len(eyes) < 2:
                break
            a, b = sorted(sorted(eyes, key=lambda e: float(np.hypot(*(e - n))))[:2], key=lambda e: e[0])
            if abs(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))) > 15:
                continue  # a frontal face detector misses tilted faces
            size = float(np.hypot(*(b - a))) / 0.4
            cx, cy = (a + b) / 2 + (0, 0.1 * size)
            rows.append([cx - size / 2, cy - size / 2, size, size, a[0], a[1], b[0], b[1], n[0], n[1],
                         0, 0, 0, 0, 0.95])
        return np.array(rows, dtype=np.float32).reshape(-1, 15)

    def embed(self, image, row):
        x, y, w, h = (float(v) for v in row[:4])
        patch = image[int(y + 0.6 * h):int(y + 0.8 * h), int(x + 0.3 * w):int(x + 0.7 * w)].reshape(-1, 3)
        colour = np.median(patch, axis=0) if len(patch) else np.zeros(3)
        who = min(FACE_COLOURS, key=lambda k: float(np.linalg.norm(colour - FACE_COLOURS[k])))
        if float(np.linalg.norm(colour - FACE_COLOURS[who])) > 45:
            return OTHER
        return FACE_VECTORS.get(who, OTHER)


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.people = [ScenePerson(1, (160, 110), "Alex"), ScenePerson(2, (480, 110), "Zed")]
        self.tracks = [p.track for p in self.people]
        self.models = _FaceFinder()
        self.frame = render(self.people)

    def step(self, engine, t):
        held = {tr.id for tr in self.tracks}
        for person in self.people:
            if person.track.id in held and person.track.misses == 0:
                person.observe(t)
        self.frame = render([p for p in self.people if p.track.id in held])
        return engine.process(self.frame, self.tracks, t)

    def run_engine(self, control, seconds=3.0, factory=None, fps=15, t0=0.0, engine=None):
        engine = engine or IdentityEngine(control, factory or (lambda: self.models))
        results = []
        for i in range(int(seconds * fps)):
            result = self.step(engine, t0 + i / fps)
            if result is not None:
                results.append(result)
        return engine, results

    def test_names_an_enrolled_person_and_leaves_others_unknown(self):
        engine, results = self.run_engine(IdentityControl(True, PROFILES))
        self.assertEqual(engine.labels, {1: "Alex", 2: "Unknown"})
        self.assertEqual(results[-1].labels, {1: "Alex", 2: "Unknown"})
        self.assertEqual(results[-1].status["state"], "ready")
        passes = int(3.0 / IDENTITY_INTERVAL_S) + 1
        self.assertLessEqual(self.models.calls, 2 * passes)  # one crop per person per pass, not every frame

    def test_off_means_no_models_loaded_and_no_labels(self):
        calls = []
        engine, results = self.run_engine(IdentityControl(False, PROFILES), factory=lambda: calls.append(1))
        self.assertEqual(calls, [])
        self.assertEqual(engine.labels, {})
        self.assertEqual(results[0].status["state"], "off")

    def test_missing_models_and_errors_turn_identity_off_without_raising(self):
        def missing():
            raise FileNotFoundError("Missing in models/: x.onnx")
        engine, results = self.run_engine(IdentityControl(True, PROFILES), factory=missing)
        self.assertEqual((engine.state, engine.labels), ("missing", {}))

        class Broken(_FaceFinder):
            def detect(self, image):
                raise RuntimeError("bad model")
        engine, _ = self.run_engine(IdentityControl(True, PROFILES), factory=Broken)
        self.assertEqual((engine.state, engine.labels), ("error", {}))
        self.assertIn("bad model", engine.detail)

    def test_switching_off_mid_session_clears_names(self):
        control = IdentityControl(True, PROFILES)
        engine, _ = self.run_engine(control)
        self.assertEqual(engine.labels[1], "Alex")
        control.set_enabled(False)
        self.step(engine, 10.0)
        self.assertEqual(engine.labels, {})

    def test_labels_are_drawn_on_a_copy_only(self):
        original = self.frame.copy()
        display = self.frame.copy()
        draw_identity_labels(display, self.tracks, {1: "Alex", 2: "Unknown"})
        self.assertTrue(np.array_equal(self.frame, original))
        self.assertFalse(np.array_equal(display, original))


# -- Phase 2: hold through misses (F1), three-way observations (F2), new IDs (F3) --

class Phase2MatcherTest(unittest.TestCase):
    def setUp(self):
        self.m = IdentityMatcher()
        self.m.set_profiles(PROFILES)

    def name_alex(self, tid=1):
        for i in range(VOTES_NEEDED):
            self.m.observe(tid, i * 0.5, near(A, 0.7))
        t = (VOTES_NEEDED - 1) * 0.5
        self.assertEqual(self.m.labels([tid], t), {tid: "pa"})
        return t

    def test_classify_is_three_way(self):
        self.assertEqual(identity.classify(similarities(near(A, 0.7), PROFILES))[:2], (identity.MATCH, "pa"))
        self.assertEqual(identity.classify(similarities(OTHER, PROFILES))[0], identity.STRANGER)
        band = near(A, (identity.STRANGER_MAX + MATCH_MIN) / 2)
        self.assertEqual(identity.classify(similarities(band, PROFILES))[0], identity.ABSTAIN)
        self.assertEqual(identity.classify(similarities(unit(A + B), PROFILES))[0], identity.ABSTAIN)

    def test_abstaining_views_keep_the_name_and_carry_it(self):
        t = self.name_alex()
        self.assertEqual(self.m.state_of(1, t), "Confirmed")
        band = near(A, (identity.STRANGER_MAX + MATCH_MIN) / 2)
        for i in range(1, 15):  # 7 s of no usable face, or uncertain similarities
            self.m.observe(1, t + i * 0.5, None if i % 2 else band)
        t += 7.0
        self.assertEqual(self.m.labels([1], t), {1: "pa"})
        self.assertEqual(self.m.state_of(1, t), "Carried")
        self.assertGreater(self.m.evidence_age(1, t), identity.CONFIRMED_FRESH_S)

    def test_three_strangers_withdraw_the_name(self):
        t = self.name_alex()
        for i in range(1, identity.STRANGER_DROP):
            self.m.observe(1, t + i * 0.5, OTHER)
        self.assertEqual(self.m.labels([1], t + 1.0), {1: "pa"})
        self.m.observe(1, t + 1.5, OTHER)
        self.assertEqual(self.m.labels([1], t + 1.5), {1: None})
        self.assertEqual(self.m.state_of(1, t + 1.5), "Unknown")

    def test_abstain_between_strangers_changes_nothing(self):
        t = self.name_alex()
        for i, v in enumerate([OTHER, None, OTHER, None], start=1):
            self.m.observe(1, t + i * 0.5, v)
        self.assertEqual(self.m.labels([1], t + 2.0), {1: "pa"})

    def test_a_match_resets_the_stranger_count(self):
        t = self.name_alex()
        for i, v in enumerate([OTHER, OTHER, near(A, 0.7), OTHER, OTHER], start=1):
            self.m.observe(1, t + i * 0.5, v)
        self.assertEqual(self.m.labels([1], t + 2.5), {1: "pa"})

    def test_invalidate_returns_to_unknown_until_fresh_matches(self):
        t = self.name_alex()
        self.m.invalidate(1)
        self.assertEqual(self.m.labels([1], t), {1: None})
        for i in range(1, VOTES_NEEDED + 1):
            self.m.observe(1, t + i * 0.5, near(A, 0.7))
        self.assertEqual(self.m.labels([1], t + VOTES_NEEDED * 0.5), {1: "pa"})


class QualityGateTest(unittest.TestCase):
    sharp = np.random.default_rng(5).integers(0, 255, (300, 300, 3), dtype=np.uint8)
    blurred = np.full((300, 300, 3), 128, np.uint8)

    @staticmethod
    def row(score=0.95, w=80, eyes=((120, 120), (160, 120)), nose=(140, 140)):
        (rx, ry), (lx, ly) = eyes
        return np.array([100, 90, w, w * 1.2, rx, ry, lx, ly, nose[0], nose[1], 0, 0, 0, 0, score], np.float32)

    def test_a_clear_frontal_face_passes(self):
        self.assertEqual(identity.face_quality(self.sharp, self.row()), (True, ""))

    def test_poor_views_fail_the_gate(self):
        cases = {"score": self.row(score=0.7), "small": self.row(w=30),
                 "turned": self.row(nose=(163, 140)), "tilted": self.row(eyes=((120, 100), (160, 140)))}
        for name, row in cases.items():
            with self.subTest(name):
                self.assertFalse(identity.face_quality(self.sharp, row)[0])
        self.assertFalse(identity.face_quality(self.blurred, self.row())[0], "a blurred crop must abstain")

    def test_zero_landmarks_skip_the_turn_check(self):
        row = self.row()
        row[4:14] = 0
        self.assertTrue(identity.face_quality(self.sharp, row)[0])


class Phase2EngineTest(unittest.TestCase):
    setUp, step, run_engine = EngineTest.setUp, EngineTest.step, EngineTest.run_engine

    def test_f1_name_is_held_through_missed_frames(self):
        control = IdentityControl(True, PROFILES)
        engine, _ = self.run_engine(control)
        self.assertEqual(engine.labels[1], "Alex")
        alex = self.tracks[0]
        for i, misses in enumerate((1, 5, 15)):  # still held by PersonTracker (<= TRACK_MAX_MISSES)
            alex.misses = misses
            self.step(engine, 3.1 + i * 0.6)
            self.assertEqual(engine.labels.get(1), "Alex", f"name lost at misses={misses}")
        alex.misses = 0
        self.step(engine, 5.0)
        self.assertEqual(engine.labels[1], "Alex")
        self.assertIn(1, engine.matcher.tracks)
        self.tracks.remove(alex)  # PersonTracker dropped the track
        self.step(engine, 5.6)
        self.assertNotIn(1, engine.labels)
        self.assertNotIn(1, engine.matcher.tracks)

    def test_f3_a_new_tracker_id_starts_unknown(self):
        engine, _ = self.run_engine(IdentityControl(True, PROFILES))
        self.assertEqual(engine.labels[1], "Alex")
        self.tracks.pop(0)
        newcomer = ScenePerson(7, (160, 110), "Alex")  # same place and face, new ID
        self.people[0] = newcomer
        self.tracks.insert(0, newcomer.track)
        self.step(engine, 10.0)
        self.assertEqual(engine.labels[7], "Unknown")
        self.assertNotIn(1, engine.labels)

    def test_result_reports_states_and_evidence_age(self):
        engine, results = self.run_engine(IdentityControl(True, PROFILES))
        self.assertEqual(results[-1].states, {1: "Confirmed", 2: "Unknown"})
        self.assertIn(1, results[-1].evidence_age_s)
        self.assertEqual(identity.IdentityResult({}, {}).states, {})  # old callers still work

    def test_upright_overlap_resets_both_names_until_fresh_faces(self):
        alex, bea = ScenePerson(1, (160, 110), "Alex", size=44), ScenePerson(2, (480, 110), "Bea", size=44)
        self.people[:] = [alex, bea]
        self.tracks[:] = [alex.track, bea.track]
        engine, _ = self.run_engine(IdentityControl(True, PROFILES))
        self.assertEqual(engine.labels, {1: "Alex", 2: "Bea"})
        bea.face = np.array((204, 110), np.float32)  # boxes now overlap (IoU 0.5)
        self.step(engine, 3.05)
        self.assertGreaterEqual(identity.box_iou(alex.track.box, bea.track.box), identity.OVERLAP_INVALIDATE_IOU)
        self.assertEqual(engine.labels, {1: "Unknown", 2: "Unknown"})
        self.run_engine(None, seconds=4.0, t0=3.1, engine=engine)  # fresh, unambiguous faces confirm them again
        self.assertEqual(engine.labels, {1: "Alex", 2: "Bea"})


# -- Phase 3: pose-guided upright head crops (F4 tilted faces, F6 cost) -----------

class HeadCropTest(unittest.TestCase):
    def test_eye_line_roll_brings_the_eyes_level(self):
        person = ScenePerson(1, (320, 200), "Alex", roll=70)
        person.observe(1.0)
        latest = person.track.history.latest
        center, side, roll, source = identity.head_plan(person.track.box, latest.joints, latest.confs)
        self.assertEqual(source, "eyes")
        self.assertAlmostEqual(roll, 70, delta=1)
        crop, matrix, scale = identity.warp_head(render([person]), center, side, roll)
        right, left = (matrix @ np.append(latest.joints[i], 1.0) for i in (2, 1))
        self.assertLess(abs(np.degrees(np.arctan2(left[1] - right[1], left[0] - right[0]))), 3)
        self.assertLessEqual(max(crop.shape[:2]), identity.HEAD_CROP_SIZE)

    def test_torso_axis_when_the_eyes_are_unsure(self):
        person = ScenePerson(1, (320, 200), "Alex", roll=40, eyes_conf=0.1)
        person.observe(1.0)
        latest = person.track.history.latest
        _c, _s, roll, source = identity.head_plan(person.track.box, latest.joints, latest.confs)
        self.assertEqual(source, "torso")
        self.assertAlmostEqual(roll, 40, delta=1)

    def test_no_current_pose_uses_the_top_of_the_box_level(self):
        box = (100, 50, 300, 450)
        center, side, roll, source = identity.head_plan(box, None, None)
        self.assertEqual((source, roll, side), ("box", 0.0, 200))
        self.assertEqual(tuple(center), (200, 150))

    def test_crops_are_never_enlarged(self):
        frame = render([])
        crop, _m, scale = identity.warp_head(frame, (320, 240), 100, 0.0)
        self.assertEqual((crop.shape[0], scale), (100, 1.0))
        crop, _m, scale = identity.warp_head(frame, (320, 240), 640, 0.0)
        self.assertEqual(crop.shape[0], identity.HEAD_CROP_SIZE)
        self.assertAlmostEqual(scale, identity.HEAD_CROP_SIZE / 640)


class Phase3EngineTest(unittest.TestCase):
    setUp, step, run_engine = EngineTest.setUp, EngineTest.step, EngineTest.run_engine

    def use(self, *people):
        self.people[:] = list(people)
        self.tracks[:] = [p.track for p in people]

    def test_f4_a_head_tilted_70_degrees_is_named(self):
        self.use(ScenePerson(1, (320, 200), "Alex", roll=70))
        engine, _ = self.run_engine(IdentityControl(True, PROFILES))
        self.assertEqual(engine.labels, {1: "Alex"})

    def test_torso_roll_retries_plus_and_minus_30_degrees(self):
        # Eyes unsure: the torso says 40 degrees, the head is at 70; only the +30 retry finds the face.
        self.use(ScenePerson(1, (320, 200), "Alex", roll=70, torso_roll=40, eyes_conf=0.1))
        engine, _ = self.run_engine(IdentityControl(True, PROFILES))
        self.assertEqual(engine.labels, {1: "Alex"})

    def test_retries_only_when_the_eyes_did_not_give_the_roll(self):
        passes = int(3.0 / IDENTITY_INTERVAL_S) + 1
        self.use(ScenePerson(1, (320, 200), "Alex", face_visible=False))  # confident eyes, no face found
        self.run_engine(IdentityControl(True, PROFILES))
        self.assertLessEqual(self.models.calls, passes)
        self.models = _FaceFinder()
        self.use(ScenePerson(1, (320, 200), "Alex", face_visible=False, eyes_conf=0.1))
        self.run_engine(IdentityControl(True, PROFILES))
        self.assertGreaterEqual(self.models.calls, 3 * (passes - 1))

    def test_stale_joints_are_not_used_for_the_crop(self):
        alex = ScenePerson(1, (160, 110), "Alex")
        bea_face = ScenePerson(9, (480, 110), "Bea")  # a face elsewhere, not a tracked person
        self.people[:] = [alex, bea_face]
        self.tracks[:] = [alex.track]
        engine = IdentityEngine(IdentityControl(True, PROFILES), lambda: self.models)
        stale = bea_face.keypoints()  # old joints that now point at Bea's face
        for i in range(45):
            t = i / 15
            alex.observe(t - 0.8, stale_keypoints=stale)  # latest pose is 0.8 s old
            engine.process(render(self.people), self.tracks, t)
        self.assertEqual(engine.labels, {1: "Alex"})

    def test_a_face_over_another_persons_nose_is_never_used(self):
        bea = ScenePerson(2, (320, 110), "Bea")
        # Track 1: no head keypoints, a torso placing its head estimate on Bea's face, and no face of its own.
        ghost = ScenePerson(1, (320, 110), "Alex", face_visible=False, eyes_conf=0.0, head_conf=0.0)
        self.use(ghost, bea)
        engine, _ = self.run_engine(IdentityControl(True, PROFILES), seconds=4.0)
        self.assertEqual(engine.labels, {1: "Unknown", 2: "Bea"})
        self.assertEqual(engine.matcher.conflicts, 0, "exclusivity, not the one-profile rule, must stop it")

    def test_face_width_is_judged_in_frame_pixels(self):
        # A wide box with no pose: the 500 px head crop is shrunk to 320, the 60 px face to ~38 px.
        far = ScenePerson(1, (320, 120), "Alex", size=60, box=(70, 40, 570, 470))
        self.use(far)
        engine = IdentityEngine(IdentityControl(True, PROFILES), lambda: self.models)
        for i in range(45):
            engine.process(render(self.people), self.tracks, i / 15)  # no history: box fallback
        self.assertEqual(engine.labels, {1: "Alex"})
        tiny = ScenePerson(1, (320, 120), "Alex", size=30)
        self.use(tiny)
        engine, _ = self.run_engine(IdentityControl(True, PROFILES))
        self.assertEqual(engine.labels, {1: "Unknown"})


# -- Phase 4: enrolment consistency (F8), camera top-up storage, offline evaluation --

class ConsistencyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_a_photo_must_match_every_accepted_photo_of_the_profile(self):
        self.assertEqual(identity.consistency_problem(near(A, 0.7), [A, near(A, 0.8)]), "")
        self.assertIn("does not look like", identity.consistency_problem(B, [A]))
        self.assertIn("does not look like", identity.consistency_problem(near(A, 0.7), [A, B]))
        self.assertEqual(identity.consistency_problem(B, []), "")
        self.assertGreaterEqual(identity.SAME_PROFILE_MIN, identity.OPENCV_SFACE_FLOOR)

    def test_the_cross_check_includes_disabled_profiles(self):
        store = ProfileStore(Path(self.tmp.name) / "identity")
        alex = store.add("Alex", [A])
        store.set_enabled(alex.profile_id, False)
        self.assertEqual(store.snapshot(), ())
        label, score = identity.similar_profile(near(A, 0.8), store.profiles)
        self.assertEqual(label, "Alex")
        self.assertGreaterEqual(score, identity.SIMILAR_PROFILE)
        self.assertIsNone(identity.similar_profile(near(A, 0.8), store.profiles, exclude_id=alex.profile_id))
        self.assertIsNone(identity.similar_profile(B, store.profiles))


class DescriptorCapTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / "identity"

    @staticmethod
    def views(n, seed):
        return [near(A, 0.85, unit(np.random.default_rng(seed + i).normal(size=128) * (1 - np.abs(A)))) for i in range(n)]

    def test_photos_and_camera_views_are_all_kept(self):
        self.assertEqual((identity.MAX_PHOTOS, identity.TOPUP_VIEWS, identity.MAX_DESCRIPTORS), (5, 8, 16))
        store = ProfileStore(self.dir)
        alex = store.add("Alex", self.views(5, 0))
        self.assertEqual(store.add_descriptors(alex.profile_id, self.views(8, 100)), 8)
        self.assertEqual(ProfileStore(self.dir).profiles[0].embeddings.shape, (13, 128))

    def test_never_silently_truncated(self):
        store = ProfileStore(self.dir)
        alex = store.add("Alex", self.views(5, 0))
        store.add_descriptors(alex.profile_id, self.views(8, 100))
        with self.assertRaises(ValueError):
            store.add_descriptors(alex.profile_id, self.views(4, 200))  # 13 + 4 > 16
        self.assertEqual(ProfileStore(self.dir).profiles[0].embeddings.shape, (13, 128))
        with self.assertRaises(ValueError):
            ProfileStore(Path(self.tmp.name) / "other").add("Bea", self.views(identity.MAX_DESCRIPTORS + 1, 300))

    def test_deleting_a_profile_removes_photo_and_camera_descriptors(self):
        store = ProfileStore(self.dir)
        alex = store.add("Alex", self.views(5, 0))
        store.add_descriptors(alex.profile_id, self.views(8, 100))
        store.delete(alex.profile_id)
        self.assertFalse(self.dir.exists())


def _eval_tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location("identity_eval", ROOT / "tools" / "identity_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clip(split, expected, vectors, fps=15.0):
    times = np.arange(len(vectors), dtype=np.float64) / fps * 5  # every 5th frame of a 15 fps clip
    return {"path": f"{split}-{expected}-{len(vectors)}.mp4", "split": split, "expected": expected,
            "times": times, "descriptors": np.array(vectors, dtype=np.float32)}


class EvalToolTest(unittest.TestCase):
    def setUp(self):
        self.tool = _eval_tool()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_cache_round_trip(self):
        path = Path(self.tmp.name) / "c.npz"
        times, desc = np.array([0.0, 0.33]), np.array([A, B], dtype=np.float32)
        self.tool.save_cache(path, times, desc, {"clip": "x.mp4"})
        got_times, got_desc, meta = self.tool.load_cache(path)
        self.assertTrue(np.array_equal(got_times, times))
        self.assertTrue(np.allclose(got_desc, desc))
        self.assertEqual(meta["clip"], "x.mp4")

    def test_thresholds_are_chosen_on_tune_and_test_is_only_reported(self):
        clips = [
            _clip("tune", "Alex", [near(A, 0.7)] * 10),
            _clip("tune", "Unknown", [near(A, 0.50)] * 10),   # highest stranger score on tune
            _clip("test", "Alex", [near(A, 0.75)] * 10),
            _clip("test", "Unknown", [near(A, 0.72)] * 10),   # above the tune choice: a wrong name on test
        ]
        result = self.tool.run_sweep(clips, PROFILES)
        chosen = result["chosen"]
        self.assertGreater(chosen["match_min"], 0.50)
        self.assertGreaterEqual(chosen["match_min"], 0.363)
        self.assertEqual(chosen, self.tool.run_sweep(clips[:2], PROFILES)["chosen"], "test must not change the choice")
        self.assertLess(chosen["match_min"], 0.72)
        self.assertAlmostEqual(result["tune"]["highest_nonenrolled"], 0.50, places=2)
        self.assertEqual((result["tune"]["wrong_names"], result["tune"]["named"]), (0, 1))
        self.assertEqual((result["test"]["wrong_names"], result["test"]["named"]), (1, 1))

    def test_the_opencv_floor_is_respected(self):
        clips = [_clip("tune", "Alex", [near(A, 0.7)] * 10), _clip("tune", "Unknown", [near(A, 0.10)] * 10)]
        self.assertGreaterEqual(self.tool.run_sweep(clips, PROFILES)["chosen"]["match_min"], 0.363)

    def test_help_runs_offline(self):
        import subprocess
        done = subprocess.run([sys.executable, str(ROOT / "tools" / "identity_eval.py"), "--help"],
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--manifest", done.stdout)


def _fall_frames():
    """A person standing, then lying (fallen) for long enough to be confirmed and watched."""
    stand = [(200, 80, 280, 400)] * 10
    lie = [(120, 330, 440, 410)] * 40
    return [(b, False) for b in stand] + [(b, True) for b in lie]


class FallIndependenceTest(unittest.TestCase):
    def run_tracker(self, with_identity: bool):
        tracker = PersonTracker()
        engine = IdentityEngine(IdentityControl(True, PROFILES),
                                lambda: _FakeLiveModels([], {})) if with_identity else None
        frame = np.zeros((480, 640, 3), np.uint8)
        trace = []
        for i, (box, fallen) in enumerate(_fall_frames()):
            t = 100.0 + i / 15
            state = "fallen" if fallen else "standing"
            tracker.update([box], [fallen], None, [state], t)
            if engine is not None:
                engine.process(frame, tracker.tracks, t)
            trace.append((tracker.confirmed_ids(), [(tr.id, tr.streak) for tr in tracker.tracks],
                          repr(sorted(tracker.aftermath().items()))))
        return trace

    def test_identity_never_changes_fall_confirmation_or_analysis(self):
        with_id, without = self.run_tracker(True), self.run_tracker(False)
        self.assertEqual(with_id, without)
        self.assertTrue(with_id[-1][0], "the synthetic fall should be confirmed")

    def test_camera_thread_records_and_analyses_before_identity(self):
        source = (ROOT / "app_modules" / "camerathread.py").read_text(encoding="utf-8")
        feed, process, convert = (source.index("self.recorder.feed(frame"), source.index("engine.process("),
                                  source.index("cv2.cvtColor(display"))
        self.assertLess(source.index("annotate(frame, result, tracker"), process)
        self.assertLess(feed, process, "the recorder must get the frame before any name is drawn")
        self.assertLess(process, convert)
        self.assertIn("display = frame.copy()", source)

    def test_identity_is_not_used_by_the_log_alerts_or_video(self):
        for name in ("notifypolicy.py", "recorder.py", "fallanalysis.py", "tracking.py"):
            text = (ROOT / "app_modules" / name).read_text(encoding="utf-8")
            self.assertNotIn("identity", text.lower(), f"{name} must not depend on demo identities")


class ResidentEmbedTest(unittest.TestCase):
    """Phase 5: the optional resident line in the one Discord message per person-fall."""

    @staticmethod
    def _notification():
        from app_modules.notifypolicy import Notification
        return Notification(label="Urgent", priority="urgent", ping=True, outcome="Not moving for 16 s",
                            trigger="stop", peak_priority="urgent", down_s=18.0, siren_rang=True,
                            report={"fall_type": "sudden", "pattern": "unclear"})

    @staticmethod
    def _same(embed):
        return {k: v for k, v in embed.items() if k not in ("timestamp", "description")}

    def test_a_shared_name_adds_one_line_and_changes_nothing_else(self):
        from app_modules.caregivers import notification_embed
        plain = notification_embed(self._notification(), "desk", 2)
        named = notification_embed(self._notification(), "desk", 2, resident=("Meera", 3.2))
        self.assertIn("Person #2 · likely Meera (camera match, face seen 3 s before fall). Confirm in person.",
                      named["description"])
        lines = named["description"].split("\n")
        self.assertEqual([line for line in lines if "likely" not in line], plain["description"].split("\n"))
        self.assertEqual(len(lines), len(plain["description"].split("\n")) + 1)
        self.assertEqual(self._same(named), self._same(plain))
        self.assertTrue(named["title"].endswith("Person #2"))

    def test_a_name_seen_at_or_after_confirmation_says_camera_match(self):
        from app_modules.caregivers import notification_embed
        for age in (None, 0.0, 0.4):
            embed = notification_embed(self._notification(), "desk", 2, resident=("Meera", age))
            self.assertIn("Person #2 · likely Meera (camera match). Confirm in person.", embed["description"])

    def test_unknown_or_no_resident_adds_nothing(self):
        from app_modules.caregivers import notification_embed
        plain = notification_embed(self._notification(), "desk", 2)
        for resident in (None, ("Unknown", 2.0)):
            embed = notification_embed(self._notification(), "desk", 2, resident=resident)
            self.assertEqual(embed["description"], plain["description"])

    def test_video_follow_up_keeps_person_numbers_only(self):
        import inspect
        from app_modules.caregivers import video_embed
        self.assertNotIn("resident", inspect.signature(video_embed).parameters)


class IdentitySignalTest(unittest.TestCase):
    def test_labels_survive_a_queued_signal(self):
        from PySide6.QtCore import QObject, Qt, QTimer, Slot
        from PySide6.QtWidgets import QApplication
        from app_modules.camerathread import CameraThread

        class Receiver(QObject):
            got = None

            @Slot(object)
            def take(self, value):
                Receiver.got = value

        app = QApplication.instance() or QApplication(["vertebrate-tests", "-platform", "offscreen"])
        worker, receiver = CameraThread(), Receiver()
        worker.identity_ready.connect(receiver.take, Qt.ConnectionType.QueuedConnection)
        worker.identity_ready.emit(identity.IdentityResult({3: "Alex", 4: "Unknown"}, {"state": "ready"}))
        QTimer.singleShot(150, app.quit)
        app.exec()
        self.assertEqual(Receiver.got.labels, {3: "Alex", 4: "Unknown"})


if __name__ == "__main__":
    unittest.main()
