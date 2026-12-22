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

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app_modules import identity  # noqa: E402
from app_modules.identity import (  # noqa: E402
    DROP_AFTER_MISMATCHES, IDENTITY_INTERVAL_S, MATCH_MIN, MAX_PROFILES, VOTES_NEEDED, VOTE_WINDOW,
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
        self.assertGreaterEqual(VOTE_WINDOW, DROP_AFTER_MISMATCHES)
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


class EngineTest(unittest.TestCase):
    frame = np.zeros((480, 640, 3), np.uint8)

    def setUp(self):
        self.tracks = [_Track(1, (100, 40, 220, 460), (160, 90)), _Track(2, (380, 40, 500, 460), (440, 90))]
        self.models = _FakeLiveModels(self.tracks, {1: near(A, 0.75), 2: OTHER})

    def run_engine(self, control, seconds=3.0, factory=None, fps=15):
        engine = IdentityEngine(control, factory or (lambda: self.models))
        results = []
        for i in range(int(seconds * fps)):
            result = engine.process(self.frame, self.tracks, i / fps)
            if result is not None:
                results.append(result)
        return engine, results

    def test_names_an_enrolled_person_and_leaves_others_unknown(self):
        engine, results = self.run_engine(IdentityControl(True, PROFILES))
        self.assertEqual(engine.labels, {1: "Alex", 2: "Unknown"})
        self.assertEqual(results[-1].labels, {1: "Alex", 2: "Unknown"})
        self.assertEqual(results[-1].status["state"], "ready")
        self.assertLessEqual(self.models.detects, int(3.0 / IDENTITY_INTERVAL_S) + 1)  # not every frame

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

        class Broken(_FakeLiveModels):
            def detect(self, image):
                raise RuntimeError("bad model")
        engine, _ = self.run_engine(IdentityControl(True, PROFILES), factory=lambda: Broken(self.tracks, {}))
        self.assertEqual((engine.state, engine.labels), ("error", {}))
        self.assertIn("bad model", engine.detail)

    def test_switching_off_mid_session_clears_names(self):
        control = IdentityControl(True, PROFILES)
        engine, _ = self.run_engine(control)
        self.assertEqual(engine.labels[1], "Alex")
        control.set_enabled(False)
        engine.process(self.frame, self.tracks, 10.0)
        self.assertEqual(engine.labels, {})

    def test_labels_are_drawn_on_a_copy_only(self):
        original = self.frame.copy()
        display = self.frame.copy()
        draw_identity_labels(display, self.tracks, {1: "Alex", 2: "Unknown"})
        self.assertTrue(np.array_equal(self.frame, original))
        self.assertFalse(np.array_equal(display, original))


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
        for name in ("falllog.py", "caregivers.py", "notifypolicy.py", "recorder.py", "fallanalysis.py",
                     "tracking.py", "common.py"):
            text = (ROOT / "app_modules" / name).read_text(encoding="utf-8")
            self.assertNotIn("identity", text.lower(), f"{name} must not depend on demo identities")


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
