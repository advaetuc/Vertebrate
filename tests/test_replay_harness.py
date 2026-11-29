"""Phase 0 of the Fall Engine v2 blueprint: the stale post-fall watch fix and
the offline pose replay harness (tools/replay.py). No camera, video or model.

Run from the project folder:
    Windows  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
    macOS    .venv/bin/python -m unittest discover -s tests -v
"""
import csv
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent))
sys.path.insert(0, str(TESTS_DIR))

from app_modules.common import posture_state  # noqa: E402
from app_modules.tracking import WATCH_UNCONFIRMED_EXPIRE_S, PersonTracker  # noqa: E402
from test_fall_analysis import FPS, H, W, box_of, lying, standing  # noqa: E402

S = 90  # torso length in pixels
REPO_DIR = TESTS_DIR.parent


def load_tool(name):
    """Import tools/<name>.py (a script folder, not a package)."""
    spec = importlib.util.spec_from_file_location(f"vertebrate_tool_{name}", REPO_DIR / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


replay = load_tool("replay")
extract_poses = load_tool("extract_poses")


def sitting(cx, floor_y, s):
    """Sitting up on the floor after a fall: torso upright, knees bent up.
    The hips stay where they were when lying, so this is NOT "got up"."""
    hip_y = floor_y - 0.25 * s
    k = np.zeros((17, 2), np.float32)
    k[0] = (cx + 0.1 * s, hip_y - 1.45 * s)
    k[5], k[6] = (cx - 0.05 * s, hip_y - s), (cx + 0.05 * s, hip_y - s)
    k[7], k[8] = (cx + 0.1 * s, hip_y - 0.5 * s), (cx + 0.15 * s, hip_y - 0.5 * s)
    k[9], k[10] = (cx + 0.4 * s, hip_y - 0.2 * s), (cx + 0.45 * s, hip_y - 0.2 * s)
    k[11], k[12] = (cx - 0.03 * s, hip_y), (cx + 0.03 * s, hip_y)
    k[13], k[14] = (cx + 0.7 * s, hip_y - 0.5 * s), (cx + 0.73 * s, hip_y - 0.5 * s)
    k[15], k[16] = (cx + 1.2 * s, hip_y), (cx + 1.23 * s, hip_y)
    return k


def blend(a, b, f):
    return a * (1 - f) + b * f


def feed(tracker, people, t, rng):
    """One frame through the same seam as annotate(): posture_state, then update."""
    kps = [np.where(k > 0, k + rng.normal(0, 1.0, k.shape), 0).astype(np.float32) for k in people]
    boxes = [box_of(k, S) for k in kps]
    states = [posture_state(b, k, W, H) for b, k in zip(boxes, kps)]
    tracker.update(boxes, [s == "fallen" for s in states], kps, states, t)


def fall_then_posture_clears(clear_s):
    """Person #1 falls next to a standing bystander (#2) and lies still. The
    bystander walks out of view, #1 sits up (posture clears, but they never get
    up) for `clear_s` seconds, then lies down again. Returns the tracker, the
    time the second lie-down began, and the frame times of the second fall."""
    rng = np.random.default_rng(0)
    tracker = PersonTracker()
    up, down, sit = standing(400, 650, S), lying(400, 650, S), sitting(400, 650, S)
    t0, i = 1000.0, 0

    def frame(people):
        nonlocal i
        feed(tracker, people, t0 + i / FPS, rng)
        i += 1

    for n in range(9 * FPS):                       # 0-9 s: fall at 2 s, then lie still
        t = n / FPS
        f = min(max((t - 2) / 0.5, 0), 1) ** 2
        frame([blend(up, down, f), standing(670, 650, S)])
    for n in range(int(0.5 * FPS)):                # bystander gone; #1 sits up over 0.5 s
        frame([blend(down, sit, (n + 1) / (0.5 * FPS))])
    for _ in range(int(clear_s * FPS)):            # sitting, posture cleared
        frame([sit])
    second_start = t0 + i / FPS
    for n in range(int(0.2 * FPS)):                # lies down again over 0.2 s
        frame([blend(sit, down, (n + 1) / (0.2 * FPS))])
    for _ in range(int(0.4 * FPS)):                # the second, brief fall (~0.4 s)
        frame([down])
    return tracker, second_start


class StaleWatchTest(unittest.TestCase):
    def test_new_fall_after_posture_cleared_starts_a_clean_watch(self):
        """Rows 4-5 of the 29 Nov fall log: the second fall inherited the first
        fall's stillness and bystanders because the old watch never expired."""
        tracker, second_start = fall_then_posture_clears(clear_s=WATCH_UNCONFIRMED_EXPIRE_S + 1.0)
        self.assertEqual(tracker.confirmed_ids(), [1])  # the same person, confirmed again
        report = tracker.aftermath()[1]
        self.assertLess(report["since_fall_s"], 1.0)   # timed from the second fall...
        self.assertEqual(report["longest_still_s"], 0.0)  # ...not the first fall's stillness
        self.assertEqual(report["ever_nearby"], [])       # ...nor its bystander, long gone
        self.assertEqual(report["nearby"], [])

    def test_first_fall_had_stillness_and_a_bystander(self):
        """Guard for the test above: the leaked values were really there."""
        tracker, _ = fall_then_posture_clears(clear_s=0.0)
        report = tracker.aftermath()[1]
        self.assertGreater(report["longest_still_s"], 3.0)
        self.assertEqual(report["ever_nearby"], [2])

    def test_brief_posture_clear_keeps_the_same_watch(self):
        """Posture clearing for less than the expiry (one fall log event, given
        END_GRACE_S) keeps watching the same fall."""
        tracker, _ = fall_then_posture_clears(clear_s=WATCH_UNCONFIRMED_EXPIRE_S - 1.5)
        report = tracker.aftermath()[1]
        self.assertGreater(report["since_fall_s"], 7.0)
        self.assertEqual(report["ever_nearby"], [2])


# Synthetic pose caches -------------------------------------------------------
# Every replayed (even) source frame; all above the Phase 1 keypoint gates.
LINEAR_CONF = np.linspace(0.5, 1.0, 17, dtype=np.float32)


def write_cache(path, frames, clip, fps=30.0):
    """frames: list of [keypoints per person]; saved like tools/extract_poses.py."""
    counts, boxes, points, confs = [], [], [], []
    for i, people in enumerate(frames):
        counts.append(len(people))
        for k in people:
            points.append(k)
            boxes.append(box_of(k, S))
            # Odd source frames are dropped at 15 fps: give them a different
            # confidence so the percentiles show which frames were counted.
            confs.append(LINEAR_CONF if i % 2 == 0 else np.zeros(17, np.float32))
    n = len(points)
    np.savez_compressed(
        path, schema_version=np.int32(1), meta=np.asarray(f'{{"clip": "{clip}"}}'),
        timestamps=np.arange(len(frames), dtype=np.float64) / fps,
        frame_size=np.asarray([W, H], np.int32), det_counts=np.asarray(counts, np.int32),
        boxes=np.asarray(boxes, np.float32).reshape(n, 4),
        box_confs=np.full(n, 0.9, np.float32),
        keypoints_xy=np.asarray(points, np.float32).reshape(n, 17, 2),
        keypoints_conf=np.asarray(confs, np.float32).reshape(n, 17))


def fall_clip(fps=30.0):
    """Person A stands, falls at 2 s and lies still until 7 s. Person B stands far
    off (not nearby) and is missed for 1.5 s, so the tracker gives them a new ID
    (one ID switch). At 4 s a transient detection lasting 4 source frames (2
    replayed at 15 fps) appears standing next to A: a phantom bystander."""
    up, down = standing(400, 650, S), lying(400, 650, S)
    frames = []
    for i in range(int(7 * fps)):
        t = i / fps
        f = min(max((t - 2) / 0.5, 0), 1) ** 2
        people = [blend(up, down, f)]
        if not 3.0 <= t < 4.5:
            people.append(standing(1100, 650, S))
        if 4.0 <= t < 4.0 + 4 / fps:
            people.append(standing(670, 650, S))
        frames.append(people)
    return frames


class ResampleTest(unittest.TestCase):
    def test_30_fps_clip_is_replayed_at_15_fps(self):
        times = np.arange(90) / 30.0
        kept = replay.resample_indices(times, 15.0)
        self.assertEqual(kept, list(range(0, 90, 2)))
        np.testing.assert_allclose(np.diff(times[kept]), 1 / 15, atol=1e-9)

    def test_irregular_timestamps_keep_one_frame_per_slot(self):
        rng = np.random.default_rng(1)
        times = np.cumsum(rng.uniform(0.02, 0.045, 300))
        kept = replay.resample_indices(times, 15.0)
        slots = np.floor((times[kept] - times[0]) * 15 + replay.BIN_EPS)
        self.assertEqual(len(set(slots)), len(kept))  # never two frames in one slot
        self.assertTrue(np.all(np.diff(slots) >= 1))
        self.assertEqual(int(slots[-1]) + 1 - len(kept), 0)  # no slot left empty at this source rate

    def test_slower_clip_or_zero_fps_keeps_every_frame(self):
        times = np.arange(30) / 10.0
        self.assertEqual(replay.resample_indices(times, 15.0), list(range(30)))
        self.assertEqual(replay.resample_indices(np.arange(30) / 30.0, 0), list(range(30)))


class ReplayHarnessTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="vertebrate-replay-"))
        self.caches = self.folder / "poses"
        self.caches.mkdir()
        write_cache(self.caches / "fall-01-cam0.npz", fall_clip(), "fall-01-cam0")
        write_cache(self.caches / "adl-01-cam0.npz", [[standing(400, 650, S)]] * 60, "adl-01-cam0")
        self.labels = self.folder / "labels.csv"
        self.labels.write_text("clip,expected_label,expected_people\nfall-01-cam0,fall,2\n", encoding="utf-8")

    def tearDown(self):
        for path in sorted(self.folder.rglob("*"), reverse=True):
            path.rmdir() if path.is_dir() else path.unlink()
        self.folder.rmdir()

    def run_cli(self, output):
        subprocess.run([sys.executable, str(REPO_DIR / "tools" / "replay.py"), str(self.caches),
                        "-o", str(output), "--labels", str(self.labels), "--label-from-name",
                        "--expected-people", "1", "--quiet"],
                       check=True, capture_output=True, timeout=120, env=dict(os.environ))
        return output.read_bytes()

    def test_two_replays_are_byte_identical(self):
        first, second = self.run_cli(self.folder / "a.csv"), self.run_cli(self.folder / "b.csv")
        self.assertEqual(first, second)
        rows = list(csv.DictReader(io.StringIO(first.decode("utf-8"))))
        self.assertEqual([row["clip"] for row in rows], ["adl-01-cam0", "fall-01-cam0"])  # sorted
        self.assertEqual(tuple(rows[0].keys()), replay.CSV_COLUMNS)

    def test_fall_clip_metrics(self):
        rows = {row["clip"]: row for row in replay.replay_all(
            replay.find_caches([self.caches]), labels=replay.load_labels(self.labels),
            default_people=1, from_name=True, quiet=True)}
        fall, adl = rows["fall-01-cam0"], rows["adl-01-cam0"]
        self.assertEqual((fall["expected_label"], fall["expected_people"]), ("fall", "2"))
        self.assertEqual(fall["confirmed"], "true")
        self.assertEqual(fall["fall_type"], "sudden")
        self.assertLess(abs(float(fall["descent_s"]) - 0.5), 0.2)
        self.assertEqual(fall["id_switches"], "1")         # A, B, B again = 3 persistent IDs for 2 people
        # The 2-frame detection beside A: Phase 1's MIN_TRACK_HITS keeps it out of
        # ever_nearby (it counted 1 in Phase 0, before hit confirmation).
        self.assertEqual(fall["phantom_bystanders"], "0")
        cache = replay.load_cache(self.caches / "fall-01-cam0.npz")
        replayed = int(cache["det_counts"][replay.resample_indices(cache["timestamps"], 15.0)].sum())
        expected = np.percentile(np.tile(LINEAR_CONF, replayed).astype(np.float64), [10, 50])
        self.assertEqual((fall["kp_conf_p10"], fall["kp_conf_p50"]), tuple(f"{v:.3f}" for v in expected))
        self.assertEqual(fall["kp_conf_p50"], "0.750")
        all_frames = np.percentile(cache["keypoints_conf"].astype(np.float64), 10)
        self.assertNotEqual(fall["kp_conf_p10"], f"{all_frames:.3f}")  # dropped frames not counted
        self.assertGreater(float(fall["v_hip_peak"]), 1.25)  # Phase 3: a sudden fall's hip speed
        self.assertEqual(fall["view_quality"], "side_on")    # the stick figures are seen in profile
        self.assertIn(fall["initial_priority"], ("critical", "urgent", "check"))
        self.assertIn(fall["max_priority"], ("critical", "urgent", "check"))
        self.assertGreater(float(fall["longest_still_s"]), 1.0)
        # A clip with nobody falling: labelled from its name, person-fall cells blank.
        self.assertEqual((adl["expected_label"], adl["expected_people"], adl["confirmed"]), ("adl", "1", "false"))
        self.assertEqual((adl["id_switches"], adl["phantom_bystanders"]), ("0", "0"))
        for column in ("fall_type", "descent_s", "pattern", "initial_priority", "max_priority", "longest_still_s"):
            self.assertEqual(adl[column], "", column)

    def test_id_switches_blank_without_expected_people(self):
        row = replay.replay_clip(replay.load_cache(self.caches / "fall-01-cam0.npz"))
        self.assertEqual(row["id_switches"], "")

    def test_phantom_metric_counts_what_enters_ever_nearby(self):
        """The metric itself, with the tracker's bystander gate lowered to 1 hit
        (as before Phase 1): the 2-frame detection is counted once."""
        tracking = sys.modules["app_modules.tracking"]
        saved = tracking.MIN_TRACK_HITS
        tracking.MIN_TRACK_HITS = 1
        try:
            row = replay.replay_clip(replay.load_cache(self.caches / "fall-01-cam0.npz"))
        finally:
            tracking.MIN_TRACK_HITS = saved
        self.assertEqual(row["phantom_bystanders"], "1")

    def test_det_conf_gate_drops_low_confidence_boxes(self):
        cache = replay.load_cache(self.caches / "fall-01-cam0.npz")
        cache["box_confs"] = np.full_like(cache["box_confs"], 0.3)  # below DET_CONF_MIN
        self.assertEqual(replay.replay_clip(cache)["confirmed"], "false")
        self.assertEqual(replay.replay_clip(cache, det_conf=0)["confirmed"], "true")


class ExtractPosesTest(unittest.TestCase):
    def test_extract_writes_a_cache_that_replays(self):
        """A short synthetic video through extract() with a stand-in model (no
        weights, no Ultralytics): the cache format round-trips into replay."""
        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "clip-cam0.avi"
            writer = extract_poses.cv2.VideoWriter(str(video), extract_poses.cv2.VideoWriter_fourcc(*"MJPG"),
                                                   30.0, (W, H))
            if not writer.isOpened():
                self.skipTest("this OpenCV build cannot write a test video")
            for _ in range(12):
                writer.write(np.zeros((H, W, 3), np.uint8))
            writer.release()
            (Path(folder) / "clip-cam1.avi").write_bytes(video.read_bytes())
            found = extract_poses.find_videos([folder], skip_cam1=True)
            self.assertEqual([clip for _, clip in found], ["clip-cam0"])

            person = standing(400, 650, S)
            model = FakePoseModel(person, box_of(person, S))
            arrays = extract_poses.extract(video, model, {})
            self.assertEqual(model.calls, [{"device": "cpu", "verbose": False}] * 12)  # as the camera thread
            np.testing.assert_allclose(arrays["timestamps"], np.arange(12) / 30.0)
            self.assertEqual(arrays["det_counts"].tolist(), [1] * 12)
            cache = Path(folder) / "out" / "clip-cam0.npz"
            extract_poses.save_cache(cache, arrays, {"clip": "clip-cam0"})
            loaded = replay.load_cache(cache)
            self.assertEqual(loaded["clip"], "clip-cam0")
            np.testing.assert_allclose(loaded["keypoints_xy"][0], person, atol=1e-4)
            self.assertEqual(replay.replay_clip(loaded, expected_people=1)["id_switches"], "0")


class _Tensor:
    def __init__(self, array):
        self.array = np.asarray(array, np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakePoseModel:
    """Returns one fixed person per frame, shaped like an Ultralytics result."""
    def __init__(self, keypoints, box):
        self.calls = []
        boxes = type("Boxes", (), {"xyxy": _Tensor([box]), "conf": _Tensor([0.8])})()
        points = type("Keypoints", (), {"xy": _Tensor([keypoints]), "conf": _Tensor([LINEAR_CONF])})()
        self.result = type("Result", (), {"boxes": boxes, "keypoints": points})()

    def predict(self, frame, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


if __name__ == "__main__":
    unittest.main()
