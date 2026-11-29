"""Fall Engine v2 Phase 3: kinematics helpers, the partition-complete descent
and the ternary pattern rules (synthetic, no camera or model).

The matrix test replays 240 synthetic falls through the real tracker and
takes about a minute or two.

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

import synthetic_falls as sf  # noqa: E402
from app_modules import fallanalysis as fa  # noqa: E402
from app_modules import kinematics as kin  # noqa: E402
from app_modules.common import posture_state  # noqa: E402
from app_modules.tracking import PersonTracker  # noqa: E402
from test_fall_analysis import H, W, box_of  # noqa: E402

L0 = 90.0
AZIMUTHS, RATES, SEEDS = (0, 45, 90), (15, 30), range(8)


def final_report(frames):
    """Feed (t, keypoints) frames through posture_state + PersonTracker, as the
    app does, and return the watched person's last report (None if no fall)."""
    tracker = PersonTracker()
    for t, k in frames:
        box = box_of(k, L0)
        state = posture_state(box, k, W, H)
        tracker.update([box], [state == "fallen"], [k], [state], 1000.0 + t)
    reports = tracker.aftermath()
    return next(iter(reports.values())) if reports else None


class Sample:
    def __init__(self, joints, state="standing"):
        self.joints, self.state = np.asarray(joints, dtype=np.float32), state


def torso(dx, dy, shoulder_width=0.0):
    """Joints with the hips at (300, 400) and the shoulder centre at (300 - dx, 400 - dy)."""
    j = np.full((17, 2), np.nan, np.float32)
    j[11], j[12] = (300, 400), (300, 400)
    j[5], j[6] = (300 - dx - shoulder_width / 2, 400 - dy), (300 - dx + shoulder_width / 2, 400 - dy)
    return j


class MedianFilterTest(unittest.TestCase):
    def test_spike_removed_and_edges_kept(self):
        x = np.array([1.0, 1.0, 9.0, 1.0, 1.0, 5.0])
        np.testing.assert_array_equal(kin.median_filter_3(x), [1, 1, 1, 1, 1, 5])

    def test_equal_lag_keeps_order_between_joints(self):
        n = 20
        seq = np.zeros((n, 17, 2))
        seq[8:, 11, 1] = 100.0   # hips step down at frame 8
        seq[10:, 9, 1] = 100.0   # hands two frames later
        out = kin.median_filter_3(seq)
        self.assertEqual(out.shape, seq.shape)
        self.assertEqual(int(np.argmax(out[:, 11, 1] > 50)), 8)
        self.assertEqual(int(np.argmax(out[:, 9, 1] > 50)), 10)

    def test_nan_handling(self):
        x = np.array([1.0, np.nan, 3.0, 4.0, 100.0, 6.0])
        out = kin.median_filter_3(x)
        self.assertTrue(np.isnan(out[1]))        # a missing value is not invented
        self.assertEqual(out[2], 3.5)            # its missing neighbour is ignored
        self.assertEqual(out[4], 6.0)            # spike between 4 and 6


class WindowedSlopeTest(unittest.TestCase):
    def test_linear_ramp(self):
        t = np.arange(30) / 15.0
        np.testing.assert_allclose(kin.windowed_slope(t, 2.0 * t + 5.0), 2.0, atol=1e-9)

    def test_noise_is_attenuated_at_15_fps(self):
        rng = np.random.default_rng(0)
        t = np.arange(300) / 15.0
        y = rng.normal(0.0, 1.0, len(t))
        slope = kin.windowed_slope(t, y)
        finite_difference = np.diff(y) / np.diff(t)
        self.assertLess(np.std(slope), np.std(finite_difference) / 3.0)

    def test_window_and_nan(self):
        self.assertTrue(np.isnan(kin.windowed_slope(np.arange(3) / 15.0, np.arange(3.0))).all())  # < 0.3 s
        t = np.arange(15) / 15.0
        y = 3.0 * t
        y[7] = np.nan
        np.testing.assert_allclose(kin.windowed_slope(t, y), 3.0, atol=1e-9)
        cols = kin.windowed_slope(t, np.stack([t, -t], axis=1))
        np.testing.assert_allclose(cols, np.tile([1.0, -1.0], (15, 1)), atol=1e-9)


class TiltTest(unittest.TestCase):
    def test_angles(self):
        self.assertAlmostEqual(kin.torso_tilt_deg(torso(0, L0), L0), 0.0, places=3)
        self.assertAlmostEqual(kin.torso_tilt_deg(torso(L0, 0), L0), 90.0, places=3)
        # front-on, leaning towards the camera: the torso looks half as long
        self.assertAlmostEqual(kin.torso_tilt_deg(torso(0, 0.5 * L0), L0), 60.0, places=3)
        # longer on screen than l0: measured against its own length (45 degrees in the image)
        self.assertAlmostEqual(kin.torso_tilt_deg(torso(L0, L0), L0), 45.0, places=3)

    def test_masked_when_unreliable(self):
        self.assertIsNone(kin.torso_tilt_deg(torso(0, 0.3 * L0), L0))  # < 0.35 l0 on screen
        self.assertIsNone(kin.torso_tilt_deg(torso(0, L0), None))
        missing = torso(0, L0)
        missing[[11, 12]] = np.nan
        self.assertIsNone(kin.torso_tilt_deg(missing, L0))
        series = kin.torso_tilt_series(np.stack([torso(0, L0), missing, torso(L0, 0)]), L0)
        np.testing.assert_allclose(series, [0.0, np.nan, 90.0], atol=1e-3)


class ViewQualityTest(unittest.TestCase):
    def test_views(self):
        def view(width, state="standing"):
            return kin.view_quality([Sample(torso(0, L0, width), state)] * 5, L0)
        self.assertEqual(view(0.1 * L0), "side_on")
        self.assertEqual(view(0.5 * L0), "oblique")
        self.assertEqual(view(0.76 * L0), "front_on")
        self.assertEqual(view(0.76 * L0, state="fallen"), "unknown")  # standing frames only
        self.assertEqual(kin.view_quality([Sample(torso(0, L0, 10))], None), "unknown")


class CrossingTest(unittest.TestCase):
    def test_crossing(self):
        t = np.arange(10) / 10.0
        y = 100.0 + 100.0 * t   # 100 -> 190 px
        self.assertAlmostEqual(kin.crossing_time_50(t, y, 100.0, 200.0, 36.0), 0.5)
        self.assertIsNone(kin.crossing_time_50(t, y, 100.0, 130.0, 36.0))   # dropped too little
        self.assertIsNone(kin.crossing_time_50(t, y, 300.0, 400.0, 36.0))   # never got there
        y[5] = np.nan
        self.assertAlmostEqual(kin.crossing_time_50(t, y, 100.0, 200.0, 36.0), 0.5)


class FallMatrixTest(unittest.TestCase):
    """{collapse, slip, trip, sit_down, controlled} x {0, 45, 90 deg} x {15, 30 fps} x 8 seeds."""

    @classmethod
    def setUpClass(cls):
        cls.results = {}
        for name in sf.SCENARIOS:
            for azimuth in AZIMUTHS:
                for fps in RATES:
                    for seed in SEEDS:
                        cls.results[name, azimuth, fps, seed] = final_report(
                            sf.clip_frames(name, azimuth, fps, seed))

    def test_no_confident_wrong_label(self):
        wrong = []
        for (name, azimuth, fps, seed), report in self.results.items():
            expected_type, expected_pattern = sf.EXPECTED[name]
            if report is None:
                wrong.append((name, azimuth, fps, seed, "no fall confirmed"))
                continue
            if report["fall_type"] not in (expected_type, "unclear") or \
                    report["pattern"] not in (expected_pattern, "unclear", None):
                wrong.append((name, azimuth, fps, seed, report["fall_type"], report["pattern"]))
        self.assertEqual(wrong, [])

    def test_side_on_slip_is_a_slip_on_every_seed(self):
        """The hands reach the floor just after the hips: the Phase 2 rule
        ("hands win a 0.1 s tie") read this as a trip on 16 of 16 runs."""
        for fps in RATES:
            labels = [self.results["slip", 90, fps, seed]["pattern"] for seed in SEEDS]
            self.assertEqual(labels, ["slip"] * 8, f"{fps} fps")

    def test_front_on_trip_is_never_a_collapse(self):
        for fps in RATES:
            for seed in SEEDS:
                report = self.results["trip", 0, fps, seed]
                self.assertNotEqual(report["pattern"], "collapse")
                self.assertEqual(report["view_quality"], "front_on")
                self.assertIsNone(report["direction"])          # unknown, never False
                self.assertIsNone(report["arms"])
                self.assertIn("camera angle front-on", fa.pattern_detail(report).lower())

    def test_report_carries_the_new_measurements(self):
        report = self.results["trip", 90, 15, 0]
        self.assertEqual(report["view_quality"], "side_on")
        self.assertEqual(report["start_posture"], "standing")
        self.assertGreater(report["v_hip_peak"], fa.GRADUAL_MAX_V)
        gentle = self.results["controlled", 90, 15, 0]
        self.assertLess(gentle["v_hip_peak"], fa.GRADUAL_MAX_V)


def chest_clip(slump_deg, fps=15, seed=0, azimuth=90):
    """Stands 1.8 s longer holding a hand at the chest (a phone, or chest pain),
    the torso leaning `slump_deg` forwards, then sits down and rolls back."""
    lean = np.radians(slump_deg)
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(int(10.5 * fps)):
        t = i / fps
        pose = sf.pose_at("sit_down", t - 1.8)
        if t < 3.3:  # until the descent is under way
            hips_u = 0.90
            for j in (0, 5, 6):  # upper body leans about the hips
                f, u = pose[j, 0], pose[j, 2] - hips_u
                pose[j, 0], pose[j, 2] = f * np.cos(lean) + u * np.sin(lean), hips_u + u * np.cos(lean) - f * np.sin(lean)
            chest_f = 0.5 * 0.35 * np.sin(lean) + 0.12  # just in front of the chest spot
            chest_u = hips_u + 0.5 * (1 - 0.35) * np.cos(lean)
            for side, sign in ((0, 1), (1, -1)):
                pose[9 + side] = (chest_f, 0.05 * sign, chest_u)
                pose[7 + side] = (chest_f - 0.08, 0.22 * sign, chest_u - 0.15)
        k = sf.project(pose, azimuth)
        seen = k[:, 0] > 0
        k[seen] += rng.normal(0, 1.5, (int(seen.sum()), 2)).astype(np.float32)
        frames.append((t, k))
    return frames


class ChestTest(unittest.TestCase):
    def test_phone_held_upright_is_not_chest(self):
        for fps in RATES:
            for seed in range(3):
                with self.subTest(fps=fps, seed=seed):
                    report = final_report(chest_clip(0.0, fps, seed))
                    self.assertGreaterEqual(report["chest_s"], fa.CHEST_MIN_S)  # the hold was seen...
                    self.assertNotEqual(report["pattern"], "chest")             # ...but no slump
                    self.assertIn(report["pattern"], ("controlled", "unclear"))

    def test_hand_on_chest_while_slumping_is_chest(self):
        report = final_report(chest_clip(25.0))
        self.assertEqual(report["fall_type"], "gradual")
        self.assertEqual(report["pattern"], "chest")


if __name__ == "__main__":
    unittest.main()
