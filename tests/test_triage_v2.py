"""Fall Engine v2 Phase 4: pure monotonic priority_of(), critical_basis,
posture_now, the downgrade dwell and the monotonic safety property
(synthetic, no camera).

Run from the project folder:
    Windows  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
    macOS    .venv/bin/python -m unittest discover -s tests -v
"""
import copy
import itertools
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app_modules import fallanalysis as fa  # noqa: E402
from tests.test_stillness_v2 import FPS, T0, WRIST_ELBOW, lying_pose, watch_lying  # noqa: E402

RANK = {p: i for i, p in enumerate(reversed(fa.PRIORITIES))}  # recovered 0 ... critical 3

FALL_TYPES = ("sudden", "gradual", "unclear", None)
PATTERNS = ("collapse", "chest", "controlled", "trip", "slip", "unsteady", "unclear", None)
START_POSTURES = ("standing", "sitting", None)
BORDERLINE = (False, True, None)
STATUSES = ("watching", "moving", "still", "recovered", None)
STILL_S = (0.0, 3.9, 4.0, 7.9, 8.0, 15.0, None)
CRITICAL = (False, True, None)
NO_RESPONSE = (False, True, None)
FIELDS = ("fall_type", "pattern", "start_posture", "borderline", "status", "still_s", "critical", "no_response")
UNKNOWN = {"fall_type": (None, "unclear"), "pattern": (None, "unclear")}  # other fields: None


def base(**fields) -> dict:
    report = {"fall_type": "gradual", "pattern": "controlled", "start_posture": "standing", "borderline": False,
              "status": "watching", "still_s": 0.0, "critical": False, "no_response": False}
    report.update(fields)
    return report


def consistent(report) -> bool:
    """Reports the watch can produce: lying still (status "still") always sets
    the critical flag, and still time is at least the flag's threshold then."""
    if report["status"] == "still" and report["critical"] is not True:
        return False
    return True


def all_reports():
    for values in itertools.product(FALL_TYPES, PATTERNS, START_POSTURES, BORDERLINE, STATUSES, STILL_S,
                                    CRITICAL, NO_RESPONSE):
        report = dict(zip(FIELDS, values))
        if consistent(report):
            yield report


def stillness(report) -> bool:
    return report.get("status") == "still" or bool(report.get("critical") and report.get("status") != "moving")


class PriorityRulesTest(unittest.TestCase):
    def test_rules(self):
        cases = [
            (base(status="recovered"), "recovered"),
            (base(status="still", critical=True), "critical"),
            (base(critical=True), "critical"),
            (base(critical=True, status="moving"), "check"),
            (base(fall_type="sudden", pattern="collapse", still_s=4.0), "critical"),
            (base(fall_type="sudden", pattern="collapse", still_s=3.9), "urgent"),
            (base(fall_type="sudden", pattern="collapse", still_s=9.0, status="moving"), "urgent"),
            (base(pattern="chest", still_s=8.0), "critical"),
            (base(pattern="chest", still_s=7.9), "urgent"),
            (base(fall_type="sudden", pattern="chest", still_s=0.0), "urgent"),  # §7.3: no sudden clause
            (base(pattern="chest", still_s=12.0, status="moving"), "urgent"),
            (base(), "check"),
            (base(borderline=True), "urgent"),
            (base(start_posture="sitting"), "urgent"),
            (base(start_posture=None), "urgent"),
            (base(no_response=True), "urgent"),
            (base(fall_type="sudden"), "urgent"),
            (base(fall_type="unclear"), "urgent"),
            (base(pattern="unclear"), "urgent"),
            (base(fall_type="sudden", pattern="trip"), "urgent"),
            (base(fall_type="sudden", pattern="slip"), "urgent"),
            (base(pattern="unsteady"), "urgent"),
            ({}, "urgent"),
        ]
        for report, expected in cases:
            with self.subTest(report=report):
                self.assertEqual(fa.priority_of(report), expected)

    def test_constants(self):
        self.assertEqual((fa.COLLAPSE_STILL_S, fa.CHEST_STILL_S, fa.PRIORITY_DWELL_S, fa.SIT_HOLD_S,
                          fa.POSTURE_SEEN_S), (4.0, 8.0, 1.5, 1.0, 1.0))

    def test_pure(self):
        """Same input -> same output, input never changed, no state between calls."""
        for report in all_reports():
            before = copy.deepcopy(report)
            first, basis = fa.priority_of(report), fa.critical_basis(report)
            self.assertEqual(report, before)
            self.assertEqual(fa.priority_of(report), first)
            self.assertEqual(fa.critical_basis(report), basis)
        # Interleaving other calls does not change an answer.
        self.assertEqual(fa.priority_of(base()), "check")
        fa.priority_of(base(status="still", critical=True))
        self.assertEqual(fa.priority_of(base()), "check")


class CriticalBasisTest(unittest.TestCase):
    def test_basis(self):
        self.assertEqual(fa.critical_basis(base(status="still", critical=True)), "stillness")
        self.assertEqual(fa.critical_basis(base(critical=True)), "stillness")
        self.assertEqual(fa.critical_basis(base(pattern="collapse", fall_type="sudden", still_s=4.0)), "kinetics")
        self.assertEqual(fa.critical_basis(base(pattern="chest", still_s=8.0)), "kinetics")
        self.assertEqual(fa.critical_basis(base(pattern="collapse", still_s=5.0, critical=True)), "stillness")
        self.assertIsNone(fa.critical_basis(base(pattern="collapse", still_s=3.0)))
        self.assertIsNone(fa.critical_basis(base(critical=True, status="moving")))
        self.assertIsNone(fa.critical_basis(base(status="recovered", critical=True)))
        self.assertIsNone(fa.critical_basis(base()))

    def test_basis_matches_priority_everywhere(self):
        for report in all_reports():
            critical = fa.priority_of(report) == "critical"
            self.assertEqual(fa.critical_basis(report) is not None, critical, report)


class MonotonicSafetyTest(unittest.TestCase):
    """Blueprint §2.1 / §4.5: replacing one known field with None / "unclear"
    (a) never turns urgent (or higher) into check or recovered, (b) never lowers
    a stillness-based critical, (c) lowers a pattern-driven critical only to
    urgent. Uncertainty never moves a case towards check / recovered."""

    def test_unknown_never_lowers_safety(self):
        checked = 0
        for report in all_reports():
            before = fa.priority_of(report)
            for field in FIELDS:
                if report[field] is None:
                    continue
                for unknown in UNKNOWN.get(field, (None,)):
                    if report[field] == unknown:
                        continue
                    changed = {**report, field: unknown}
                    if not consistent(changed):
                        continue
                    after = fa.priority_of(changed)
                    checked += 1
                    case = (report, field, unknown, before, after)
                    # Nothing unknown ever produces recovered (only seeing them stand does).
                    if before != "recovered":
                        self.assertNotEqual(after, "recovered", case)
                    if before in ("urgent", "critical"):
                        self.assertNotIn(after, ("check", "recovered"), case)  # (a)
                    if before == "critical" and stillness(report) and field not in ("status", "critical"):
                        self.assertEqual(after, "critical", case)  # (b)
                    if before == "critical" and RANK[after] < RANK["critical"]:
                        self.assertEqual(after, "urgent", case)  # (c): never below the floor
                        if field not in ("status", "critical"):  # the stillness evidence itself
                            self.assertEqual(fa.critical_basis(report), "kinetics", case)
        self.assertGreater(checked, 50_000)

    def test_unclear_pattern_drops_kinetic_critical_only_to_urgent(self):
        for pattern, still_s in (("collapse", 4.0), ("chest", 8.0)):
            report = base(fall_type="sudden", pattern=pattern, still_s=still_s)
            self.assertEqual(fa.priority_of(report), "critical")
            self.assertEqual(fa.priority_of({**report, "pattern": "unclear"}), "urgent")
            self.assertEqual(fa.priority_of({**report, "pattern": None}), "urgent")

    def test_unknown_flags_never_open_check(self):
        for field in ("borderline", "no_response", "start_posture", "fall_type", "pattern", "critical"):
            with self.subTest(field=field):
                self.assertEqual(fa.priority_of({**base(), field: None}), "urgent")
                missing = base()
                del missing[field]
                self.assertEqual(fa.priority_of(missing), "urgent")


class StubWatch:
    """Only the dwell state: held_priority() needs nothing else."""
    __slots__ = ("_priority_held", "_downgrade_since")

    def __init__(self):
        self._priority_held = self._downgrade_since = None

    held_priority = fa.PostFallWatch.held_priority


class DowngradeDwellTest(unittest.TestCase):
    def test_upgrades_are_immediate(self):
        w = StubWatch()
        self.assertEqual(w.held_priority(0.0, "check"), "check")
        self.assertEqual(w.held_priority(0.1, "urgent"), "urgent")
        self.assertEqual(w.held_priority(0.2, "critical"), "critical")

    def test_recovered_is_immediate(self):
        w = StubWatch()
        w.held_priority(0.0, "critical")
        self.assertEqual(w.held_priority(0.1, "recovered"), "recovered")
        self.assertIsNone(w._downgrade_since)

    def test_downgrade_waits_for_the_dwell(self):
        w = StubWatch()
        w.held_priority(0.0, "critical")
        for t in (1.0, 1.5, 2.0, 2.49):
            self.assertEqual(w.held_priority(t, "urgent"), "critical", t)
        self.assertEqual(w.held_priority(2.49, "urgent"), "critical")  # same time: same answer
        self.assertEqual(w.held_priority(2.5, "urgent"), "urgent")  # 1.5 s after the drop began
        for t in (3.0, 4.0, 4.49):
            self.assertEqual(w.held_priority(t, "check"), "urgent", t)
        self.assertEqual(w.held_priority(4.5, "check"), "check")

    def test_re_escalation_resets_the_dwell(self):
        w = StubWatch()
        w.held_priority(0.0, "critical")
        self.assertEqual(w.held_priority(1.0, "urgent"), "critical")
        self.assertEqual(w.held_priority(2.0, "critical"), "critical")  # back up: timer reset
        self.assertIsNone(w._downgrade_since)
        self.assertEqual(w.held_priority(3.0, "urgent"), "critical")
        self.assertEqual(w.held_priority(4.4, "urgent"), "critical")  # 1.4 s since the new drop
        self.assertEqual(w.held_priority(4.5, "urgent"), "urgent")

    def test_lower_values_during_the_dwell_keep_counting(self):
        w = StubWatch()
        w.held_priority(0.0, "critical")
        w.held_priority(0.5, "urgent")
        self.assertEqual(w.held_priority(1.0, "check"), "critical")
        self.assertEqual(w.held_priority(2.0, "check"), "check")

    def test_watch_report_holds_critical_after_movement(self):
        """Lying still past critical, then sustained movement: the report keeps
        critical for PRIORITY_DWELL_S after the raw priority drops."""
        def reach(t, k):
            k[WRIST_ELBOW, 1] -= 0.6 * 90 * min(max(t - 20.0, 0.0), 3.0)
            return k
        seen = []
        def probe(t, w):
            report = w.report(w.last_t)
            seen.append((t, fa.priority_of({**report}), report["priority"]))
        watch_lying(seconds=26.0, pose_at=reach, probe=probe)
        raw_drop = next(t for t, raw, held in seen if t > 20.0 and raw != "critical")
        held_drop = next(t for t, raw, held in seen if t > 20.0 and held != "critical")
        self.assertAlmostEqual(held_drop - raw_drop, fa.PRIORITY_DWELL_S, delta=1.0 / FPS + 1e-6)


class PostureNowTest(unittest.TestCase):
    def _watch(self, frames):
        """frames: (seconds, state, seen) appended after confirmation."""
        history = fa.PoseHistory()
        box, k = (0, 0, 10, 10), lying_pose(90)
        history.append(T0, box, k, "fallen")
        watch = fa.PostFallWatch(T0, history)
        t = T0
        for seconds, state, seen in frames:
            for _ in range(int(round(seconds * FPS))):
                t += 1.0 / FPS
                if seen:
                    history.append(t, box, k, state)
                watch.update(t, history, seen)
        return watch, t

    def test_lying(self):
        watch, t = self._watch([(3.0, "fallen", True)])
        self.assertEqual(watch.report(t)["posture_now"], "lying")

    def test_sitting_after_hold(self):
        watch, t = self._watch([(2.0, "fallen", True), (0.8, "too_close", True)])
        self.assertEqual(watch.posture_now(t), "lying")  # not a full SIT_HOLD_S yet
        watch, t = self._watch([(2.0, "fallen", True), (1.2, "too_close", True)])
        self.assertEqual(watch.report(t)["posture_now"], "sitting")
        watch, t = self._watch([(2.0, "fallen", True), (1.2, "too_close", True), (0.2, "fallen", True)])
        self.assertEqual(watch.posture_now(t), "lying")  # one fallen frame breaks the run

    def test_unknown_when_not_seen(self):
        watch, t = self._watch([(2.0, "fallen", True), (0.8, "fallen", False)])
        self.assertEqual(watch.posture_now(t), "lying")
        watch, t = self._watch([(2.0, "fallen", True), (1.2, "fallen", False)])
        self.assertEqual(watch.report(t)["posture_now"], "unknown")

    def test_standing_only_when_recovered(self):
        watch, t = self._watch([(2.0, "fallen", True)])
        watch.recovered_at = t
        self.assertEqual(watch.report(t)["posture_now"], "standing")
        self.assertEqual(watch.report(t + 5.0)["posture_now"], "standing")


class MovedAfterCriticalTest(unittest.TestCase):
    def test_brief_stir_after_critical_is_not_moved_after_critical(self):
        def stir(t, k):
            if 20.0 <= t < 20.4:
                k[WRIST_ELBOW, 1] -= 0.6 * 90
            return k
        watch = watch_lying(seconds=24.0, pose_at=stir)
        self.assertIsNotNone(watch.critical_at)
        self.assertFalse(watch.moved_after_critical)
        report = watch.report(watch.last_t)
        self.assertEqual(report["priority"], "critical")
        self.assertEqual(report["critical_basis"], "stillness")


if __name__ == "__main__":
    unittest.main()
