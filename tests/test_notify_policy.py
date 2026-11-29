"""Fall Engine v2 Phase 5: one caregiver notification per person-fall
(NotifyPlanner). Pure Python with an injected clock: no Qt, no camera.

Run from the project folder:
    Windows  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
    macOS    .venv/bin/python -m unittest discover -s tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app_modules.notifypolicy import (  # noqa: E402
    NOTIFY_CRITICAL_KINETIC_HOLD_S, NOTIFY_DOWN_CAP_S, UNKNOWN_OUTCOME, NotifyPlanner, NotifySnapshot,
)

DT = 0.25  # MainWindow steps the planners every alarm tick (250 ms) and every frame


def snap(priority="urgent", basis=None, posture="lying", down=0.0, active=True, delay=30.0, rang=False,
         stop=None, report=None):
    report = {"priority": priority, "posture_now": posture} if report is None else report
    return NotifySnapshot(priority=priority, critical_basis=basis, posture_now=posture, fall_active=active,
                          down_s=down, siren_delay_s=delay, siren_rang=rang, stop_reason=stop, report=report)


def run(planner, frames, t0=0.0):
    """frames: list of (seconds, kwargs for snap) steps every DT; `down` counts up.
    Returns [(time, Notification)] for every send."""
    sent, t, down = [], t0, 0.0
    for seconds, kwargs in frames:
        for _ in range(max(1, int(round(seconds / DT)))):
            result = planner.step(t, snap(down=down, **kwargs))
            if result is not None:
                sent.append((t, result))
            t += DT
            down += DT
    return sent


class LatchTest(unittest.TestCase):
    """(1) At most one send per (event, person), whatever happens afterwards."""

    def test_at_most_one_send_in_every_scenario(self):
        scenarios = [
            [(5, {"priority": "critical", "basis": "stillness"}), (40, {"priority": "critical", "rang": True}),
             (1, {"active": False, "posture": "standing", "priority": "recovered"})],
            [(40, {"priority": "urgent"}), (5, {"priority": "critical", "basis": "stillness"}),
             (1, {"stop": "Camera stopped"})],
            [(12, {"priority": "critical", "basis": "kinetics"}), (40, {"priority": "urgent", "rang": True})],
            [(3, {"priority": "check"}), (1, {"active": False, "posture": "sitting"}),
             (1, {"active": False, "stop": "App closed"})],
            [(1, {"priority": "check"}), (1, {"stop": "Error: camera lost"}), (1, {"active": False})],
            [(60, {"priority": "check", "delay": 0.0})],
        ]
        for frames in scenarios:
            with self.subTest(frames=frames):
                self.assertEqual(len(run(NotifyPlanner(1), frames)), 1)

    def test_nothing_after_sent(self):
        planner = NotifyPlanner(1)
        self.assertIsNotNone(planner.step(0.0, snap("critical", "stillness")))
        self.assertTrue(planner.sent)
        for kwargs in ({"active": False, "posture": "standing"}, {"stop": "Camera stopped"},
                       {"rang": True}, {"priority": "critical", "basis": "stillness"}):
            self.assertIsNone(planner.step(1.0, snap(**kwargs)))


class EndOutcomeTest(unittest.TestCase):
    """(2) A check fall that ends: standing -> Recovered, sitting / unknown -> Check, no ping."""

    def _end(self, posture, priority="check"):
        planner = NotifyPlanner(1)
        sent = run(planner, [(4, {"priority": priority, "posture": posture})])
        self.assertEqual(sent, [])
        return planner.step(10.0, snap(priority=None, posture=None, active=False, report={}))

    def test_standing_is_recovered(self):
        result = self._end("standing", "recovered")
        self.assertEqual((result.label, result.priority, result.ping, result.trigger),
                         ("Recovered", "recovered", False, "end"))
        self.assertIn("Got up", result.outcome)

    def test_sitting_is_check(self):
        result = self._end("sitting")
        self.assertEqual((result.label, result.ping), ("Check", False))
        self.assertIn("Sitting", result.outcome)

    def test_unknown_and_lying_are_check(self):
        for posture in ("unknown", "lying"):
            with self.subTest(posture=posture):
                result = self._end(posture)
                self.assertEqual((result.label, result.ping), ("Check", False))

    def test_stored_posture_survives_the_expired_watch(self):
        """The watch expires with the event (END_GRACE_S): the last report says standing."""
        planner = NotifyPlanner(1)
        planner.step(0.0, snap("recovered", posture="standing"))
        planner.step(1.0, snap(priority=None, posture=None, report={}))  # watch gone, event in grace
        result = planner.step(2.0, snap(priority=None, posture=None, active=False, report={}))
        self.assertEqual(result.label, "Recovered")
        self.assertEqual(result.report.get("posture_now"), "standing")


class SirenTest(unittest.TestCase):
    """(3) Urgent: nothing before the siren, one at siren time with a ping; siren Off uses the cap."""

    def test_urgent_waits_for_the_siren(self):
        planner = NotifyPlanner(1)
        self.assertEqual(run(planner, [(19.75, {"priority": "urgent", "delay": 20.0})]), [])
        result = planner.step(20.0, snap("urgent", down=20.0, delay=20.0))
        self.assertEqual((result.label, result.ping, result.trigger), ("Urgent", True, "siren"))

    def test_siren_rang_flag_triggers(self):
        result = NotifyPlanner(1).step(0.0, snap("urgent", down=3.0, delay=60.0, rang=True))
        self.assertEqual(result.label, "Urgent")
        self.assertTrue(result.siren_rang)
        self.assertEqual(result.outcome, "Still down when the siren rang")

    def test_siren_off_uses_the_down_cap(self):
        sent = run(NotifyPlanner(1), [(45, {"priority": "urgent", "delay": 0.0})])
        self.assertEqual(len(sent), 1)
        self.assertAlmostEqual(sent[0][0], NOTIFY_DOWN_CAP_S, delta=DT)
        self.assertEqual(NOTIFY_DOWN_CAP_S, 30.0)


class UrgentEndsEarlyTest(unittest.TestCase):
    """(4) An urgent fall that ends before the siren sends once, at the end."""

    def test_one_send_at_the_end(self):
        planner = NotifyPlanner(1)
        self.assertEqual(run(planner, [(8, {"priority": "urgent", "delay": 30.0})]), [])
        result = planner.step(9.0, snap(priority=None, posture=None, active=False, report={}))
        self.assertEqual((result.label, result.trigger, result.ping), ("Check", "end", False))
        self.assertEqual(result.peak_priority, "urgent")


class CriticalTest(unittest.TestCase):
    """(5) Kinetic critical after 10 s (cancelled on drop, restarted on re-escalation,
    basis None during the dwell); stillness critical at once."""

    def test_kinetic_critical_after_the_hold(self):
        planner = NotifyPlanner(1)
        sent = run(planner, [(2, {"priority": "urgent"}), (12, {"priority": "critical", "basis": "kinetics"})])
        self.assertEqual(len(sent), 1)
        t, result = sent[0]
        self.assertAlmostEqual(t, 2.0 + NOTIFY_CRITICAL_KINETIC_HOLD_S, delta=1e-9)
        self.assertEqual((result.label, result.ping, result.trigger), ("Critical", True, "critical_kinetics"))
        self.assertEqual(NOTIFY_CRITICAL_KINETIC_HOLD_S, 10.0)

    def test_drop_cancels_and_re_escalation_restarts(self):
        planner = NotifyPlanner(1)
        sent = run(planner, [(6, {"priority": "critical", "basis": "kinetics"}), (2, {"priority": "urgent"}),
                             (9.75, {"priority": "critical", "basis": "kinetics"})])
        self.assertEqual(sent, [])  # 6 s, dropped at 6.0, critical again from 8.0 (last step 17.5)
        self.assertIsNone(planner.step(17.75, snap("critical", "kinetics", down=17.75)))
        result = planner.step(8.0 + NOTIFY_CRITICAL_KINETIC_HOLD_S, snap("critical", "kinetics", down=18.0))
        self.assertIsNotNone(result)
        self.assertEqual(result.trigger, "critical_kinetics")

    def test_basis_none_during_the_dwell_keeps_the_hold(self):
        """Phase 4: the held priority stays critical up to 1.5 s after the raw one
        drops, with critical_basis already None."""
        planner = NotifyPlanner(1)
        self.assertEqual(run(planner, [(5, {"priority": "critical", "basis": "kinetics"}),
                                       (1.5, {"priority": "critical", "basis": None}),
                                       (3.25, {"priority": "critical", "basis": "kinetics"})]), [])
        result = planner.step(9.75 + 0.25, snap("critical", None, down=10.0))
        self.assertEqual(result.trigger, "critical_kinetics")  # basis None: still the kinetics hold

    def test_basis_none_then_drop_cancels(self):
        planner = NotifyPlanner(1)
        sent = run(planner, [(5, {"priority": "critical", "basis": "kinetics"}),
                             (1.5, {"priority": "critical", "basis": None}), (1, {"priority": "urgent"}),
                             (5, {"priority": "critical", "basis": "kinetics"})])
        self.assertEqual(sent, [])

    def test_stillness_critical_at_once(self):
        planner = NotifyPlanner(1)
        self.assertEqual(run(planner, [(16, {"priority": "urgent", "delay": 60.0})]), [])
        result = planner.step(16.0, snap("critical", "stillness", down=16.0, delay=60.0,
                                         report={"still_s": 15.2, "posture_now": "lying"}))
        self.assertEqual((result.label, result.ping, result.trigger), ("Critical", True, "critical_stillness"))
        self.assertIn("Not moving for 15 s", result.outcome)


class CheckPromotionTest(unittest.TestCase):
    """(6) A check person still down at siren time is promoted to Urgent."""

    def test_promoted(self):
        for delay, at in ((20.0, 20.0), (0.0, NOTIFY_DOWN_CAP_S)):
            with self.subTest(delay=delay):
                sent = run(NotifyPlanner(1), [(at + 5, {"priority": "check", "delay": delay})])
                self.assertEqual(len(sent), 1)
                self.assertAlmostEqual(sent[0][0], at, delta=DT)
                self.assertEqual((sent[0][1].label, sent[0][1].ping), ("Urgent", True))


class StopTest(unittest.TestCase):
    """(7) Camera stop with nothing sent: one send, at least Urgent, outcome unknown."""

    def test_stop(self):
        for priority, label in (("check", "Urgent"), ("urgent", "Urgent"), ("recovered", "Urgent"),
                                (None, "Urgent"), ("critical", "Critical")):
            with self.subTest(priority=priority):
                planner = NotifyPlanner(1)
                result = planner.step(3.0, snap(priority, "kinetics" if priority == "critical" else None,
                                                 active=False, stop="Camera stopped"))
                self.assertEqual((result.label, result.ping, result.trigger), (label, True, "stop"))
                self.assertEqual(result.outcome, UNKNOWN_OUTCOME)
                self.assertIsNone(planner.step(4.0, snap(priority, stop="Camera stopped")))


class SecondPersonTest(unittest.TestCase):
    """(8) A second person in the same event notifies independently."""

    def test_independent(self):
        planners = {1: NotifyPlanner(1), 2: NotifyPlanner(2)}
        sent = {1: [], 2: []}
        for i in range(int(40 / DT)):
            t = i * DT
            for pid, start in ((1, 0.0), (2, 8.0)):
                if t < start:
                    continue
                kwargs = ({"priority": "critical", "basis": "stillness"} if pid == 1 and t >= 16.0
                          else {"priority": "urgent", "delay": 20.0, "rang": t >= 20.0})
                result = planners[pid].step(t, snap(down=t - start, **kwargs))
                if result is not None:
                    sent[pid].append((t, result.label))
        self.assertEqual(sent[1], [(16.0, "Critical")])
        self.assertEqual(sent[2], [(20.0, "Urgent")])  # person 1's message did not silence person 2


class NeverRecoveredOnUnknownTest(unittest.TestCase):
    """(9) Recovered only after being seen standing."""

    def test_unknown_never_recovered(self):
        for posture in ("unknown", "lying", "sitting", None):
            for priority in ("check", "urgent", "critical", None):
                with self.subTest(posture=posture, priority=priority):
                    planner = NotifyPlanner(1)
                    results = [planner.step(0.0, snap(priority, posture=posture,
                                                      report={} if posture is None else None)),
                               planner.step(1.0, snap(priority=None, posture=None, active=False, report={}))]
                    results = [r for r in results if r is not None]
                    self.assertEqual(len(results), 1)
                    self.assertNotEqual(results[0].label, "Recovered")
                    self.assertNotEqual(results[0].priority, "recovered")
        planner = NotifyPlanner(1)
        result = planner.step(0.0, snap("recovered", posture="standing", stop="App closed"))
        self.assertNotEqual(result.label, "Recovered")


if __name__ == "__main__":
    unittest.main()
