"""Offscreen rendering and report-update tests for the Case Desk sidebar."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QEasingCurve, QSettings, Qt, QVariantAnimation
from PySide6.QtGui import QColor
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QWidget

from app_modules.casepanel import CasePanel, StillnessGauge
from app_modules.common import AMBER, GUI_PATTERN_LABEL, OK, PRIORITY_META, STYLESHEET, apply_dark_theme
from app_modules.fallanalysis import STILL_CRITICAL_S
from app_modules.falllog import FallLog
from app_modules.motion import FAST, MotionController
from app_modules.urgencymeter import UrgencyMeter


def setUpModule():
    global application
    application = QApplication.instance() or QApplication(["vertebrate-tests", "-platform", "offscreen"])
    apply_dark_theme(application)


def _report(priority="urgent", **fields):
    return {"priority": priority, "status": "watching", "down_s": 12.2, "still_s": 9.2,
            "longest_still_s": 9.2, "fall_type": "gradual", "descent_s": 3.2, **fields}


class UrgencyMeterTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        settings = QSettings(str(directory / "motion.ini"), QSettings.Format.IniFormat)
        self.enterContext(patch("app_modules.motion.QSettings", return_value=settings))
        self.motion = MotionController()
        self.meter = UrgencyMeter()
        self.meter.resize(290, self.meter.height())

    def test_grab_paints_all_levels_in_full_and_reduced_motion(self):
        priorities = ("check", "urgent", "critical", "recovered")
        for reduced in (False, True):
            with self.subTest(reduced_motion=reduced):
                self.motion.set_reduced_motion(reduced)
                self.meter.set_priority(None, self.motion)
                dormant = self.meter.grab().toImage()
                self.assertFalse(dormant.isNull())
                self.assertEqual(self.meter.toolTip(),
                                 "Five consecutive frames of the same person (not a fixed duration).")
                previous = dormant
                for streak in range(1, 6):
                    self.meter.set_streak(streak, self.motion)
                    if not reduced:
                        animation = self.meter.findChildren(QVariantAnimation)[-1]
                        self.assertEqual(animation.duration(), FAST)
                        animation.setCurrentTime(FAST)
                    rendered = self.meter.grab().toImage()
                    self.assertNotEqual(rendered, previous)
                    self.assertEqual(self.meter._fill, streak)
                    previous = rendered
                self.assertIn(QColor(AMBER).rgb(), self._pixels(previous))

                for priority in priorities:
                    self.meter.set_priority(priority, self.motion)
                    if not reduced and priority != "recovered":
                        self.meter.findChildren(QVariantAnimation)[-1].setCurrentTime(FAST)
                    rendered = self.meter.grab().toImage()
                    self.assertNotEqual(rendered, previous)
                    self.assertEqual(self.meter._fill, PRIORITY_META[priority][2])
                    self.assertIn(QColor(PRIORITY_META[priority][3]).rgb(), self._pixels(rendered))
                    previous = rendered
                self.assertIn(QColor(OK).rgb(), self._pixels(previous))

    def test_retargets_from_current_fill_and_eases_reset_in(self):
        self.meter.set_streak(3, self.motion)
        growth = self.meter.findChild(QVariantAnimation)
        self.assertEqual(growth.easingCurve().type(), QEasingCurve.Type.OutCubic)
        growth.setCurrentTime(FAST // 2)
        partial = self.meter._fill
        self.meter.set_streak(3, self.motion)
        self.assertEqual(self.meter.findChildren(QVariantAnimation), [growth])
        self.meter.set_streak(0, self.motion)
        reset = self.meter.findChildren(QVariantAnimation)[-1]
        self.assertEqual(reset.startValue(), partial)
        self.assertEqual(reset.easingCurve().type(), QEasingCurve.Type.InCubic)
        reset.setCurrentTime(FAST)
        self.assertEqual(self.meter._fill, 0)

    @staticmethod
    def _pixels(image):
        return {image.pixel(x, y) for x in range(image.width()) for y in range(image.height())}


class CasePanelTest(unittest.TestCase):
    def setUp(self):
        self.host = QWidget()
        self.host.resize(320, 800)
        self.addCleanup(self.host.close)
        self.panel = CasePanel(parent=self.host)
        self.panel.setStyleSheet(STYLESHEET)
        self.panel.resize(self.host.size())
        self.host.show()
        application.processEvents()

    def _update(self, reports=None, **kwargs):
        data = {"state": "monitoring", "reports": reports or {}, "current": None,
                "priority": None, "last_finished": None, "streak": 0, "leader_id": 0}
        self.panel.update_cases(**(data | kwargs))

    def _order(self):
        layout = self.panel._rows_layout
        return [layout.itemAt(index).widget().person_id for index in range(layout.count())]

    def test_spine_copy_and_case_rows_sorted_by_priority_then_id(self):
        self._update(state="idle")
        self.assertEqual(self.panel.count.text(), "Standby")
        self._update(streak=3, leader_id=2)
        self.assertEqual(self.panel.reading.text(), "Possible fall · #2 · 3 of 5 frames")

        reports = {5: _report("check"), 9: _report("critical"), 3: _report("critical"),
                   7: _report("urgent"), 1: _report("recovered", status="recovered"),
                   8: _report("urgent")}
        self._update(reports, state="fall", current={"people": {1, 3, 5, 7, 9}}, priority="critical")
        self.assertEqual(self._order(), [3, 9, 7, 5, 1])
        self.assertEqual(self.panel.count.text(), "4 active")
        self.assertEqual(self.panel.meter.priority, "critical")
        self.assertTrue(self.panel.estimate.isVisible())
        self.assertEqual(self.panel._rows[1].stillness.text(), "Got up")
        self.assertIn("▮▮▯", self.panel._rows[7].badge.text())

    def test_case_disclosure_and_gauge_preserve_identity_across_updates(self):
        chest = _report("critical", pattern="chest", chest_s=1.4, with_them=[3], helpers=[3],
                        help_after_s=5, moved=True)
        reports = {2: chest, 4: _report("urgent", nearby=[7])}
        event = {"people": {2, 4}}
        self._update(reports, state="fall", current=event, priority="critical")
        application.processEvents()
        row = self.panel._rows[2]
        self.assertEqual(row.reading.text(), GUI_PATTERN_LABEL["chest"])
        self.assertEqual(row.down.text(), "Down 0:12")
        self.assertEqual(row.stillness.text(), "Still 9 of 15 s")
        self.assertIsInstance(row.gauge, StillnessGauge)
        self.assertEqual(row.gauge._fraction, 9 / STILL_CRITICAL_S)
        self.assertFalse(row.gauge.grab().isNull())
        self.assertEqual(row.help.text(), "✓ With them (#3)")
        self.assertEqual(self.panel._rows[4].help.text(), "◈ Someone nearby (#7)")

        self.assertTrue(row.details.isHidden())
        row.disclosure.setFocus()
        QTest.keyClick(row.disclosure, Qt.Key.Key_Space)
        self.assertTrue(row.details.isVisible())
        self.assertIn("phone or cup", row.explanation.text())
        self.assertIn("3.2 s descent", row.explanation.text())
        self.assertIn("Signs · Hand held to the chest for 1.4 s.", row.explanation.text())
        self.assertIn("Longest still 9 s", row.explanation.text())
        self.assertIn("Reached them after 5 s (#3)", row.explanation.text())

        with patch("app_modules.casepanel.pattern_detail") as signs, patch.object(QWidget, "setStyleSheet") as styles:
            reports[2] = chest | {"down_s": 12.8, "still_s": 9.7, "longest_still_s": 9.7}
            self._update(reports, state="fall", current=event, priority="critical")
            signs.assert_not_called()
            styles.assert_not_called()
        self.assertIs(self.panel._rows[2], row)
        self.assertTrue(row.details.isVisible())

        reports[2] = chest | {"priority": "check", "down_s": 13.0, "status": "moving"}
        self._update(reports, state="fall", current=event, priority="urgent")
        self.assertEqual(self._order(), [4, 2])
        self.assertIs(self.panel._rows[2], row)
        self.assertTrue(row.details.isVisible())
        self.assertEqual(row.down.text(), "Down 0:13")
        self.assertEqual(row.stillness.text(), "Moving")

    def test_help_states_and_unclear_limitation(self):
        base = _report(fall_type="unclear", descent_s=None, type_note="not seen standing before the fall",
                       still_s=0)
        cases = [({}, "○ Nobody nearby"),
                 ({"nearby": [3]}, "◈ Someone nearby (#3)"),
                 ({"nearby": [3], "no_response": True}, "! Nobody has responded"),
                 ({"nearby": [3], "approaching": [3]}, "→ Coming over (#3)"),
                 ({"nearby": [3], "with_them": [3]}, "✓ With them (#3)")]
        for fields, expected in cases:
            self._update({2: base | fields}, state="fall", current={"people": {2}}, priority="urgent")
            row = self.panel._rows[2]
            self.assertEqual(row.help.text(), expected)
        self.assertEqual(row.stillness.text(), "Watching")
        self.assertIn("not seen standing before the fall", row.explanation.text())
        self.assertIn("Starting from a seat", row.explanation.text())

    def test_last_event_uses_fall_log_and_emits_when_clicked(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("app_modules.falllog.FALL_LOG_DIR", directory))
        log = FallLog("test")
        log.update(True, None, [2])
        log.close_event("Got up")
        event = log.last_finished
        self._update(last_finished=event, state="idle")
        self.assertEqual(self.panel.last_event.text(),
                         f"Last event {event['fall_detected_at'][11:16]} → {event['ended_at'][11:16]} · Got up · Fall log ›")
        self.assertTrue(self.panel.last_event.isVisible())
        requested = QSignalSpy(self.panel.open_log_requested)
        QTest.mouseClick(self.panel.last_event, Qt.MouseButton.LeftButton)
        self.assertEqual(requested.count(), 1)

        self._update({2: _report("recovered", status="recovered")}, last_finished=event)
        self.assertEqual(self._order(), [2])
        self.assertTrue(self.panel.last_event.isVisible())
        self._update(last_finished=event)
        self.assertEqual(self._order(), [])
        self._update(last_finished=event, state="fall", current={"people": {2}}, priority="urgent")
        self.assertTrue(self.panel.last_event.isHidden())
