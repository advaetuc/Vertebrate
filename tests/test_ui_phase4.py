"""Offscreen checks for Phase 4 alarm, caregiver and diagnostics presentation."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QObject, QPoint, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from app_modules.alarmring import AlarmRing
from app_modules.caregivers import CaregiverDialog, load_caregiver_config
from app_modules.common import ACCENT, DANGER, OK, WARN, apply_dark_theme
from app_modules.fallanalysis import HISTORY_SECONDS
from app_modules.mainwindow import MainWindow


def setUpModule():
    global application
    application = QApplication.instance() or QApplication(["vertebrate-tests", "-platform", "offscreen"])
    apply_dark_theme(application)


class _Notifier(QObject):
    result = Signal(str, bool, str)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.config = load_caregiver_config(settings)
        self.active = False
        self.send = Mock(return_value=True)
        self.flush = Mock()


class _StatsWorker(QObject):
    stats_ready = Signal(float, float, int)


class AlarmRingTest(unittest.TestCase):
    def test_ring_paints_all_states_and_skips_identical_readings(self):
        ring = AlarmRing()
        previous = ring.grab().toImage()
        self.assertFalse(previous.isNull())
        self.assertEqual(ring.accessibleName(), "Local alarm off")
        for delay, remaining, ringing, name, tone in (
            (30, None, False, "Local alarm armed at 30 seconds", None),
            (30, 16, False, "Local alarm in 16 seconds", WARN),
            (30, 5, False, "Local alarm in 5 seconds", DANGER),
            (30, 0, True, "Local alarm ringing", DANGER),
            (0, None, False, "Local alarm off", None),
        ):
            with self.subTest(name=name):
                ring.set_reading(delay, remaining, ringing=ringing)
                image = ring.grab().toImage()
                self.assertNotEqual(image, previous)
                self.assertEqual(ring.accessibleName(), name)
                if tone:
                    pixels = {image.pixel(x, y) for x in range(image.width()) for y in range(image.height())}
                    self.assertIn(QColor(tone).rgb(), pixels)
                previous = image
        with patch.object(ring, "update") as repaint:
            ring.set_reading(0)
            repaint.assert_not_called()


class SidebarTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.settings = QSettings(str(directory / "ui.ini"), QSettings.Format.IniFormat)
        self.enterContext(patch("app_modules.mainwindow.QSettings", return_value=self.settings))
        self.enterContext(patch("app_modules.motion.QSettings", return_value=self.settings))
        self.enterContext(patch("app_modules.falllog.FALL_LOG_DIR", directory))
        self.enterContext(patch("app_modules.caregivers.FIXED_WEBHOOK_FILE", directory / "no-webhook.txt"))
        self.notifier = _Notifier(self.settings)
        alarm = SimpleNamespace(ringing=False)
        alarm.stop = Mock(side_effect=lambda: setattr(alarm, "ringing", False))
        self.enterContext(patch("app_modules.mainwindow.AlarmSound", return_value=alarm))
        self.enterContext(patch("app_modules.mainwindow.DiscordNotifier", return_value=self.notifier))
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.window.show()
        application.processEvents()

    def _start_stats(self):
        worker = _StatsWorker()
        self.window.worker = worker
        self.addCleanup(setattr, self.window, "worker", None)
        worker.stats_ready.connect(self.window.show_stats)
        self.window.set_state("monitoring")
        return worker

    def test_collapsible_cards_update_summaries_and_toggle_by_keyboard(self):
        window = self.window
        self.assertEqual(window.caregiver_card.summary.text(), "Discord · off")
        self.assertEqual(window.stats_card.summary.text(), "Monitoring off · 0 today")
        worker = self._start_stats()
        window._falls_today = 2
        worker.stats_ready.emit(29.8, 33.6, 238)
        window.refresh_stats()
        self.assertEqual(window.stats_card.summary.text(), "0 people · 29.8 fps · 2 today")
        for card in (window.caregiver_card, window.stats_card):
            self.assertTrue(card.body.isHidden())
            self.assertTrue(card.toggle.text().startswith("▸"))
            card.toggle.setFocus()
            QTest.keyClick(card.toggle, Qt.Key.Key_Space)
            self.assertFalse(card.body.isHidden())
            self.assertTrue(card.summary.isHidden())
            self.assertTrue(card.toggle.text().startswith("▾"))
            QTest.keyClick(card.toggle, Qt.Key.Key_Space)
            self.assertTrue(card.body.isHidden())
            self.assertFalse(card.summary.isHidden())

    def test_inline_silence_uses_existing_alarm_action(self):
        window = self.window
        window.fall_log.update(True, None, [2])
        window.fall_log.mark_alarm(30)
        window.alarm.ringing = True
        window.set_state("alarm")
        self.assertFalse(window.inline_silence_button.isHidden())
        self.assertEqual(window.alarm_ring.accessibleName(), "Local alarm ringing")
        QTest.mouseClick(window.inline_silence_button, Qt.MouseButton.LeftButton)
        window.alarm.stop.assert_called_once()
        self.assertIsNotNone(window.fall_log.current["alarm_silenced"])
        self.assertTrue(window.inline_silence_button.isHidden())
        self.assertEqual(window.alarm_ring.accessibleName(), "Local alarm armed at 30 seconds")

    def test_receipts_follow_send_and_outcomes(self):
        window = self.window
        self.notifier.active = True
        self.notifier.config["enabled"] = True
        with patch("app_modules.mainwindow.datetime") as clock:
            clock.now.return_value = datetime(2026, 11, 29, 14, 2)
            window._send_caregiver("fall", "Test", "Test", None, mention=False)
            self.notifier.send.assert_called_once()
            self.assertEqual(window.care_receipt.text(), "◐ Sending… 14:02")
            self.assertEqual(window.caregiver_card.summary.text(), "Discord on · ◐ Sending… 14:02")
            self.notifier.result.emit("fall", True, "Delivered")
            self.assertEqual(window.care_receipt.text(), "✓ Sent 14:02 (Fall)")
            self.assertEqual(window.care_receipt.palette().color(QPalette.ColorRole.WindowText), QColor(OK))
            self.assertEqual(window.caregiver_card.summary.text(), "Discord on · ✓ Sent 14:02")
            clock.now.return_value = datetime(2026, 11, 29, 14, 3)
            self.notifier.result.emit("alarm", False, "Discord did not answer in time")
            self.assertEqual(window.care_receipt.text(), "✕ Failed 14:03 — Not resent")
            self.assertEqual(window.care_receipt.palette().color(QPalette.ColorRole.WindowText), QColor(DANGER))
            self.assertEqual(window.care_receipt.toolTip(), "Discord did not answer in time")

    def test_caregiver_dialog_discloses_credentials_and_critical_alerts(self):
        dialog = CaregiverDialog(self.notifier, "test", self.window)
        self.addCleanup(dialog.close)
        self.assertIn(
            "Credentials are stored in plain text in this user's settings on this computer.",
            [label.text() for label in dialog.findChildren(QLabel)],
        )
        self.assertEqual(dialog.on_critical.text(),
                         "Critical alerts (no movement 15 s, collapse, hand near chest) — always on when alerts are enabled")
        self.assertTrue(dialog.on_critical.isChecked())
        self.assertFalse(dialog.on_critical.isEnabled())
        self.assertNotIn("on_critical", dialog.current_config())

    def test_diagnostics_reads_worker_stats_prunes_history_and_toggles_motion(self):
        window = self.window
        popup = window.diagnostics
        self.addCleanup(popup.hide)
        self.assertTrue(popup.windowFlags() & Qt.WindowType.Popup)
        self.assertEqual(popup.status.text(), "Monitoring off")
        with patch("app_modules.diagnostics.time.monotonic", return_value=100.0) as clock:
            worker = self._start_stats()
            self.assertEqual(popup.status.text(), "Waiting for stats…")
            worker.stats_ready.emit(18.2, 43.3, 146)
            clock.return_value = 101.0
            worker.stats_ready.emit(20.7, 41.6, 165)
            self.assertEqual(popup.fps.value.text(), "20.7")
            self.assertEqual(popup.model_time.value.text(), "41.6")
            self.assertEqual(popup.history.value.text(), "165")
            self.assertIn(f"{HISTORY_SECONDS:g} s history", [label.text() for label in popup.history.findChildren(QLabel)])
            QTest.mouseClick(window.diagnostics_button, Qt.MouseButton.LeftButton)
            self.assertTrue(popup.isVisible())
            image = popup.sparkline.grab().toImage()
            pixels = {image.pixel(x, y) for x in range(image.width()) for y in range(image.height())}
            self.assertIn(QColor(ACCENT).rgb(), pixels)
            self.assertEqual(popup.motion_toggle.text(), "Motion: Full")
            QTest.keyClick(popup.motion_toggle, Qt.Key.Key_Space)
            self.assertTrue(window.motion.reduced_motion)
            self.assertEqual(popup.motion_toggle.text(), "Motion: Reduced")
            self.assertTrue(self.settings.value("ui/reduced_motion", type=bool))

            with patch.object(QWidget, "setStyleSheet") as restyle:
                clock.return_value = 104.0
                window.tick()
                self.assertEqual(popup.status.text(), "")
                clock.return_value = 104.1
                window.tick()
                self.assertRegex(popup.status.text(), r"^No stats · last \d{2}:\d{2}:\d{2}$")
                restyle.assert_not_called()
            clock.return_value = 131.0
            worker.stats_ready.emit(18.0, 45.0, 144)
            self.assertEqual(popup.sparkline._samples, ((101.0, 20.7), (131.0, 18.0)))
            QTest.keyClick(popup.motion_toggle, Qt.Key.Key_Escape)
            self.assertFalse(popup.isVisible())
            QTest.mouseClick(window.diagnostics_button, Qt.MouseButton.LeftButton)
            QTest.mouseClick(popup, Qt.MouseButton.LeftButton, pos=QPoint(-2, -2))
            self.assertFalse(popup.isVisible())
            window.set_state("idle")
            self.assertEqual(popup.status.text(), "Monitoring off")
            self.assertEqual(popup.sparkline._samples, ())
