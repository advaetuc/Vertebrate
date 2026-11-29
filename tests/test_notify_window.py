"""Offscreen check that MainWindow follows the one-notification policy (Phase 5):
a confirmed fall sends nothing at confirmation; stopping the camera sends one."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from app_modules.caregivers import load_caregiver_config
from app_modules.common import apply_dark_theme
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
        self.active = True
        self.send = Mock(return_value=True)
        self.flush = Mock()


def _report(priority="urgent"):
    return {"status": "watching", "still_s": 0.0, "longest_still_s": 0.0, "since_fall_s": 0.5, "moved": False,
            "critical": False, "moved_after_critical": False, "down_s": 0.5, "fall_type": "sudden",
            "descent_s": 0.6, "borderline": False, "type_note": "", "type_final": False, "pattern": "unclear",
            "nearby": [], "with_them": [], "approaching": [], "helpers": [], "help_after_s": None,
            "ever_nearby": [], "no_response": False, "critical_basis": None, "posture_now": "lying",
            "priority": priority}


class NotifyWindowTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.settings = QSettings(str(directory / "ui.ini"), QSettings.Format.IniFormat)
        self.enterContext(patch("app_modules.mainwindow.QSettings", return_value=self.settings))
        self.enterContext(patch("app_modules.motion.QSettings", return_value=self.settings))
        self.enterContext(patch("app_modules.falllog.FALL_LOG_DIR", directory))
        self.enterContext(patch("app_modules.caregivers.FIXED_WEBHOOK_FILE", directory / "no-webhook.txt"))
        self.notifier = _Notifier(self.settings)
        alarm = SimpleNamespace(ringing=False, start=Mock())
        alarm.stop = Mock(side_effect=lambda: setattr(alarm, "ringing", False))
        self.enterContext(patch("app_modules.mainwindow.AlarmSound", return_value=alarm))
        self.enterContext(patch("app_modules.mainwindow.DiscordNotifier", return_value=self.notifier))
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.window.alarm_delay.setValue(30)

    def _frame(self, report):
        image = QImage(64, 48, QImage.Format.Format_RGB888)
        image.fill(0)
        self.window.show_frame(image, True, 5, 1, 1, [1], {1: report})

    def test_confirmation_sends_nothing_and_camera_stop_sends_one(self):
        for _ in range(10):
            self._frame(_report())
            self.window.check_alarm()
        self.assertIsNotNone(self.window.fall_log.current)
        self.notifier.send.assert_not_called()  # no message at confirmation
        self.window.camera_finished()
        self.assertEqual(self.notifier.send.call_count, 1)
        kind, embed, mention = self.notifier.send.call_args.args
        self.assertEqual(kind, "urgent")
        self.assertTrue(mention)
        self.assertTrue(embed["title"].endswith("Person #1"))
        outcome = next(field["value"] for field in embed["fields"] if field["name"] == "Outcome")
        self.assertEqual(outcome, "Monitoring stopped, outcome unknown")


if __name__ == "__main__":
    unittest.main()
