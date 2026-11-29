"""Offscreen checks for Focus mode, keyboard actions and camera retry."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QRect, QSettings, QSize, Qt
from PySide6.QtGui import QScreen
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit

from app_modules.common import IS_MACOS, LOCAL_DEMO_FOOTER, PRIORITY_META, apply_dark_theme
from app_modules.falllogdialog import FallLogDialog
from app_modules.mainwindow import MainWindow


def setUpModule():
    global application
    application = QApplication.instance() or QApplication(["vertebrate-tests", "-platform", "offscreen"])
    apply_dark_theme(application)


class FinalUiTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        settings = QSettings(str(directory / "ui.ini"), QSettings.Format.IniFormat)
        settings.setValue("ui/reduced_motion", True)
        self.enterContext(patch("app_modules.mainwindow.QSettings", return_value=settings))
        self.enterContext(patch("app_modules.motion.QSettings", return_value=settings))
        self.enterContext(patch("app_modules.falllog.FALL_LOG_DIR", directory))
        self.screen = self.enterContext(patch.object(QScreen, "availableGeometry", return_value=QRect(0, 0, 1920, 1080)))
        notifier = Mock(active=False, config={"enabled": False})
        alarm = SimpleNamespace(ringing=False)
        alarm.stop = Mock(side_effect=lambda: setattr(alarm, "ringing", False))
        self.enterContext(patch("app_modules.mainwindow.AlarmSound", return_value=alarm))
        self.enterContext(patch("app_modules.mainwindow.DiscordNotifier", return_value=notifier))
        self.camera = self.enterContext(patch("app_modules.mainwindow.CameraThread")).return_value
        self.window = MainWindow()
        self.enterContext(patch.object(self.window.location, "start"))
        self.enterContext(patch.object(self.window.location, "stop"))
        self.addCleanup(self._close_window)
        self.window.resize(1280, 720)
        self.window.show()
        self.window.activateWindow()
        application.processEvents()

    def _close_window(self):
        if self.window.log_dialog is not None:
            self.window.log_dialog.close()
        self.window.diagnostics.hide()
        self.window.worker = None
        self.window.close()
        self.window.deleteLater()

    def _key(self, key, modifiers=Qt.KeyboardModifier.NoModifier):
        QTest.keyClick(application.focusWidget() or self.window, key, modifiers)
        application.processEvents()

    def test_focus_toggle_expands_video_and_f_respects_text_and_spin_inputs(self):
        window = self.window
        video_width = window.video.width()
        QTest.mouseClick(window.focus_button, Qt.MouseButton.LeftButton)
        application.processEvents()
        self.assertTrue(window.focus_rail.isVisible())
        self.assertFalse(window.sidebar.isVisible())
        self.assertEqual(window.focus_rail.width(), 56)
        self.assertGreater(window.video.width(), video_width)
        self.assertEqual(window.banner.height(), 76)
        self.assertTrue(any(LOCAL_DEMO_FOOTER in label.text() and label.isVisible()
                            for label in window.findChildren(QLabel)))

        QTest.mouseClick(window.focus_rail.expand_button, Qt.MouseButton.LeftButton)
        self.assertTrue(window.sidebar.isVisible())
        self._key(Qt.Key.Key_F)
        self.assertTrue(window.focus_rail.isVisible())
        self._key(Qt.Key.Key_F)
        self.assertTrue(window.sidebar.isVisible())

        window.alarm_delay.setFocus()
        self.assertIs(application.focusWidget(), window.alarm_delay)
        self._key(Qt.Key.Key_F)
        self.assertTrue(window.sidebar.isVisible())
        field = QLineEdit(window)
        field.show()
        field.setFocus()
        self._key(Qt.Key.Key_F)
        self.assertEqual(field.text(), "f")
        self.assertTrue(window.sidebar.isVisible())
        field.hide()

    def test_sizes_and_automatic_rail_preserve_manual_choice(self):
        window = self.window
        self.assertEqual(window.minimumSize(), QSize(960, 600))
        footer = next(label for label in window.findChildren(QLabel) if LOCAL_DEMO_FOOTER in label.text())
        for width, height in ((960, 600), (1280, 720), (1920, 1080)):
            with self.subTest(width=width, height=height):
                window.resize(width, height)
                application.processEvents()
                self.assertEqual(window.size(), QSize(width, height))
                self.assertTrue(window.sidebar.isVisible())
                self.assertGreaterEqual(window.video.height(), 260)
                self.assertGreaterEqual(window.video.width(), 448)
                self.assertGreaterEqual(footer.y(), window.log_button.mapTo(window.centralWidget(),
                                                                             window.log_button.rect().bottomLeft()).y())
                self.assertLess(footer.geometry().bottom(), window.centralWidget().height())

        self.screen.return_value = QRect(0, 0, 900, 720)
        window._fit_to_screen()
        application.processEvents()
        self.assertEqual(window.width(), 900)
        self.assertTrue(window.focus_rail.isVisible())
        self.assertFalse(window.focus_button.isEnabled())
        self.assertFalse(window.focus_rail.grab().isNull())

        self.screen.return_value = QRect(0, 0, 1920, 1080)
        window._fit_to_screen()
        self.assertTrue(window.sidebar.isVisible())
        window.focus_button.click()
        for width in (900, 1920):
            self.screen.return_value = QRect(0, 0, width, 1080)
            window._fit_to_screen()
            self.assertTrue(window.focus_rail.isVisible())
        self.assertTrue(window.focus_button.isChecked())
        self.assertTrue(window.focus_rail.expand_button.isEnabled())

    def test_ctrl_return_and_rail_camera_button_use_existing_actions(self):
        window = self.window
        window.focus_button.click()
        window.start_button.setEnabled(False)
        self._key(Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
        self.camera.start.assert_not_called()
        window.start_button.setEnabled(True)
        self._key(Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
        self.camera.start.assert_called_once()
        self.assertEqual(window.focus_rail.camera_button.accessibleName(), "Stop")
        window.focus_rail.camera_button.click()
        self.camera.requestInterruption.assert_called_once()
        self.assertFalse(window.focus_rail.camera_button.isEnabled())
        self._key(Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
        self.camera.requestInterruption.assert_called_once()

    def test_ctrl_l_opens_fall_log_and_escape_dismisses_diagnostics(self):
        window = self.window
        self.assertIsNone(window.log_dialog)
        self._key(Qt.Key.Key_L, Qt.KeyboardModifier.ControlModifier)
        self.assertIsInstance(window.log_dialog, FallLogDialog)
        self.assertTrue(window.log_dialog.isVisible())
        window.log_dialog.close()
        if IS_MACOS:
            window.activateWindow()
            application.processEvents()
            self._key(Qt.Key.Key_L, Qt.KeyboardModifier.MetaModifier)
            self.assertTrue(window.log_dialog.isVisible())
            window.log_dialog.close()
        window.diagnostics_button.click()
        self.assertTrue(window.diagnostics.isVisible())
        QTest.keyClick(window.diagnostics.motion_toggle, Qt.Key.Key_Escape)
        self.assertFalse(window.diagnostics.isVisible())

    def test_rail_reports_priority_count_countdown_and_ctrl_m_silences_only_when_ringing(self):
        window = self.window
        window.focus_button.click()
        window.fall_log.update(True, None, [2, 3])
        event = window.fall_log.current
        event["priority_now"] = {2: "critical", 3: "recovered"}
        window._aftermath = {3: {"status": "recovered", "priority": "recovered"}}
        with patch.object(window.fall_log, "ongoing_seconds", return_value=14):
            window.set_state("fall")
        rail = window.focus_rail
        self.assertEqual(rail.badge.text(), f"{PRIORITY_META['critical'][0]}\n1")
        self.assertEqual(rail.alarm_ring.accessibleName(), "Local alarm in 16 seconds")
        self.assertTrue(rail.silence_button.isHidden())
        self._key(Qt.Key.Key_M, Qt.KeyboardModifier.ControlModifier)
        window.alarm.stop.assert_not_called()

        window.fall_log.mark_alarm(30)
        window.alarm.ringing = True
        window.set_state("alarm")
        self.assertFalse(rail.silence_button.isHidden())
        self.assertEqual(rail.alarm_ring.accessibleName(), "Local alarm ringing")
        self._key(Qt.Key.Key_M, Qt.KeyboardModifier.ControlModifier)
        window.alarm.stop.assert_called_once()
        self.assertIsNotNone(event["alarm_silenced"])
        self.assertTrue(rail.silence_button.isHidden())
        self.assertEqual(rail.alarm_ring.accessibleName(), "Local alarm armed at 30 seconds")

    def test_retry_waits_for_worker_cleanup_and_starts_camera(self):
        window = self.window
        self.assertTrue(window.retry_button.isHidden())
        window.worker = self.camera
        window.start_button.setEnabled(False)
        window.show_error("Model file not found.")
        self.assertFalse(window.retry_button.isHidden())
        self.assertFalse(window.retry_button.isEnabled())
        self.assertTrue(window.silence_button.isHidden())
        window.retry_button.click()
        self.camera.start.assert_not_called()
        window.camera_finished()
        self.assertTrue(window.retry_button.isEnabled())
        window.retry_button.click()
        self.camera.start.assert_called_once()
        self.assertEqual(window._state, "starting")
        self.assertTrue(window.retry_button.isHidden())

    def test_primary_controls_have_accessible_names_and_video_skips_tab(self):
        window = self.window
        self.assertEqual(window.video.focusPolicy(), Qt.FocusPolicy.NoFocus)
        for widget in (window.start_button, window.stop_button, window.silence_button, window.retry_button,
                       window.log_button, window.focus_button, window.diagnostics_button, window.case_panel,
                       window.focus_rail, window.focus_rail.expand_button, window.focus_rail.camera_button,
                       window.focus_rail.silence_button, window.focus_rail.log_button):
            self.assertTrue(widget.accessibleName(), type(widget).__name__)
