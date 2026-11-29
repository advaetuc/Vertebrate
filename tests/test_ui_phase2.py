"""Offscreen rendering and update tests for the Case Desk banner and reticle."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QAbstractAnimation, QObject, QSettings, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from app_modules.common import (
    ACCENT_2, AMBER, CAMERA_OFF_TEXT, CONSECUTIVE_FRAMES, DANGER, HONESTY_SUBTEXT,
    LOCAL_DEMO_FOOTER, OK, PRIORITY_META, apply_dark_theme, paint_watermark,
)
from app_modules.mainwindow import MainWindow
from app_modules.motion import BASE, FAST, MotionController
from app_modules.videoview import VideoView


def setUpModule():
    global application
    application = QApplication.instance() or QApplication(["vertebrate-tests", "-platform", "offscreen"])
    apply_dark_theme(application)


class _DisplayWorker(QObject):
    frame_ready = Signal(QImage, bool, int, int, int, list, object)

    def __init__(self):
        super().__init__()
        self.frame_consumed = Mock()


class BannerTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        settings = QSettings(str(directory / "test.ini"), QSettings.Format.IniFormat)
        settings.setValue("ui/reduced_motion", True)
        self.enterContext(patch("app_modules.mainwindow.QSettings", return_value=settings))
        self.enterContext(patch("app_modules.motion.QSettings", return_value=settings))
        self.enterContext(patch("app_modules.falllog.FALL_LOG_DIR", directory))
        self.enterContext(patch("app_modules.mainwindow.AlarmSound", return_value=SimpleNamespace(ringing=False)))
        notifier = Mock(active=False, config={"enabled": False})
        self.enterContext(patch("app_modules.mainwindow.DiscordNotifier", return_value=notifier))
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.window.resize(1000, 640)
        self.window.show()
        application.processEvents()

    def test_banner_reserves_the_same_space_in_every_state(self):
        window = self.window
        video = window.video.geometry()
        self.assertEqual(window.banner_title.text(), CAMERA_OFF_TEXT)
        self.assertTrue(any(LOCAL_DEMO_FOOTER in label.text() for label in window.findChildren(QLabel)))
        window.fall_log.update(True, None, [2])
        scenarios = [("idle", None), ("starting", None), ("monitoring", None), ("stopping", None),
                     *(("fall", priority) for priority in PRIORITY_META), ("alarm", None), ("error", None)]
        for state, priority in scenarios:
            with self.subTest(state=state, priority=priority):
                window.alarm.ringing = state == "alarm"
                error = "Model file <unavailable>." if state == "error" else None
                with patch.object(window.fall_log, "priority_now", return_value=priority or "urgent"):
                    window.set_state(state, error)
                    application.processEvents()
                self.assertTrue(window.banner.isVisible())
                self.assertEqual(window.banner.height(), 76)
                self.assertEqual(window.video.geometry(), video)
                self.assertEqual(window.silence_button.isVisible(), state == "alarm")
                self.assertEqual(window.banner_opacity.opacity(), 1.0)
                if state == "fall":
                    self.assertTrue(window.banner_title.text().startswith(PRIORITY_META[priority][1]))
                    self.assertIn(HONESTY_SUBTEXT, window.banner_detail.text())
                elif state == "alarm":
                    self.assertTrue(window.banner_title.text().startswith("LOCAL ALARM"))
                    self.assertIn(HONESTY_SUBTEXT, window.banner_detail.text())
                elif state == "error":
                    self.assertEqual(window.banner_detail.text(), error)

    def test_clock_refreshes_elapsed_and_countdown_without_stylesheets(self):
        window = self.window
        window.fall_log.update(True, None, [2])
        self.assertFalse(hasattr(window, "flash_timer"))
        self.assertFalse(hasattr(window, "flash_alert"))
        self.assertNotIn(450, [timer.interval() for timer in window.findChildren(QTimer)])
        self.assertEqual(window.clock_timer.interval(), 1000)

        with patch.object(window.fall_log, "ongoing_seconds", return_value=4) as elapsed:
            window.set_state("fall")
            self.assertIn("down 0:04", window.banner_title.text())
            self.assertIn("Alarm in 26 s", window.banner_detail.text())
            with patch.object(QWidget, "setStyleSheet") as restyle:
                elapsed.return_value = 5
                window.tick()
                restyle.assert_not_called()
            self.assertIn("down 0:05", window.banner_title.text())
            self.assertIn("Alarm in 25 s", window.banner_detail.text())

            window.alarm.ringing = True
            window.set_state("alarm")
            with patch.object(QWidget, "setStyleSheet") as restyle:
                elapsed.return_value = 61
                window.tick()
                restyle.assert_not_called()
            self.assertTrue(window.banner_title.text().endswith("down for 1:01"))

    def test_banner_fades_once_per_state_or_priority_change(self):
        window = self.window
        window.motion.set_reduced_motion(False)
        window.fall_log.update(True, None, [2])
        with patch.object(window.fall_log, "priority_now", return_value="check") as priority:
            window.set_state("fall")
            first = window.banner.findChild(QVariantAnimation)
            self.assertEqual(first.duration(), BASE)
            first.setCurrentTime(BASE // 2)
            self.assertGreater(window.banner_opacity.opacity(), .75)
            window.tick()
            self.assertEqual(window.banner.findChildren(QVariantAnimation), [first])

            priority.return_value = "critical"
            window.tick()
            self.assertEqual(first.state(), QAbstractAnimation.State.Stopped)
            replacement = next(animation for animation in window.banner.findChildren(QVariantAnimation)
                               if animation.state() == QAbstractAnimation.State.Running)
            replacement.setCurrentTime(BASE)
            self.assertEqual(window.banner_opacity.opacity(), 1.0)

    def test_frame_updates_possible_fall_and_priority_in_place(self):
        window = self.window
        worker = _DisplayWorker()
        window.worker = worker
        self.addCleanup(setattr, window, "worker", None)
        worker.frame_ready.connect(window.show_frame)
        frame = QImage(160, 90, QImage.Format.Format_RGB888)
        frame.fill(QColor("#FFFFFF"))

        worker.frame_ready.emit(frame.copy(), False, 1, 2, 1, [], {})
        self.assertEqual(window.banner_title.text(), "Possible fall · #2 · 1 of 5 frames")
        with patch.object(QWidget, "setStyleSheet") as restyle:
            worker.frame_ready.emit(frame.copy(), False, 3, 2, 1, [], {})
            restyle.assert_not_called()
        self.assertEqual(window.banner_title.text(), "Possible fall · #2 · 3 of 5 frames")
        self.assertEqual(window.video._reticle_progress, 3 / CONSECUTIVE_FRAMES)

        with patch.object(window.fall_log, "priority_now", return_value="check") as priority:
            worker.frame_ready.emit(frame.copy(), True, 5, 2, 1, [2], {})
            self.assertTrue(window.banner_title.text().startswith("CHECK"))
            priority.return_value = "urgent"
            with patch.object(QWidget, "setStyleSheet") as restyle:
                worker.frame_ready.emit(frame.copy(), True, 5, 2, 1, [2], {})
                restyle.assert_not_called()
        self.assertTrue(window.banner_title.text().startswith("URGENT"))
        self.assertEqual(window.video._reticle[-1], "urgent")
        self.assertEqual(worker.frame_consumed.call_count, 4)


class ReticleTest(unittest.TestCase):
    def test_grab_paints_distinct_reticle_states_and_streaks(self):
        view = VideoView()
        view.resize(480, 300)
        idle = view.grab().toImage()
        self.assertFalse(idle.isNull())

        view.set_reticle("starting", QColor(ACCENT_2))
        starting = view.grab().toImage()
        self.assertNotEqual(starting, idle)
        view.set_reticle("stopping", QColor(ACCENT_2))
        self.assertEqual(view.grab().toImage(), idle)

        frame = QPixmap(480, 300)
        frame.fill(QColor("#465566"))
        view.set_frame(frame)
        view.set_reticle("monitoring", QColor(OK))
        monitoring = view.grab().toImage()
        self.assertNotEqual(monitoring, starting)
        previous = monitoring
        for streak in range(1, CONSECUTIVE_FRAMES + 1):
            view.set_reticle("monitoring", QColor(OK), streak=streak)
            rendered = view.grab().toImage()
            self.assertFalse(rendered.isNull())
            self.assertNotEqual(rendered, previous)
            previous = rendered

        for priority, (_, _, _, tone) in PRIORITY_META.items():
            with self.subTest(priority=priority):
                view.set_reticle("fall", QColor(tone), priority=priority)
                rendered = view.grab().toImage()
                self.assertNotEqual(rendered, previous)
                y = round(2 * rendered.devicePixelRatio())
                self.assertEqual(rendered.pixelColor(rendered.width() // 2, y).name().upper(), tone)
                previous = rendered

        view.set_reticle("alarm", QColor(DANGER))
        alarm = view.grab().toImage()
        ratio = alarm.devicePixelRatio()
        self.assertEqual(alarm.pixelColor(alarm.width() // 2, round(2 * ratio)).name().upper(), DANGER)
        view.set_reticle("error", QColor(DANGER))
        error = view.grab().toImage()
        self.assertNotEqual(error, alarm)
        sample = range(round(80 * ratio), round(120 * ratio))
        self.assertIn(QColor(DANGER), [error.pixelColor(x, round(2 * ratio)) for x in sample])
        self.assertIn(QColor("#465566"), [error.pixelColor(x, round(3 * ratio)) for x in sample])

    def test_reticle_motion_runs_once_and_retargets_from_current_progress(self):
        view = VideoView()
        with TemporaryDirectory() as directory:
            settings = QSettings(str(Path(directory) / "test.ini"), QSettings.Format.IniFormat)
            with patch("app_modules.motion.QSettings", return_value=settings):
                motion = MotionController(view)
            view.set_reticle("starting", QColor(ACCENT_2), motion=motion)
            starting = view.findChild(QVariantAnimation)
            self.assertEqual(starting.duration(), BASE)
            starting.setCurrentTime(BASE // 2)
            self.assertGreater(view._reticle_progress, 0)
            view.set_reticle("starting", QColor(ACCENT_2), motion=motion)
            self.assertEqual(view.findChildren(QVariantAnimation), [starting])

            view.set_reticle("monitoring", QColor(OK), streak=1, motion=motion)
            active = next(animation for animation in view.findChildren(QVariantAnimation)
                          if animation.state() == QAbstractAnimation.State.Running)
            self.assertEqual(active.duration(), FAST)
            active.setCurrentTime(FAST // 2)
            progress = view._reticle_progress
            view.set_reticle("monitoring", QColor(OK), streak=4, motion=motion)
            active = next(animation for animation in view.findChildren(QVariantAnimation)
                          if animation.state() == QAbstractAnimation.State.Running)
            self.assertEqual(active.startValue(), progress)

            motion.set_reduced_motion(True)
            view.set_reticle("monitoring", QColor(OK), streak=5, motion=motion)
            self.assertEqual(view._reticle_progress, 1.0)
            self.assertEqual(active.state(), QAbstractAnimation.State.Stopped)


class WatermarkTest(unittest.TestCase):
    def test_scrim_darkens_bright_video_and_tints_only_the_stale_fix(self):
        bright = QImage(640, 360, QImage.Format.Format_RGB888)
        bright.fill(QColor("#FFFFFF"))
        lines = ["17.12345° N, 78.12345° E  ±8 m", "29 Nov 2026  12:00:00  ·  via GPS"]
        normal, stale = bright.copy(), bright.copy()
        paint_watermark(normal, lines)
        paint_watermark(stale, [lines[0] + "  (fix 2 min old)", lines[1]])

        for image in (normal, stale):
            self.assertEqual(image.pixelColor(0, 0), QColor("#FFFFFF"))
            self.assertLess(image.pixelColor(18, 340).lightness(), 60)
        normal_colors, stale_colors = [
            {image.pixel(x, y) for x in range(12, 310) for y in range(295, 348)} for image in (normal, stale)
        ]
        self.assertNotIn(QColor(AMBER).rgb(), normal_colors)
        self.assertIn(QColor(AMBER).rgb(), stale_colors)
        paint_watermark(bright, [])
        self.assertEqual(bright.pixelColor(18, 340), QColor("#FFFFFF"))
