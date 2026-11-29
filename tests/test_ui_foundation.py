"""Tests for Case Desk presentation data and one-shot transitions."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QAbstractAnimation, QCoreApplication, QEvent, QObject, QSettings
from PySide6.QtWidgets import QApplication

from app_modules.common import GUI_PATTERN_LABEL, PRIORITY_META
from app_modules.fallanalysis import PATTERN_TEXT, PRIORITY_STYLE
from app_modules.motion import BASE, FAST, INSTANT, MotionController


class MotionControllerTest(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication(["vertebrate-tests", "-platform", "offscreen"])
        temp = self.enterContext(TemporaryDirectory())
        self.settings_path = str(Path(temp) / "vertebrate.ini")
        self.enterContext(patch("app_modules.motion.QSettings", side_effect=self.isolated_settings))
        self.motion = MotionController()
        self.parent = QObject()

    def isolated_settings(self, organization, application):
        self.assertEqual((organization, application), ("Vertebrate", "Vertebrate"))
        return QSettings(self.settings_path, QSettings.Format.IniFormat)

    def test_duration_and_persistence(self):
        self.assertFalse(self.motion.reduced_motion)
        self.assertEqual(self.motion.duration(BASE), BASE)
        changes = []
        self.motion.changed.connect(changes.append)

        self.motion.set_reduced_motion(True)
        self.motion.set_reduced_motion(True)
        self.assertEqual(self.motion.duration(BASE), INSTANT)
        saved = self.isolated_settings("Vertebrate", "Vertebrate")
        saved.sync()
        self.assertTrue(Path(self.settings_path).is_file())
        self.assertTrue(saved.value("ui/reduced_motion", False, type=bool))
        self.assertTrue(MotionController().reduced_motion)

        self.motion.set_reduced_motion(False)
        self.assertEqual(self.motion.duration(FAST), FAST)
        self.assertFalse(MotionController().reduced_motion)
        self.assertEqual(changes, [True, False])

    def test_reduced_motion_sets_final_value_immediately(self):
        values = []
        active = self.motion.animate_value(self.parent, 0, 10, BASE, values.append, key="fill")

        self.motion.set_reduced_motion(True)
        values.clear()
        result = self.motion.animate_value(self.parent, 0, 20, BASE, values.append, key="fill")

        self.assertIsNone(result)
        self.assertEqual(values, [20])
        self.assertEqual(active.state(), QAbstractAnimation.State.Stopped)

    def test_instant_replaces_the_default_transition_in_full_motion(self):
        values = []
        active = self.motion.animate_value(self.parent, 0, 10, BASE, values.append)
        values.clear()

        result = self.motion.animate_value(self.parent, 0, 20, INSTANT, values.append)

        self.assertIsNone(result)
        self.assertEqual(values, [20])
        self.assertEqual(active.state(), QAbstractAnimation.State.Stopped)

    def test_replacement_cancels_only_the_matching_transition(self):
        previous, current, unrelated = [], [], []
        other_parent = QObject()
        first = self.motion.animate_value(self.parent, 0, 10, BASE, previous.append, key="fill")
        other_key = self.motion.animate_value(self.parent, 0, 5, BASE, unrelated.append, key="opacity")
        other_widget = self.motion.animate_value(other_parent, 0, 5, BASE, unrelated.append, key="fill")
        first.setCurrentTime(BASE // 2)
        self.assertGreater(previous[-1], 0)
        self.assertLess(previous[-1], 10)
        previous.clear()

        second = self.motion.animate_value(self.parent, 0, 20, FAST, current.append, key="fill")
        self.assertEqual(first.state(), QAbstractAnimation.State.Stopped)
        self.assertEqual(other_key.state(), QAbstractAnimation.State.Running)
        self.assertEqual(other_widget.state(), QAbstractAnimation.State.Running)
        second.setCurrentTime(FAST)

        self.assertEqual(previous, [])
        self.assertEqual(current[-1], 20)
        self.assertEqual(second.state(), QAbstractAnimation.State.Stopped)
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertEqual(self.parent.children(), [other_key])


class GuiPresentationTest(unittest.TestCase):
    def test_priority_metadata_matches_analysis_keys_labels_and_colors(self):
        self.assertEqual(PRIORITY_META.keys(), PRIORITY_STYLE.keys())
        glyphs = set()
        for key, (_, label, _, color) in PRIORITY_STYLE.items():
            with self.subTest(priority=key):
                glyph, gui_label, _, gui_color = PRIORITY_META[key]
                glyphs.add(glyph)
                self.assertEqual((gui_label, gui_color), (label, color))
        self.assertEqual(len(glyphs), len(PRIORITY_STYLE))
        self.assertEqual([PRIORITY_META[key][2] for key in ("recovered", "check", "urgent", "critical")],
                         [0, 1, 2, 3])

    def test_pattern_labels_match_analysis_keys(self):
        self.assertEqual(GUI_PATTERN_LABEL.keys(), PATTERN_TEXT.keys())
