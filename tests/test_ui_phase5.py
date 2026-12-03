"""Offscreen checks for the Case Desk history, event details and recovery actions."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app_modules.common import LOG_FIELDS, PRIORITY_META, STYLESHEET, apply_dark_theme
from app_modules.falllog import FallLog
from app_modules.falllogdialog import FallLogDialog


def setUpModule():
    global application
    application = QApplication.instance() or QApplication(["vertebrate-tests", "-platform", "offscreen"])
    apply_dark_theme(application)


def _row(priority: str, **changes) -> dict:
    return {
        "device": "test-device", "fall_detected_at": "2026-11-29 14:02:03",
        "ended_at": "2026-11-29 14:02:24", "utc_offset": "+05:30", "duration": "21 s",
        "duration_seconds": "21.0", "latitude": "17.123450", "longitude": "78.123450",
        "accuracy_m": "8", "location_source": "GPS", "ended_by": "Posture cleared",
        "alarm_after_seconds": "15", "alarm_rang_at": "2026-11-29 14:02:18",
        "alarm_silenced_at": "2026-11-29 14:02:21", "person_ids": "2;5",
        "after_fall": "No movement for 15 s", "longest_still_seconds": "15",
        "no_movement_alert_at": "2026-11-29 14:02:19", "people_nearby": "3;4",
        "helped_by": "3", "help_after_seconds": "7", "fall_type": "sudden",
        "descent_seconds": "0.6", "priority": priority, "fall_pattern": "trip",
        "pattern_signs": "Hands reached the floor first.",
        **changes,
    }


class FallLogDeskTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("app_modules.falllog.FALL_LOG_DIR", self.directory))
        self.log = FallLog("test-device")

    def _write(self, *rows: dict) -> None:
        with self.log.path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def _open(self) -> FallLogDialog:
        dialog = FallLogDialog(self.log)
        self.addCleanup(dialog.close)
        dialog.setStyleSheet(STYLESHEET)
        dialog.show()
        application.processEvents()
        return dialog

    def test_priority_filters_and_empty_message_leave_csv_intact(self):
        rows = [_row(priority, ended_by="Got up" if priority == "urgent" else "Posture cleared")
                for priority in PRIORITY_META]
        self._write(*rows)
        before = self.log.path.read_bytes()
        dialog = self._open()
        for priority, count in ((None, 4), ("critical", 1), ("urgent", 1), ("check", 1),
                                ("recovered", 2), (None, 4)):
            with self.subTest(priority=priority):
                chip = dialog.filter_buttons[priority]
                chip.setFocus()
                QTest.keyClick(chip, Qt.Key.Key_Space)
                self.assertTrue(chip.isChecked())
                self.assertEqual(dialog.table.rowCount(), count)
        self.assertEqual(self.log.path.read_bytes(), before)

        self._write(_row("urgent"))
        before = self.log.path.read_bytes()
        dialog.refresh()
        dialog.filter_buttons["critical"].click()
        self.assertEqual(dialog.table.rowCount(), 0)
        self.assertTrue(dialog.empty.isVisible())
        self.assertEqual(dialog.empty.text(), "No events match this priority filter.")
        self.assertEqual(self.log.path.read_bytes(), before)

    def test_priority_chips_render_at_narrow_width_without_pattern_column(self):
        self._write(*[_row(priority, fall_pattern=pattern) for priority, pattern
                      in zip(PRIORITY_META, ("controlled", "slip", "chest", ""))])
        dialog = self._open()
        dialog.resize(680, 560)
        application.processEvents()
        for index, row in enumerate(self.log.rows()):
            glyph, word, _, tone = PRIORITY_META[row["priority"]]
            item = dialog.table.item(index, dialog.PRIORITY_COLUMN)
            self.assertEqual(item.text(), f"{glyph} {word}")
            self.assertEqual(item.foreground().color(), QColor(tone))
        self.assertFalse(dialog.table.grab().isNull())
        self.assertNotIn("Pattern", dialog.COLUMNS)
        self.assertEqual(dialog.table.columnCount(), len(dialog.COLUMNS))
        self.assertGreater(dialog.table.horizontalScrollBar().maximum(), 0)

    def test_details_and_selection_survive_live_ticks_and_insertions(self):
        saved = _row("critical")
        self._write(saved)
        dialog = self._open()
        self.assertTrue(dialog.detail_prompt.isVisible())
        dialog.filter_buttons["critical"].click()
        dialog.table.selectRow(0)
        fields = {title: label.text() for title, label in dialog.detail_fields.items()}
        self.assertIn("Start  2026-11-29 14:02:03", fields["Event"])
        self.assertIn("End  2026-11-29 14:02:24", fields["Event"])
        self.assertIn("UTC offset  +05:30", fields["Event"])
        self.assertIn("People  #2, #5", fields["Event"])
        self.assertIn("17.123450, 78.123450", fields["Location"])
        self.assertIn("Accuracy  8 m", fields["Location"])
        self.assertIn("Source  GPS", fields["Location"])
        self.assertIn("Delay  15 s", fields["Local alarm"])
        self.assertIn("Rang  2026-11-29 14:02:18", fields["Local alarm"])
        self.assertIn("Silenced  2026-11-29 14:02:21", fields["Local alarm"])
        self.assertIn("Longest still  15 s", fields["After the fall"])
        self.assertIn("No-movement alert  2026-11-29 14:02:19", fields["After the fall"])
        self.assertIn("Helped by  #3", fields["Help"])
        self.assertEqual(fields["Pattern signs"], "Hands reached the floor first.")
        self.assertFalse(dialog.detail_prompt.isVisible())
        application.processEvents()
        event_details = dialog.detail_fields["Event"]
        self.assertGreaterEqual(event_details.height(), event_details.fontMetrics().lineSpacing() * 3)
        self.assertLess(event_details.geometry().bottom(), dialog.detail_fields["After the fall"].geometry().top())

        self.log.update(True, None, [6])
        dialog.refresh()
        self.assertEqual(dialog.table.rowCount(), 2)
        self.assertTrue(dialog.table.item(0, 0).text().startswith("● LIVE"))
        self.assertEqual(dialog.table.selectionModel().selectedRows()[0].row(), 1)
        selected_item = dialog.table.item(1, 0)
        duration_column = dialog.COLUMNS.index("Duration")
        live_duration = dialog.table.item(0, duration_column)
        with patch.object(self.log, "ongoing_seconds", return_value=8), patch.object(
                self.log, "rows", wraps=self.log.rows) as read:
            dialog._tick()
            read.assert_not_called()
        self.assertTrue(dialog.filter_buttons["critical"].isChecked())
        self.assertIs(dialog.table.item(1, 0), selected_item)
        self.assertEqual(dialog.table.selectionModel().selectedRows()[0].row(), 1)
        self.assertIs(dialog.table.item(0, duration_column), live_duration)
        self.assertEqual(live_duration.text(), "8 s")
        self.assertEqual(dialog.detail_fields["Event"].text(), fields["Event"])

        dialog.table.selectRow(0)
        self.log.mark_alarm(15)
        dialog._tick()
        self.assertEqual(dialog.table.selectionModel().selectedRows()[0].row(), 0)
        self.assertIn("People  #6", dialog.detail_fields["Event"].text())
        self.assertIn("Delay  15 s", dialog.detail_fields["Local alarm"].text())
        dialog.filter_buttons["recovered"].click()
        self.assertEqual(dialog.table.rowCount(), 1)
        self.assertTrue(dialog.empty.isVisible())
        self.assertEqual(dialog.empty.text(), "No events match this priority filter.")
        self.assertEqual(dialog.table.selectionModel().selectedRows()[0].row(), 0)

    def test_empty_state_and_retry_after_a_read_error(self):
        dialog = self._open()
        self.assertFalse(dialog.table.isVisible())
        self.assertTrue(dialog.empty.isVisible())
        self.assertEqual(dialog.empty.text(),
                         "No events logged on this device yet. Events appear here after a confirmed fall-like posture.")
        dialog.filter_buttons["critical"].click()
        self.assertTrue(dialog.empty.text().startswith("No events logged on this device yet."))
        dialog.filter_buttons[None].click()
        self.log.path.mkdir()
        dialog.refresh()
        self.assertTrue(dialog.error_bar.isVisible())
        self.assertTrue(dialog.retry_button.isVisible())
        self.assertIn("Could not read the fall log:", dialog.error_text.text())
        self.log.path.rmdir()
        self.log.path.write_bytes(b"\xff")
        dialog.retry_button.click()
        self.assertTrue(dialog.error_bar.isVisible())
        self._write(_row("check"))
        dialog.retry_button.click()
        self.assertIsNone(self.log.last_error)
        self.assertFalse(dialog.error_bar.isVisible())
        self.assertEqual(dialog.table.rowCount(), 1)

    def test_clear_keeps_backup_and_live_row_and_emits_signal(self):
        self._write(_row("check"))
        original = self.log.path.read_bytes()
        self.log.update(True, None, [6])
        dialog = self._open()
        cleared = QSignalSpy(dialog.cleared)
        with patch.object(dialog, "_confirm_clear", return_value=True) as confirm:
            dialog.clear_button.click()
        confirm.assert_called_once_with(1)
        self.assertEqual(cleared.count(), 1)
        backups = list((self.directory / "cleared").glob("test-device-cleared-*.csv"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), original)
        self.assertEqual(self.log.rows(), [])
        self.assertIsNotNone(self.log.current)
        self.assertEqual(dialog.table.rowCount(), 1)
        self.assertTrue(dialog.table.item(0, 0).text().startswith("● LIVE"))
        self.assertFalse(dialog.clear_button.isEnabled())

    def test_clear_confirmation_defaults_to_cancel_and_escape_keeps_log(self):
        self._write(_row("check"))
        dialog = self._open()
        cleared = QSignalSpy(dialog.cleared)
        defaults = []

        def press_escape():
            box = dialog.findChild(QMessageBox)
            defaults.append((box.standardButton(box.defaultButton()), box.standardButton(box.escapeButton())))
            QTest.keyClick(box, Qt.Key.Key_Escape)

        QTimer.singleShot(0, press_escape)
        dialog.clear_button.click()
        self.assertEqual(defaults, [(QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)])
        self.assertEqual(cleared.count(), 0)
        self.assertEqual(len(self.log.rows()), 1)
