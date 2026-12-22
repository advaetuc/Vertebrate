"""Offscreen checks for the demo identity card, header chip, profile dialog and
Cases names (real PySide6; fake face models; isolated settings and storage)."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from datetime import timedelta

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QMessageBox

from app_modules.casepanel import CasePanel
from app_modules.common import apply_dark_theme
from app_modules.caregivers import load_caregiver_config
from app_modules.identity import IdentityResult, ProfileStore
from app_modules import identity
from app_modules.identitydialog import PRIVACY_TEXT, AddProfileDialog, IdentityDialog, TopUpDialog
from app_modules.mainwindow import MainWindow


def setUpModule():
    global application
    application = QApplication.instance() or QApplication(["vertebrate-tests", "-platform", "offscreen"])
    apply_dark_theme(application)


def unit(seed):
    v = np.random.default_rng(seed).normal(size=128).astype(np.float32)
    return v / np.linalg.norm(v)


def like(base, seed):
    """A different photo of the same person: very close to `base`."""
    v = base + 0.15 * unit(1000 + seed)
    return v / np.linalg.norm(v)


class _Models:
    """Every photo holds one large, clear face. Descriptors: the given list in
    order, else new photos of the same person (close to unit(1))."""
    def __init__(self, vectors=None):
        self.calls = 0
        self.vectors = list(vectors or [])

    def detect(self, image):
        return np.array([[10, 10, 150, 180] + [0] * 10 + [0.97]], dtype=np.float32)

    def embed(self, image, row):
        self.calls += 1
        return self.vectors.pop(0) if self.vectors else like(unit(1), self.calls)


class _Notifier(QObject):
    result = Signal(str, bool, str)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.config = load_caregiver_config(settings)
        self.active = False
        self.send = Mock(return_value=True)
        self.flush = Mock()


class _Worker(QObject):
    identity_ready = Signal(object)


class _FallWorker(QObject):
    """Stands in for CameraThread: identity results and display frames."""
    identity_ready = Signal(object)
    frame_ready = Signal(QImage, bool, int, int, int, list, object)

    def __init__(self):
        super().__init__()
        self.frame_consumed = Mock()


def _report(**changes):
    report = {"status": "watching", "still_s": 0.0, "longest_still_s": 0.0, "since_fall_s": 0.5, "moved": False,
              "critical": False, "moved_after_critical": False, "down_s": 0.5, "fall_type": "sudden",
              "descent_s": 0.6, "borderline": False, "type_note": "", "type_final": False, "pattern": "unclear",
              "nearby": [], "with_them": [], "approaching": [], "helpers": [], "help_after_s": None,
              "ever_nearby": [], "no_response": False, "critical_basis": None, "posture_now": "lying",
              "priority": "urgent"}
    report.update(changes)
    return report


class _WindowTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        self.identity_dir = directory / "identity"
        self.settings = QSettings(str(directory / "ui.ini"), QSettings.Format.IniFormat)
        self.enterContext(patch("app_modules.mainwindow.QSettings", return_value=self.settings))
        self.enterContext(patch("app_modules.motion.QSettings", return_value=self.settings))
        self.enterContext(patch("app_modules.falllog.FALL_LOG_DIR", directory))
        self.enterContext(patch("app_modules.caregivers.FIXED_WEBHOOK_FILE", directory / "no-webhook.txt"))
        self.enterContext(patch("app_modules.identity.IDENTITY_DIR", self.identity_dir))
        self.enterContext(patch("app_modules.identitydialog.read_image",
                                return_value=np.zeros((300, 300, 3), np.uint8)))
        self.alarm = SimpleNamespace(ringing=False, start=Mock(), stop=Mock())
        self.enterContext(patch("app_modules.mainwindow.AlarmSound", return_value=self.alarm))
        self.enterContext(patch("app_modules.mainwindow.DiscordNotifier",
                                side_effect=lambda settings, parent: _Notifier(settings)))
        self.window = MainWindow()
        self.addCleanup(self.window.close)


class IdentityUiTest(_WindowTest):
    def test_card_and_chip_follow_the_switch_and_it_is_remembered(self):
        window = self.window
        self.assertFalse(window.identity_toggle.isChecked())
        self.assertTrue(window.identity_chip.isHidden())
        self.assertIn("off", window.identity_card.summary.text())
        window.identity_toggle.setChecked(True)
        self.assertFalse(window.identity_chip.isHidden())
        self.assertTrue(window.identity_control.snapshot()[0])
        self.assertIn(str(self.settings.value("identity/enabled")).lower(), ("true", "1"))
        window.identity_toggle.setChecked(False)
        self.assertFalse(window.identity_control.snapshot()[0])
        self.assertTrue(window.identity_chip.isHidden())

    def test_enrol_with_consent_then_delete(self):
        store = self.window.identity_store
        dialog = AddProfileDialog(store, _Models)
        save = dialog.buttons.button(QDialogButtonBox.StandardButton.Save)
        dialog.name_edit.setText("Participant A")
        dialog.add_photos(["a.jpg", "b.jpg", "c.jpg"])
        self.assertEqual(len(dialog.descriptors), 3)
        self.assertFalse(save.isEnabled(), "saving needs the participant's consent")
        dialog.consent.setChecked(True)
        self.assertTrue(save.isEnabled())
        dialog.accept()
        self.assertEqual([p.display_label for p in store.profiles], ["Participant A"])
        self.assertTrue((self.identity_dir / "profiles.json").is_file())
        self.assertEqual([p.name for p in self.identity_dir.iterdir()], ["profiles.json"])  # no photos copied

        manager = IdentityDialog(store, _Models)
        changed = Mock()
        manager.profiles_changed.connect(changed)
        manager.profiles_changed.connect(self.window._identity_profiles_changed)
        self.assertEqual(manager.list.count(), 1)
        self.assertEqual(len(self.window.identity_control.snapshot()[1]), 0)  # not pushed yet
        manager.profiles_changed.emit()
        self.assertEqual(len(self.window.identity_control.snapshot()[1]), 1)
        manager.list.setCurrentRow(0)
        with patch.object(IdentityDialog, "_confirm", return_value=True):
            manager.delete_all()
        self.assertFalse(self.identity_dir.exists())
        self.assertEqual(self.window.identity_control.snapshot()[1], ())
        self.assertTrue(changed.called)

    def test_a_photo_too_like_another_profile_is_refused(self):
        store = ProfileStore(self.identity_dir)
        models = _Models()
        store.add("Alex", [unit(1)])
        dialog = AddProfileDialog(store, lambda: models)
        dialog.add_photos(["same-person.jpg"])  # the fake embeds unit(1) first: Alex again
        self.assertEqual(dialog.descriptors, [])
        self.assertIn("too similar to Alex", dialog.results.item(0).text())

    def test_labels_from_the_camera_reach_the_cases_list_only_when_on(self):
        window = self.window
        worker = _Worker()
        window.worker = worker
        worker.identity_ready.connect(window.show_identity)
        window.identity_toggle.setChecked(True)
        worker.identity_ready.emit(IdentityResult({2: "Alex"}, {"enabled": True, "state": "ready", "ms": 12.0,
                                                                "backend": "fake", "profiles": 1}))
        self.assertEqual(window._identity_labels, {2: "Alex"})
        self.assertIn("12 ms", window.diagnostics.identity.text())
        window.identity_toggle.setChecked(False)
        self.assertEqual(window._identity_labels, {})
        window.worker = None

    def test_case_rows_show_a_matched_name_but_not_unknown(self):
        panel = CasePanel()
        report = {"priority": "urgent", "status": "watching", "down_s": 4, "still_s": 2, "longest_still_s": 2}
        current = {"people": {2, 3}}
        panel.update_cases(state="fall", reports={2: report, 3: dict(report)}, current=current, priority="urgent",
                           last_finished=None, streak=0, leader_id=0, names={2: "Alex", 3: "Unknown"})
        self.assertEqual(panel._rows[2].name.text(), "· Alex")
        self.assertTrue(panel._rows[3].name.isHidden())
        panel.update_cases(state="fall", reports={2: report}, current=current, priority="urgent",
                           last_finished=None, streak=0, leader_id=0)
        self.assertTrue(panel._rows[2].name.isHidden())


    def test_a_mismatched_photo_in_the_batch_is_refused(self):
        store = ProfileStore(self.identity_dir)
        models = _Models([like(unit(1), 1), unit(2), like(unit(1), 3)])
        dialog = AddProfileDialog(store, lambda: models)
        dialog.add_photos(["a.jpg", "someone-else.jpg", "c.jpg"])
        self.assertEqual(len(dialog.descriptors), 2)
        self.assertIn("does not look like", dialog.results.item(1).text())

    def test_a_photo_like_a_disabled_profile_is_refused(self):
        store = ProfileStore(self.identity_dir)
        alex = store.add("Alex", [unit(1)])
        store.set_enabled(alex.profile_id, False)
        dialog = AddProfileDialog(store, _Models)
        dialog.add_photos(["alex-again.jpg"])
        self.assertEqual(dialog.descriptors, [])
        self.assertIn("too similar to Alex", dialog.results.item(0).text())

    def test_capture_is_disabled_while_monitoring(self):
        store = ProfileStore(self.identity_dir)
        store.add("Alex", [unit(1)])
        busy = IdentityDialog(store, _Models, monitoring=lambda: True)
        busy.list.setCurrentRow(0)
        self.assertFalse(busy.capture_button.isEnabled())
        self.assertIn("Stop monitoring", busy.capture_button.toolTip())
        idle = IdentityDialog(store, _Models, monitoring=lambda: False)
        idle.list.setCurrentRow(0)
        self.assertTrue(idle.capture_button.isEnabled())
        self.window.worker = object()  # the window passes its own monitoring state
        self.window.open_identities()
        self.window.identity_dialog.list.setCurrentRow(0)
        self.assertFalse(self.window.identity_dialog.capture_button.isEnabled())
        self.window.identity_dialog.close()
        self.window.worker = None

    def test_camera_top_up_collects_good_views_and_always_releases_the_camera(self):
        store = ProfileStore(self.identity_dir)
        alex = store.add("Alex", [unit(1), like(unit(1), 50)])
        bea = store.add("Bea", [unit(2)])
        store.set_enabled(bea.profile_id, False)  # disabled profiles are still cross-checked
        codes = [1, 2, 3, 4, 5, 0] + [1] * 12
        source = _Camera(codes)
        clock = iter(range(1000))
        dialog = TopUpDialog(store, alex.profile_id, _CodeModels, lambda: source, clock=lambda: float(next(clock)))
        dialog.start()
        for _ in range(len(codes) + 2):
            if not dialog.running:
                break
            dialog._tick()
        self.assertFalse(dialog.running)
        self.assertTrue(source.released)
        self.assertEqual(len(dialog.views), identity.TOPUP_VIEWS)
        self.assertEqual(dialog.skipped, 5)  # two faces, blurred, unlike Alex, like Bea, no face
        dialog.accept()
        self.assertEqual(store.get(alex.profile_id).embeddings.shape[0], 2 + identity.TOPUP_VIEWS)

    def test_cancelling_a_top_up_releases_the_camera_and_saves_nothing(self):
        store = ProfileStore(self.identity_dir)
        alex = store.add("Alex", [unit(1)])
        source = _Camera([1] * 20)
        clock = iter(range(1000))
        dialog = TopUpDialog(store, alex.profile_id, _CodeModels, lambda: source, clock=lambda: float(next(clock)))
        dialog.start()
        dialog._tick()
        dialog.reject()
        self.assertTrue(source.released)
        self.assertEqual(store.get(alex.profile_id).embeddings.shape[0], 1)


class ResidentSharingTest(_WindowTest):
    """Phase 5: names bound to a person-fall; shared only with both switches on."""

    def _start(self, identity_on=True, share=False):
        window = self.window
        window.identity_toggle.setChecked(identity_on)
        with patch.object(MainWindow, "_confirm_share_alerts", return_value=True):
            window.identity_share_toggle.setChecked(share)
        worker = _FallWorker()
        window.worker = worker
        worker.identity_ready.connect(window.show_identity)
        worker.frame_ready.connect(window.show_frame)
        return worker

    @staticmethod
    def _ids(worker, labels, ages=None):
        states = {tid: "Unknown" if name == "Unknown" else "Confirmed" for tid, name in labels.items()}
        worker.identity_ready.emit(IdentityResult(labels, {"enabled": True, "state": "ready", "ms": 5.0,
                                                           "backend": "fake", "profiles": 2}, states, ages or {}))

    @staticmethod
    def _frame(worker, reports):
        image = QImage(64, 48, QImage.Format.Format_RGB888)
        image.fill(0)
        ids = sorted(reports)
        worker.frame_ready.emit(image, True, 5, ids[0], len(ids), ids, reports)

    def _stop(self):
        """Stop the camera: the one Discord message goes out and the log row is written."""
        self.window.camera_finished()
        self.assertEqual(self.window._fall_identities, {}, "bound names end with the fall event")
        kind, embed, ping = self.window.notifier.send.call_args.args
        return embed, self.window.fall_log.rows()[0]

    def test_share_switch_is_off_by_default_and_asks_before_turning_on(self):
        self.enterContext(patch("app_modules.mainwindow.models_missing", return_value=False))
        window = self.window
        share = window.identity_share_toggle
        self.assertFalse(share.isChecked())
        self.assertIsNone(self.settings.value("identity/share_in_alerts"))
        self.assertFalse(share.isEnabled(), "needs identity on first")
        window.identity_toggle.setChecked(True)
        self.assertTrue(share.isEnabled())
        self.assertNotIn("Discord", window.identity_chip.toolTip())
        self.assertIn("only in this window", window.identity_detail.text())
        with patch.object(MainWindow, "_confirm_share_alerts", return_value=False) as ask:
            share.setChecked(True)
        ask.assert_called_once()
        self.assertFalse(share.isChecked())
        self.assertNotIn(str(self.settings.value("identity/share_in_alerts")).lower(), ("true", "1"))
        with patch.object(MainWindow, "_confirm_share_alerts", return_value=True):
            share.setChecked(True)
        self.assertTrue(share.isChecked())
        self.assertIn(str(self.settings.value("identity/share_in_alerts")).lower(), ("true", "1"))
        self.assertIn("Discord", window.identity_chip.toolTip())
        self.assertIn("fall log and Discord", window.identity_detail.text())
        with patch.object(MainWindow, "_confirm_share_alerts") as ask:
            share.setChecked(False)
        ask.assert_not_called()
        self.assertNotIn("Discord", window.identity_chip.toolTip())

    def test_the_sharing_question_defaults_to_cancel(self):
        seen = {}

        def show(box):
            seen["box"] = box
            return 0

        with patch.object(QMessageBox, "exec", show):
            self.assertFalse(self.window._confirm_share_alerts())
        box = seen["box"]
        self.assertIs(box.defaultButton(), box.button(QMessageBox.StandardButton.Cancel))
        self.assertIs(box.escapeButton(), box.button(QMessageBox.StandardButton.Cancel))
        text = box.text() + " " + box.informativeText()
        for words in ("consent", "Discord", "fall log", "location"):
            self.assertIn(words, text)

    def test_consent_copy_tells_participants_where_names_go(self):
        dialog = AddProfileDialog(self.window.identity_store, _Models)
        for text in (PRIVACY_TEXT, dialog.consent.text()):
            self.assertIn("Discord", text)
            self.assertIn("fall log", text)
        self.assertIn("live view", PRIVACY_TEXT)
        self.assertIn("never", PRIVACY_TEXT)
        self.assertNotIn("never in caregiver alerts", PRIVACY_TEXT)

    def test_name_bound_at_the_fall_stays_when_a_helper_comes_close(self):
        worker = self._start(share=True)
        self._ids(worker, {1: "Meera"}, {1: 2.0})
        self._frame(worker, {1: _report()})
        self.assertEqual(self.window._fall_identities[1]["name"], "Meera")
        helper = _report(nearby=[2], with_them=[2], helpers=[2], ever_nearby=[2])
        self._ids(worker, {1: "Unknown", 2: "Bea"})
        self._frame(worker, {1: helper})
        self._ids(worker, {1: "Bea", 2: "Bea"})
        self._frame(worker, {1: helper})
        self.assertEqual(self.window._fall_identities[1]["name"], "Meera")
        self.assertEqual(self.window.case_panel._rows[1].name.text(), "· Meera")
        self.assertIn("Meera", self.window.banner_title.text())
        embed, row = self._stop()
        self.assertIn("Person #1 · likely Meera (camera match, face seen 2 s before fall). Confirm in person.",
                      embed["description"])
        self.assertTrue(embed["title"].endswith("Person #1"))
        self.assertEqual(row["resident"], "Meera")

    def test_unknown_is_not_named_while_someone_is_with_them(self):
        worker = self._start(share=True)
        self._ids(worker, {1: "Unknown"})
        self._frame(worker, {1: _report()})
        self._ids(worker, {1: "Meera"}, {1: 0.0})
        self._frame(worker, {1: _report(nearby=[2], with_them=[2], ever_nearby=[2])})
        self._frame(worker, {1: _report(helpers=[2], ever_nearby=[2])})  # helped earlier, gone now
        self.assertEqual(self.window._fall_identities[1]["name"], "Unknown")
        embed, row = self._stop()
        self.assertNotIn("likely", embed["description"])
        self.assertNotIn("Meera", str(embed))
        self.assertEqual(row["resident"], "")

    def test_unknown_alone_may_be_named_before_the_message_goes_out(self):
        worker = self._start(share=True)
        self._ids(worker, {1: "Unknown"})
        self._frame(worker, {1: _report()})
        self._ids(worker, {1: "Meera"}, {1: 0.0})
        self._frame(worker, {1: _report()})
        self.assertEqual(self.window._fall_identities[1]["name"], "Meera")
        embed, row = self._stop()
        self.assertIn("Person #1 · likely Meera (camera match). Confirm in person.", embed["description"])
        self.assertEqual(row["resident"], "Meera")

    def test_conflicting_evidence_before_sending_withdraws_the_name(self):
        for later in ("Unknown", "Bea"):
            with self.subTest(later=later):
                worker = self._start(share=True)
                self._ids(worker, {1: "Meera"}, {1: 1.0})
                self._frame(worker, {1: _report()})
                self._ids(worker, {1: later})
                self._frame(worker, {1: _report()})
                self.assertEqual(self.window._fall_identities[1]["name"], "Unknown")
                embed, row = self._stop()
                self.assertNotIn("likely", embed["description"])
                self.assertEqual(row["resident"], "")
                self.window.notifier.send.reset_mock()

    def test_names_stay_out_of_alerts_and_the_log_when_sharing_is_off(self):
        worker = self._start(share=False)
        self._ids(worker, {1: "Meera"}, {1: 1.0})
        self._frame(worker, {1: _report()})
        self.assertIn("Meera", self.window.banner_title.text())  # identity on: shown in this window
        embed, row = self._stop()
        self.assertNotIn("Meera", str(embed))
        self.assertEqual(row["resident"], "")

    def test_nothing_is_bound_when_identity_is_off(self):
        worker = self._start(identity_on=False)
        self._ids(worker, {1: "Meera"}, {1: 1.0})
        self._frame(worker, {1: _report()})
        self.assertEqual(self.window._fall_identities, {})
        self.assertNotIn("Meera", self.window.banner_title.text())
        embed, row = self._stop()
        self.assertNotIn("Meera", str(embed))

    def test_the_log_window_shows_the_resident_without_a_new_column(self):
        from app_modules.falllogdialog import FallLogDialog
        worker = self._start(share=True)
        self._ids(worker, {1: "Meera"}, {1: 1.0})
        self._frame(worker, {1: _report()})
        self._stop()
        dialog = FallLogDialog(self.window.fall_log)
        self.addCleanup(dialog.close)
        dialog.show()
        application.processEvents()
        self.assertEqual(FallLogDialog.COLUMNS, ("Time", "Priority", "Type", "Duration", "Help", "Ended by"))
        dialog.table.selectRow(0)
        self.assertIn("Resident  Meera", dialog.detail_fields["Event"].text())
        self.window.fall_log.update(True, None, [3])  # an unshared fall: no Resident line
        self.window.fall_log.close_event("Camera stopped")
        dialog.refresh()
        dialog.table.selectRow(0)
        self.assertEqual(dialog.table.rowCount(), 2)
        self.assertNotIn("Resident", dialog.detail_fields["Event"].text())

    def test_fall_outputs_are_the_same_with_identity_and_sharing_on_or_off(self):
        """Confirmation, priority, alarm timing and NotifyPlanner messages do not
        depend on identity; only the optional name line and resident column differ."""
        def run(on: bool):
            window = self.window
            window.notifier.send.reset_mock()
            self.alarm.start.reset_mock()
            window.alarm_delay.setValue(1)
            worker = self._start(identity_on=on, share=on)
            self._ids(worker, {1: "Meera"}, {1: 1.0})
            seen = []
            for _ in range(3):
                self._frame(worker, {1: _report()})
                seen.append((sorted(window.fall_log.current["people"]), window.fall_log.priority_now(),
                             window._state))
            window.fall_log.current["start"] -= timedelta(seconds=2)  # past the alarm delay
            critical = _report(status="still", still_s=16.0, longest_still_s=16.0, critical=True,
                               critical_basis="stillness", priority="critical", down_s=17.0)
            for _ in range(2):
                self._frame(worker, {1: critical})
                seen.append((window.fall_log.priority_now(), window.fall_log.current["alarm_after"],
                             self.alarm.start.call_count))
            window.camera_finished()
            sent = []
            for call in window.notifier.send.call_args_list:
                kind, embed, ping = call.args
                description = "\n".join(line for line in embed["description"].split("\n") if "likely" not in line)
                sent.append((kind, ping, embed["title"], description, embed["fields"], embed["color"]))
            skip = ("fall_detected_at", "ended_at", "duration", "duration_seconds", "alarm_rang_at", "resident")
            row = {k: v for k, v in window.fall_log.rows()[0].items() if k not in skip}
            return seen, sent, row, window.fall_log.rows()[0]["resident"]

        off = run(False)
        on = run(True)
        self.assertEqual(off[:3], on[:3])
        self.assertTrue(off[1], "the scenario sends at least one message")
        self.assertEqual(off[0][-1], ("critical", 1, 1), "the scenario rings the alarm after its 1 s delay")
        self.assertEqual((off[3], on[3]), ("", "Meera"))


def code_frame(code):
    """A camera frame whose top-left pixel says what it shows (see _CodeModels)."""
    if code == 3:
        frame = np.full((480, 640, 3), 120, np.uint8)  # blurred: nothing sharp in the face
    else:
        frame = np.random.default_rng(code).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    frame[0, 0, 0] = code
    return frame


class _Camera:
    def __init__(self, codes):
        self.codes, self.released = list(codes), False

    def read(self):
        return (True, code_frame(self.codes.pop(0))) if self.codes else (False, None)

    def release(self):
        self.released = True


class _CodeModels:
    """1 = Alex alone, 2 = two faces, 3 = blurred, 4 = unlike Alex, 5 = looks like Bea, 0 = no face."""
    def __init__(self):
        self.calls = 0

    def detect(self, image):
        code = int(image[0, 0, 0])
        rows = {0: [], 2: [[100, 100, 150, 180], [300, 100, 150, 180]]}.get(code, [[200, 100, 150, 180]])
        return np.array([r + [0] * 10 + [0.97] for r in rows], dtype=np.float32).reshape(-1, 15)

    def embed(self, image, row):
        self.calls += 1
        code = int(image[0, 0, 0])
        return {4: unit(3), 5: like(unit(2), 7)}.get(code, like(unit(1), 100 + self.calls))


if __name__ == "__main__":
    unittest.main()
