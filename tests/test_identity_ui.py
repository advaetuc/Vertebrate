"""Offscreen checks for the demo identity card, header chip, profile dialog and
Cases names (real PySide6; fake face models; isolated settings and storage)."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtWidgets import QApplication, QDialogButtonBox

from app_modules.casepanel import CasePanel
from app_modules.common import apply_dark_theme
from app_modules.caregivers import load_caregiver_config
from app_modules.identity import IdentityResult, ProfileStore
from app_modules import identity
from app_modules.identitydialog import AddProfileDialog, IdentityDialog, TopUpDialog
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


class IdentityUiTest(unittest.TestCase):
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
        alarm = SimpleNamespace(ringing=False, start=Mock(), stop=Mock())
        self.enterContext(patch("app_modules.mainwindow.AlarmSound", return_value=alarm))
        self.enterContext(patch("app_modules.mainwindow.DiscordNotifier",
                                side_effect=lambda settings, parent: _Notifier(settings)))
        self.window = MainWindow()
        self.addCleanup(self.window.close)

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
