"""Demo identities: enrol, review, rename, switch off and delete up to three
consenting participants (GUI thread). See identity.py and docs/PERSON_IDENTITY_DEMO.md."""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtWidgets import QDialogButtonBox, QFileDialog, QInputDialog, QListWidget, QListWidgetItem

from .common import (QCheckBox, QDialog, QFont, QHBoxLayout, QLineEdit, QMessageBox, QPushButton, Qt, QTimer,
                     QVBoxLayout, Signal, Slot, make_label, open_camera)
from .identity import (DETECTOR_FILE, MAX_DESCRIPTORS, MAX_PHOTOS, MAX_PROFILES, RECOGNIZER_FILE, TOPUP_INTERVAL_S,
                       TOPUP_VIEWS, FaceModels, ProfileStore, camera_view_descriptor, clean_label,
                       consistency_problem, enrolment_descriptor, models_missing, read_image, similar_profile)

PRIVACY_TEXT = (
    "Experimental, for a supervised demo only. Ask each participant first, and use an alias if they prefer. "
    "Each photo is read once on this computer to make a face descriptor (128 numbers); the photo itself is "
    "not copied or kept. When names are on, they appear in this window's live view and Cases list. Only if the "
    "operator also turns on \"Include resident names in alerts and fall log\" are a person's name, their fall and "
    "the location also written to this computer's fall log and sent to the caregivers' Discord channel. Names are "
    "never burned into fall videos or performance logs, and naming a person never changes how a fall is detected "
    "or rated. When the evidence is weak the person is shown as Unknown.")
PHOTO_TIPS = ("Use 3–5 photos of this person alone: facing the camera, good light, face large and sharp, "
              "no sunglasses or mask.")
MODEL_HELP = (f"Face models are missing. Download {DETECTOR_FILE} (MIT) and {RECOGNIZER_FILE} (Apache-2.0) "
              "from the OpenCV Zoo and put them in the models/ folder. Nothing is downloaded automatically.")


class AddProfileDialog(QDialog):
    """Name, photos and consent for one new profile."""

    def __init__(self, store: ProfileStore, models_factory=FaceModels, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add a demo participant")
        self.setMinimumWidth(460)
        self.store = store
        self._models_factory = models_factory
        self._models = None
        self.descriptors: list = []
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(make_label("Display name or alias", 13, QFont.Weight.DemiBold))
        self.name_edit = QLineEdit()
        self.name_edit.setAccessibleName("Display name or alias")
        self.name_edit.setPlaceholderText("e.g. Participant A")
        self.name_edit.textChanged.connect(self._refresh)
        layout.addWidget(self.name_edit)
        layout.addWidget(make_label(PHOTO_TIPS, 12, obj="muted", wrap=True))
        self.photo_button = QPushButton("Choose photos…")
        self.photo_button.setObjectName("ghost")
        self.photo_button.clicked.connect(self._choose_photos)
        layout.addWidget(self.photo_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.results = QListWidget()
        self.results.setAccessibleName("Photo results")
        self.results.setMinimumHeight(110)
        layout.addWidget(self.results)
        self.consent = QCheckBox("This person has agreed to take part, knows what is stored and how to delete it,\n"
                                 "and agrees that, if sharing is on, their name, fall and location go to the\n"
                                 "fall log and Discord")
        self.consent.setAccessibleName("Participant consent")
        self.consent.toggled.connect(self._refresh)
        layout.addWidget(self.consent)
        self.problem = make_label("", 12, obj="muted", wrap=True)
        layout.addWidget(self.problem)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self._refresh()

    def _choose_photos(self) -> None:
        paths, _filter = QFileDialog.getOpenFileNames(self, "Choose photos", str(Path.home()),
                                                      "Images (*.jpg *.jpeg *.png *.bmp *.webp)")
        if paths:
            self.add_photos(paths)

    def add_photos(self, paths) -> None:
        """Make a descriptor for each photo; list the result and the reason for any refusal."""
        if self._models is None:
            try:
                self._models = self._models_factory()
            except FileNotFoundError:
                QMessageBox.warning(self, "Face models missing", MODEL_HELP)
                return
            except Exception as exc:
                QMessageBox.warning(self, "Face models", f"Could not load the face models: {type(exc).__name__}: {exc}")
                return
        for path in paths:
            name = Path(path).name
            if len(self.descriptors) >= MAX_PHOTOS:
                self.results.addItem(f"✗ {name}: at most {MAX_PHOTOS} photos per person")
                continue
            descriptor, reason = enrolment_descriptor(self._models, read_image(path))
            if descriptor is not None:
                reason = check_view(descriptor, self.descriptors, self.store.profiles)
                descriptor = None if reason else descriptor
            if descriptor is None:
                self.results.addItem(f"✗ {name}: {reason}")
            else:
                self.descriptors.append(descriptor)
                self.results.addItem(f"✓ {name}: face found")
        self._refresh()

    def _refresh(self) -> None:
        label, reason = clean_label(self.name_edit.text())
        if self.name_edit.text().strip() and label is None:
            problem = reason
        elif not self.descriptors:
            problem = "Add at least one usable photo (3–5 recommended)."
        elif not self.consent.isChecked():
            problem = "Confirm the participant's consent to save."
        else:
            problem = ""
        self.problem.setText(problem)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(
            label is not None and bool(self.descriptors) and self.consent.isChecked())

    def accept(self) -> None:
        try:
            self.store.add(self.name_edit.text(), self.descriptors)
        except ValueError as exc:
            self.problem.setText(str(exc))
            return
        super().accept()


def check_view(descriptor, accepted, profiles, exclude_id: str | None = None) -> str:
    """"" when a new photo or camera view may join a profile: it matches every
    view already accepted for it (F8) and is not too like any OTHER stored
    profile, enabled or not. Else the reason to show."""
    problem = consistency_problem(descriptor, accepted)
    if problem:
        return problem
    similar = similar_profile(descriptor, profiles, exclude_id)
    return f"looks too similar to {similar[0]}; use a clearer photo" if similar else ""


def camera_source():
    """Camera 0, opened the way the camera thread opens it (GUI thread, monitoring stopped)."""
    return open_camera(0)


class TopUpDialog(QDialog):
    """Capture up to TOPUP_VIEWS good camera views of an enrolled person standing
    alone in view, then (on Save) append them to the profile. Only while
    monitoring is stopped; the camera is always released when it ends."""

    def __init__(self, store: ProfileStore, profile_id: str, models_factory=FaceModels,
                 source_factory=camera_source, clock=time.monotonic, parent=None):
        super().__init__(parent)
        self.store, self.profile_id = store, profile_id
        self._models_factory, self._source_factory, self._clock = models_factory, source_factory, clock
        self._models = self._source = None
        self._last = None
        self.views: list = []
        self.skipped = 0
        profile = store.get(profile_id)
        self.limit = max(0, min(TOPUP_VIEWS, MAX_DESCRIPTORS - len(profile.embeddings)))
        self.setWindowTitle(f"Camera views of {profile.display_label}")
        self.setMinimumWidth(420)
        layout = QVBoxLayout(self)
        layout.addWidget(make_label(f"Ask {profile.display_label} to stand alone in front of the camera, face it, "
                                    "and turn the head slowly a little left, right, up and down.", 12, obj="muted",
                                    wrap=True))
        self.status = make_label("", 13, QFont.Weight.DemiBold, wrap=True)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.start_button = QPushButton("Start capture")
        self.stop_button = QPushButton("Stop")
        for button in (self.start_button, self.stop_button):
            button.setObjectName("ghost")
            row.addWidget(button)
        row.addStretch()
        layout.addLayout(row)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.start_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._tick)
        self._show()

    @property
    def running(self) -> bool:
        return self._source is not None

    def _show(self, note: str = "") -> None:
        self.status.setText(f"{len(self.views)} of {self.limit} views taken. {note}".strip())
        self.start_button.setEnabled(not self.running and len(self.views) < self.limit)
        self.stop_button.setEnabled(self.running)
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(bool(self.views) and not self.running)

    @Slot()
    def start(self) -> None:
        if self.running or len(self.views) >= self.limit:
            return
        try:
            if self._models is None:
                self._models = self._models_factory()
            self._source = self._source_factory()
        except Exception as exc:
            self.stop()
            self._show(MODEL_HELP if isinstance(exc, FileNotFoundError) else f"Could not start: {exc}")
            return
        self._timer.start()
        self._show("Capturing…")

    @Slot()
    def stop(self) -> None:
        self._timer.stop()
        source, self._source = self._source, None
        if source is not None:
            try:
                source.release()
            finally:
                self._show()

    @Slot()
    def _tick(self) -> None:
        if not self.running:
            return
        try:
            ok, frame = self._source.read()
            if not ok:
                self.stop()
                self._show("The camera stopped sending pictures.")
                return
            now = self._clock()
            if self._last is not None and now - self._last < TOPUP_INTERVAL_S:
                return
            self._last = now
            note = self.consider(frame)
        except Exception as exc:  # never leave the camera open
            self.stop()
            self._show(f"Stopped: {type(exc).__name__}: {exc}")
            return
        if len(self.views) >= self.limit:
            self.stop()
            note = "Done. Save to add them."
        self._show(note)

    def consider(self, frame) -> str:
        """Keep this frame's face as a view if it passes every check; return a note."""
        descriptor, reason = camera_view_descriptor(self._models, frame)
        if descriptor is not None:
            accepted = list(self.store.get(self.profile_id).embeddings) + self.views
            reason = check_view(descriptor, accepted, self.store.profiles, exclude_id=self.profile_id)
        if descriptor is None or reason:
            self.skipped += 1
            return f"Skipped: {reason}"
        self.views.append(descriptor)
        return "View taken."

    def accept(self) -> None:
        self.stop()
        try:
            self.store.add_descriptors(self.profile_id, self.views)
        except ValueError as exc:
            self._show(str(exc))
            return
        super().accept()

    def reject(self) -> None:
        self.stop()
        super().reject()

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)


class IdentityDialog(QDialog):
    """List of demo profiles with add, rename, on/off, camera top-up and delete."""
    profiles_changed = Signal()

    def __init__(self, store: ProfileStore, models_factory=FaceModels, parent=None, monitoring=None,
                 source_factory=camera_source):
        super().__init__(parent)
        self.setWindowTitle("Demo identities")
        self.setMinimumWidth(520)
        self.store = store
        self._models_factory = models_factory
        self._monitoring = monitoring or (lambda: False)  # True while the camera thread owns camera 0
        self._source_factory = source_factory
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(make_label("Demo identities (experimental)", 16, QFont.Weight.Bold))
        layout.addWidget(make_label(PRIVACY_TEXT, 12, obj="muted", wrap=True))
        self.model_status = make_label("", 12, obj="muted", wrap=True)
        layout.addWidget(self.model_status)
        self.list = QListWidget()
        self.list.setAccessibleName("Enrolled participants")
        self.list.itemChanged.connect(self._item_toggled)
        self.list.currentRowChanged.connect(lambda _row: self._refresh_buttons())
        layout.addWidget(self.list)
        row = QHBoxLayout()
        self.add_button = QPushButton("Add person…")
        self.rename_button = QPushButton("Rename…")
        self.delete_button = QPushButton("Delete")
        self.capture_button = QPushButton("Capture camera views…")
        for button in (self.add_button, self.rename_button, self.capture_button, self.delete_button):
            button.setObjectName("ghost")
            row.addWidget(button)
        row.addStretch()
        layout.addLayout(row)
        self.delete_all_button = QPushButton("Delete all identity data…")
        self.delete_all_button.setObjectName("ghost")
        layout.addWidget(self.delete_all_button, alignment=Qt.AlignmentFlag.AlignLeft)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)
        self.add_button.clicked.connect(self.add_profile)
        self.rename_button.clicked.connect(self.rename_profile)
        self.capture_button.clicked.connect(self.capture_views)
        self.delete_button.clicked.connect(self.delete_profile)
        self.delete_all_button.clicked.connect(self.delete_all)
        self.refresh()

    def refresh(self) -> None:
        missing = models_missing()
        self.model_status.setText(MODEL_HELP if missing else f"Face models ready: {FaceModels.backend}.")
        if self.store.error:
            self.model_status.setText(self.store.error)
        self.list.blockSignals(True)
        self.list.clear()
        for profile in self.store.profiles:
            note = "" if profile.compatible else " · needs new photos (different model)"
            item = QListWidgetItem(f"{profile.display_label} · {len(profile.embeddings)} face view(s) · "
                                   f"added {profile.created_at[:10]}{note}")
            item.setData(Qt.ItemDataRole.UserRole, profile.profile_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if profile.enabled else Qt.CheckState.Unchecked)
            item.setToolTip("Untick to stop naming this person without deleting the profile.")
            self.list.addItem(item)
        self.list.blockSignals(False)
        self._refresh_buttons()

    def _refresh_buttons(self) -> None:
        selected = self._selected_id() is not None
        self.add_button.setEnabled(len(self.store.profiles) < MAX_PROFILES)
        self.add_button.setToolTip("" if len(self.store.profiles) < MAX_PROFILES
                                   else f"The demo holds at most {MAX_PROFILES} people.")
        self.rename_button.setEnabled(selected)
        self.delete_button.setEnabled(selected)
        monitoring = self._monitoring()
        self.capture_button.setEnabled(selected and not monitoring)
        self.capture_button.setToolTip("Stop monitoring first: the camera is in use." if monitoring else
                                       f"Add up to {TOPUP_VIEWS} camera views of the selected person.")
        self.delete_all_button.setEnabled(bool(self.store.profiles) or self.store.directory.exists())

    def _selected_id(self) -> str | None:
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _changed(self) -> None:
        self.refresh()
        self.profiles_changed.emit()

    @Slot(QListWidgetItem)
    def _item_toggled(self, item: QListWidgetItem) -> None:
        self.store.set_enabled(item.data(Qt.ItemDataRole.UserRole), item.checkState() == Qt.CheckState.Checked)
        self.profiles_changed.emit()

    @Slot()
    def add_profile(self) -> None:
        dialog = AddProfileDialog(self.store, self._models_factory, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._changed()

    @Slot()
    def capture_views(self) -> None:
        pid = self._selected_id()
        if pid is None or self.store.get(pid) is None:
            return
        if self._monitoring():  # re-checked: two OpenCV handles must never share camera 0
            QMessageBox.information(self, "Camera in use", "Stop monitoring first: the camera is in use.")
            self._refresh_buttons()
            return
        dialog = TopUpDialog(self.store, pid, self._models_factory, self._source_factory, parent=self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._changed()

    @Slot()
    def rename_profile(self) -> None:
        pid = self._selected_id()
        profile = self.store.get(pid) if pid else None
        if profile is None:
            return
        text, ok = QInputDialog.getText(self, "Rename", "Display name or alias", text=profile.display_label)
        if not ok:
            return
        try:
            self.store.rename(pid, text)
        except ValueError as exc:
            QMessageBox.warning(self, "Rename", str(exc))
            return
        self._changed()

    def _confirm(self, title: str, text: str, action: str) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(title)
        box.setText(text)
        box.setInformativeText("This cannot be undone. Monitoring and fall detection are not affected.")
        confirm = box.addButton(action, QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        return box.clickedButton() is confirm

    @Slot()
    def delete_profile(self) -> None:
        pid = self._selected_id()
        profile = self.store.get(pid) if pid else None
        if profile is None:
            return
        if self._confirm("Delete profile", f"Delete {profile.display_label}'s profile and face descriptors?",
                         "Delete profile"):
            self.store.delete(pid)
            self._changed()

    @Slot()
    def delete_all(self) -> None:
        if self._confirm("Delete all identity data",
                         "Delete every demo profile and all stored face descriptors?", "Delete everything"):
            self.store.delete_all()
            self._changed()
