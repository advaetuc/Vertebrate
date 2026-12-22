"""Demo identities: enrol, review, rename, switch off and delete up to three
consenting participants (GUI thread). See identity.py and docs/PERSON_IDENTITY_DEMO.md."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QDialogButtonBox, QFileDialog, QInputDialog, QListWidget, QListWidgetItem

from .common import (QCheckBox, QDialog, QFont, QHBoxLayout, QLineEdit, QMessageBox, QPushButton, Qt,
                     QVBoxLayout, Signal, Slot, make_label)
from .identity import (DETECTOR_FILE, MAX_PHOTOS, MAX_PROFILES, RECOGNIZER_FILE, SIMILAR_PROFILE, FaceModels,
                       ProfileStore, clean_label, enrolment_descriptor, models_missing, read_image, similarities)

PRIVACY_TEXT = (
    "Experimental, for a supervised demo only. Ask each participant first, and use an alias if they prefer. "
    "Each photo is read once on this computer to make a face descriptor (128 numbers); the photo itself is "
    "not copied or kept. Names appear only in this window's live view and Cases list — never in caregiver "
    "alerts, fall videos or the fall log — and naming a person never changes how a fall is detected or rated. "
    "When the evidence is weak the person is shown as Unknown.")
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
        self.consent = QCheckBox("This person has agreed to take part, knows what is stored and how to delete it")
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
        others = self.store.snapshot()
        for path in paths:
            name = Path(path).name
            if len(self.descriptors) >= MAX_PHOTOS:
                self.results.addItem(f"✗ {name}: at most {MAX_PHOTOS} photos per person")
                continue
            descriptor, reason = enrolment_descriptor(self._models, read_image(path))
            if descriptor is not None and others:
                score, pid = similarities(descriptor, others)[0]
                if score >= SIMILAR_PROFILE:
                    label = next(lbl for p, lbl, _e in others if p == pid)
                    descriptor, reason = None, f"looks too similar to {label}; use a clearer photo"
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


class IdentityDialog(QDialog):
    """List of demo profiles with add, rename, on/off and delete."""
    profiles_changed = Signal()

    def __init__(self, store: ProfileStore, models_factory=FaceModels, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Demo identities")
        self.setMinimumWidth(520)
        self.store = store
        self._models_factory = models_factory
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
        for button in (self.add_button, self.rename_button, self.delete_button):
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
            item = QListWidgetItem(f"{profile.display_label} · {len(profile.embeddings)} photo(s) · "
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
