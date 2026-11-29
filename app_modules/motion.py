"""GUI-thread motion preferences and one-shot transitions."""

from collections.abc import Callable

from PySide6.QtCore import (
    QAbstractAnimation, QEasingCurve, QObject, QSettings, Qt, QVariantAnimation, Signal, Slot,
)

INSTANT = 0
PRESS = 90
FAST = 120
BASE = 180
PANEL = 220

_SETTINGS_KEY = "ui/reduced_motion"


class _ValueAnimation(QVariantAnimation):
    def __init__(self, parent: QObject, key: object) -> None:
        super().__init__(parent)
        self.key = key


class MotionController(QObject):
    """Read and persist the motion preference for Case Desk transitions."""

    changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._settings = QSettings("Vertebrate", "Vertebrate")
        self._reduced_motion = self._settings.value(_SETTINGS_KEY, False, type=bool)

    @property
    def reduced_motion(self) -> bool:
        return self._reduced_motion

    @Slot(bool)
    def set_reduced_motion(self, enabled: bool) -> None:
        if enabled == self._reduced_motion:
            return
        self._reduced_motion = enabled
        self._settings.setValue(_SETTINGS_KEY, enabled)
        self.changed.emit(enabled)

    def duration(self, ms: int) -> int:
        return INSTANT if self._reduced_motion else ms

    def animate_value(
        self,
        parent: QObject,
        start: object,
        end: object,
        ms: int,
        setter: Callable[[object], None],
        easing: QEasingCurve.Type = QEasingCurve.Type.OutCubic,
        key: object = None,
    ) -> QVariantAnimation | None:
        """Replace the parent's transition for key (None is the default slot)."""
        for active in parent.findChildren(_ValueAnimation, options=Qt.FindChildOption.FindDirectChildrenOnly):
            if active.key == key and active.state() != QAbstractAnimation.State.Stopped:
                active.stop()

        ms = self.duration(ms)
        if ms == INSTANT:
            setter(end)
            return None

        animation = _ValueAnimation(parent, key)
        animation.setDuration(ms)
        animation.setStartValue(start)
        animation.setEndValue(end)
        animation.setEasingCurve(easing)
        animation.valueChanged.connect(setter)
        animation.start(QAbstractAnimation.DeletionPolicy.DeleteWhenStopped)
        return animation
