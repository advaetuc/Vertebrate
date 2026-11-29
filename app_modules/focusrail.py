"""Compact controls for the live view in Focus mode."""
from .alarmring import AlarmRing
from .common import (
    PRIORITY_META, STATE_STYLE, QFont, QFrame, QPushButton, Qt, QVBoxLayout,
    make_label, set_label_color,
)


class FocusRail(QFrame):
    """Display camera, case and alarm state without owning their actions."""

    WIDTH = 56

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("focusRail")
        self.setAccessibleName("Focus rail")
        self.setFixedWidth(self.WIDTH)
        self._badge_state = None
        self._camera_state = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(7, 10, 7, 10)
        layout.setSpacing(8)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        self.expand_button = self._button("◂", "Expand sidebar", "Expand sidebar (F)")
        self.camera_button = self._button("▷", "Start monitoring", "Start monitoring (Ctrl+Return)")
        layout.addWidget(self.expand_button)
        layout.addWidget(self.camera_button)

        self.badge = make_label("", 14, QFont.Weight.Bold, obj="railBadge")
        self.badge.setFixedWidth(42)
        self.badge.setMinimumHeight(38)
        self.badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.badge)

        self.alarm_ring = AlarmRing()
        self.alarm_ring.setFixedSize(42, 42)
        layout.addWidget(self.alarm_ring)

        self.silence_button = self._button("Silence", "Silence alarm", "Silence alarm (Ctrl+M)")
        self.silence_button.setObjectName("silence")
        font = QFont(self.silence_button.font())
        font.setPixelSize(10)
        self.silence_button.setFont(font)
        self.silence_button.hide()
        layout.addWidget(self.silence_button)
        self.log_button = self._button("≡", "Fall log", "Open Fall log (Ctrl+L)")
        layout.addWidget(self.log_button)

    def _button(self, text: str, name: str, tooltip: str) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName("railButton")
        button.setFixedSize(42, 36)
        button.setAccessibleName(name)
        button.setToolTip(tooltip)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        return button

    def set_camera(self, *, has_worker: bool, enabled: bool) -> None:
        state = (has_worker, enabled)
        if state == self._camera_state:
            return
        self._camera_state = state
        if has_worker:
            glyph, action = "■", "Stop"
        else:
            glyph, action = "▷", "Start monitoring"
        self.camera_button.setText(glyph)
        self.camera_button.setAccessibleName(action)
        self.camera_button.setToolTip(f"{action} (Ctrl+Return)")
        self.camera_button.setEnabled(enabled)

    def set_badge(self, state: str, priority: str | None, active: int) -> None:
        reading = (state, priority, active)
        if reading == self._badge_state:
            return
        self._badge_state = reading
        if priority in PRIORITY_META:
            glyph, word, _, tone = PRIORITY_META[priority]
            text = f"{glyph}\n{active}"
            noun = "case" if active == 1 else "cases"
            detail = f"{word.capitalize()} · {active} active {noun}"
        else:
            word, tone = STATE_STYLE[state]
            text = "●" if state in ("monitoring", "fall", "alarm") else "○"
            detail = word.capitalize()
        self.badge.setText(text)
        self.badge.setAccessibleName(detail)
        self.badge.setToolTip(detail)
        set_label_color(self.badge, tone)

    def set_alarm(self, delay: int, remaining: int | None, *, ringing: bool) -> None:
        self.alarm_ring.set_reading(delay, remaining, ringing=ringing)
        if self.alarm_ring.toolTip() != self.alarm_ring.accessibleName():
            self.alarm_ring.setToolTip(self.alarm_ring.accessibleName())
        self.silence_button.setVisible(ringing)

    def set_forced_compact(self, forced: bool) -> None:
        self.expand_button.setEnabled(not forced)
        self.expand_button.setToolTip("Widen the window to expand the sidebar" if forced else "Expand sidebar (F)")
