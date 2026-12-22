"""Header diagnostics for worker timing and the saved motion preference."""
from collections import deque
import time

from PySide6.QtCore import QPoint, QTime

from .common import (
    ACCENT, BORDER_STRONG, QColor, QCheckBox, QFont, QFrame, QHBoxLayout, QPainter,
    QPainterPath, QPen, QRectF, QSizePolicy, Qt, QVBoxLayout, QWidget, caption, make_label,
)
from .fallanalysis import HISTORY_SECONDS
from .motion import MotionController
from .stattile import StatTile

_WINDOW_SECONDS = 30.0
_STALE_SECONDS = 3.0


def identity_text(status: dict | None) -> str:
    if not status or not status.get("enabled"):
        return "Identity: off"
    state = status.get("state")
    if state == "missing":
        return "Identity: face model files missing (see README)"
    if state == "error":
        return f"Identity: stopped after an error · {status.get('detail', '')}"
    if state == "no_profiles":
        return "Identity: on · no enrolled profiles"
    ms = status.get("ms") or 0
    timing = f" · {ms:.0f} ms per pass" if ms else ""
    return f"Identity: {status.get('backend', '')}{timing} · {status.get('profiles', 0)} profile(s)"


class FpsSparkline(QWidget):
    """Paint a time-scaled snapshot of the last thirty seconds of detector FPS."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._samples = ()
        self._end = 0.0
        self.setFixedHeight(56)
        self.setAccessibleName("Detector frame rate over the last 30 seconds")

    def set_samples(self, samples: tuple[tuple[float, float], ...], end: float) -> None:
        if samples != self._samples or (samples and end != self._end):
            self._samples, self._end = samples, end
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = QRectF(self.rect()).adjusted(3, 4, -3, -5)
        painter.setPen(QPen(QColor(BORDER_STRONG), 1))
        painter.drawLine(plot.bottomLeft(), plot.bottomRight())
        if self._samples:
            peak = max(30.0, max(fps for _, fps in self._samples))
            points = [
                (plot.right() - (self._end - timestamp) / _WINDOW_SECONDS * plot.width(),
                 plot.bottom() - max(0.0, fps) / peak * plot.height())
                for timestamp, fps in self._samples
            ]
            line = QPainterPath()
            line.moveTo(*points[0])
            for x, y in points[1:]:
                line.lineTo(x, y)
            area = QPainterPath(line)
            area.lineTo(points[-1][0], plot.bottom())
            area.lineTo(points[0][0], plot.bottom())
            area.closeSubpath()
            tint = QColor(ACCENT)
            tint.setAlpha(36)
            painter.fillPath(area, tint)
            painter.setPen(QPen(QColor(ACCENT), 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawPath(line)
            x, y = points[-1]
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(ACCENT))
            painter.drawEllipse(QRectF(x - 2, y - 2, 4, 4))
        painter.end()


class DiagnosticsPopover(QFrame):
    """Show sampled worker statistics without introducing another timer."""

    def __init__(self, motion: MotionController, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("diagnostics")
        self.setAccessibleName("Diagnostics")
        self.setWindowTitle("Diagnostics")
        self.setFixedWidth(356)
        self._running_since = None
        self._last_sample = None
        self._last_time = ""
        self._samples: deque[tuple[float, float]] = deque()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        layout.addWidget(caption("Diagnostics"))
        metrics = QHBoxLayout()
        metrics.setSpacing(6)
        self.fps = StatTile("Detector FPS")
        self.model_time = StatTile("Model median (ms)")
        self.history = StatTile(f"{HISTORY_SECONDS:g} s history")
        self.history.setToolTip("Number of frames in the pose history")
        for tile in (self.fps, self.model_time, self.history):
            tile.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            metrics.addWidget(tile, 1)
        layout.addLayout(metrics)

        self.status = make_label("Monitoring off", 12, obj="muted")
        self.status.setMinimumHeight(self.status.fontMetrics().height())
        layout.addWidget(self.status)
        self.sparkline = FpsSparkline()
        layout.addWidget(self.sparkline)
        scale = QHBoxLayout()
        scale.addWidget(make_label("−30 s", 11, obj="muted"))
        scale.addStretch()
        scale.addWidget(make_label("Now", 11, obj="muted"))
        layout.addLayout(scale)

        # Experimental demo identities (identity.py): backend, timing, profiles, errors.
        self.identity = make_label("Identity: off", 12, obj="muted", wrap=True)
        self.identity.setAccessibleName("Identity matching status")
        layout.addWidget(self.identity)

        self.motion_toggle = QCheckBox()
        font = QFont(self.motion_toggle.font())
        font.setWeight(QFont.Weight.DemiBold)
        self.motion_toggle.setFont(font)
        self._sync_motion(motion.reduced_motion)
        self.motion_toggle.toggled.connect(motion.set_reduced_motion)
        motion.changed.connect(self._sync_motion)
        layout.addWidget(self.motion_toggle)

    def record_identity(self, status: dict | None) -> None:
        """One line about demo identity matching: off, model missing, error, or
        the backend with its smoothed time per identity pass."""
        self.identity.setText(identity_text(status))

    def _sync_motion(self, reduced: bool) -> None:
        self.motion_toggle.setChecked(reduced)
        self.motion_toggle.setText("Motion: Reduced" if reduced else "Motion: Full")

    def open_at(self, anchor: QWidget) -> None:
        self.refresh()
        self.adjustSize()
        screen = anchor.screen().availableGeometry()
        below = anchor.mapToGlobal(QPoint(anchor.width(), anchor.height() + 6))
        x = max(screen.left(), min(below.x() - self.width(), screen.right() - self.width() + 1))
        y = below.y()
        if y + self.height() > screen.bottom() + 1:
            y = max(screen.top(), anchor.mapToGlobal(QPoint()).y() - self.height() - 6)
        self.move(x, y)
        self.show()
        self.motion_toggle.setFocus(Qt.FocusReason.PopupFocusReason)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            event.accept()
        else:
            super().keyPressEvent(event)

    def set_running(self, running: bool) -> None:
        if running == (self._running_since is not None):
            return
        self._running_since = time.monotonic() if running else None
        self._last_sample = None
        self._last_time = ""
        self._samples.clear()
        self.sparkline.set_samples((), 0.0)
        for tile in (self.fps, self.model_time, self.history):
            tile.set("—")
        self.status.setText("Waiting for stats…" if running else "Monitoring off")

    def record_stats(self, fps: float, model_ms: float, history_frames: int) -> None:
        if self._running_since is None:
            return
        now = time.monotonic()
        self._last_sample = now
        self._last_time = QTime.currentTime().toString("HH:mm:ss")
        self._samples.append((now, fps))
        self._refresh_plot(now)
        self.fps.set(f"{fps:.1f}")
        self.model_time.set(f"{model_ms:.1f}")
        self.history.set(str(history_frames))
        self.status.clear()

    def refresh(self) -> None:
        if self._running_since is None:
            return
        now = time.monotonic()
        last = self._last_sample if self._last_sample is not None else self._running_since
        if now - last > _STALE_SECONDS:
            text = f"No stats · last {self._last_time}" if self._last_time else "No stats"
            self.status.setText(text)
            self._refresh_plot(now)

    def _refresh_plot(self, now: float) -> None:
        while self._samples and self._samples[0][0] < now - _WINDOW_SECONDS:
            self._samples.popleft()
        self.sparkline.set_samples(tuple(self._samples), now)
