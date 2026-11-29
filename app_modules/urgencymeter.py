"""The Case Desk spine and priority ladder."""
from PySide6.QtCore import QEasingCurve

from .common import (
    AMBER, BORDER_STRONG, CONSECUTIVE_FRAMES, OK, PRIORITY_META, SURFACE_2,
    QColor, QPainter, QPainterPath, QPen, QRectF, QSizePolicy, Qt, QWidget,
)
from .motion import FAST, INSTANT, MotionController


class UrgencyMeter(QWidget):
    """Paint the streak or priority supplied by the GUI."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.mode = "spine"
        self.priority = None
        self._target = self._fill = 0.0
        self._motion = None
        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip("Five consecutive frames of the same person (not a fixed duration).")

    def set_streak(self, streak: int, motion: MotionController | None = None) -> None:
        self.set_mode("spine", streak=streak, motion=motion)

    def set_priority(self, priority: str | None, motion: MotionController | None = None) -> None:
        if priority in PRIORITY_META:
            self.set_mode("ladder", priority=priority, motion=motion)
        else:
            self.set_streak(0, motion)

    def set_mode(self, mode: str, *, streak: int = 0, priority: str | None = None,
                 motion: MotionController | None = None) -> None:
        if mode == "spine":
            priority = None
            target = float(min(max(streak, 0), CONSECUTIVE_FRAMES))
        elif mode == "ladder":
            priority = priority if priority in PRIORITY_META else None
            target = float(PRIORITY_META[priority][2]) if priority else 0.0
        else:
            raise ValueError(f"Unknown urgency meter mode: {mode}")

        if motion is not None:
            self._motion = motion
        if (mode, priority, target) == (self.mode, self.priority, self._target):
            return
        if mode != self.mode:
            self._fill = 0.0
            self.setToolTip("Five consecutive frames of the same person (not a fixed duration)."
                            if mode == "spine" else "Check · Urgent · Critical")
        self.mode, self.priority, self._target = mode, priority, target
        if self._motion is not None:
            easing = (QEasingCurve.Type.InCubic if mode == "spine" and not target
                      else QEasingCurve.Type.OutCubic)
            duration = FAST if motion is not None and self._fill != target and priority != "recovered" else INSTANT
            self._motion.animate_value(self, self._fill, target, duration, self._set_fill,
                                       easing=easing, key="meter_fill")
        else:
            self._fill = target
        self.update()

    def _set_fill(self, fill: float) -> None:
        if fill != self._fill:
            self._fill = fill
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        spine = self.mode == "spine"
        heights = (14, 18, 22, 18, 14) if spine else (9, 16, 23)
        color = QColor(AMBER if spine else PRIORITY_META[self.priority][3] if self.priority else SURFACE_2)
        gap = 6
        width = (self.width() - 2 - gap * (len(heights) - 1)) / len(heights)
        for index, height in enumerate(heights):
            y = (self.height() - height) / 2 if spine else self.height() - height - 2
            segment = QRectF(1 + index * (width + gap), y, width, height)
            self._paint_segment(painter, segment, color, min(max(self._fill - index, 0.0), 1.0),
                                height / 2 if spine else 4)

        if self.priority == "recovered":
            cx, cy = self.width() / 2, self.height() / 2
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(SURFACE_2))
            painter.drawEllipse(QRectF(cx - 12, cy - 12, 24, 24))
            check = QPainterPath()
            check.moveTo(cx - 5, cy)
            check.lineTo(cx - 1.5, cy + 4)
            check.lineTo(cx + 6, cy - 4)
            painter.setPen(QPen(QColor(OK), 2.5, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(check)
        painter.end()

    def _paint_segment(self, painter, rect, color, fill, radius):
        outline = QPainterPath()
        outline.addRoundedRect(rect, radius, radius)
        painter.setPen(QPen(QColor(BORDER_STRONG), 1))
        painter.setBrush(QColor(SURFACE_2))
        painter.drawPath(outline)
        if fill:
            painter.save()
            painter.setClipPath(outline)
            painter.fillRect(QRectF(rect.x(), rect.y(), rect.width() * fill, rect.height()), color)
            painter.restore()
