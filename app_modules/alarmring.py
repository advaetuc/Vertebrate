"""Read-only circular display for the local alarm."""
from .common import (
    BORDER_STRONG, DANGER, FAINT, TEXT, WARN, QColor, QFont, QFontDatabase,
    QPainter, QPen, QRectF, Qt, QWidget, paint_speaker,
)


class AlarmRing(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(54, 54)
        self._font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self._font.setPixelSize(11)
        self._font.setWeight(QFont.Weight.DemiBold)
        self._reading = None
        self.set_reading(0)

    def set_reading(self, delay: int, remaining: int | None = None, *, ringing: bool = False) -> None:
        if ringing:
            reading = ("ringing", "", 360.0, DANGER)
            accessible = "Local alarm ringing"
        elif delay <= 0:
            reading = ("off", "Off", 0.0, FAINT)
            accessible = "Local alarm off"
        elif remaining is None:
            reading = ("armed", f"{delay} s", 0.0, TEXT)
            accessible = f"Local alarm armed at {delay} seconds"
        else:
            remaining = min(max(remaining, 0), delay)
            reading = ("counting", f"{remaining} s", 360.0 * remaining / delay,
                       DANGER if remaining <= 5 else WARN)
            accessible = f"Local alarm in {remaining} seconds"
        if reading != self._reading:
            self._reading = reading
            self.setAccessibleName(accessible)
            self.update()

    def paintEvent(self, event):
        mode, text, sweep, tone = self._reading
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        painter.setPen(QPen(QColor(BORDER_STRONG), 3))
        painter.drawEllipse(rect)
        if sweep:
            painter.setPen(QPen(QColor(tone), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            if sweep == 360.0:
                painter.drawEllipse(rect)
            else:
                painter.drawArc(rect, 90 * 16, -round(sweep * 16))
        if mode == "ringing":
            paint_speaker(painter, rect.adjusted(12, 12, -12, -12), QColor(DANGER))
        else:
            painter.setFont(self._font)
            painter.setPen(QColor(tone))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
        painter.end()
