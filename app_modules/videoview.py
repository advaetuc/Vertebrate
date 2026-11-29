"""VideoView class."""
from .common import *  # shared Qt imports, constants, and helpers
from .motion import BASE, FAST, INSTANT, MotionController

class VideoView(QWidget):
    """Live view with a state-reactive reticle painted over the GUI's frame."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap = None
        self._title, self._detail = CAMERA_OFF_TEXT, ""
        self._reticle = ("idle", QColor(BORDER_SUBTLE), 0, None)
        self._reticle_progress = 0.0
        self._reticle_motion = None
        self.setMinimumSize(480, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame(self, pixmap: QPixmap) -> None:
        if self._pixmap is not None and self._pixmap.cacheKey() == pixmap.cacheKey():
            return
        self._pixmap = pixmap
        self.update()

    def show_message(self, title: str, detail: str) -> None:
        if self._pixmap is None and (title, detail) == (self._title, self._detail):
            return
        self._pixmap, self._title, self._detail = None, title, detail
        self.update()

    def set_reticle(self, state: str, color: QColor, *, streak: int = 0,
                    priority: str | None = None, alarm: bool = False,
                    motion: MotionController | None = None) -> None:
        """Update the visual target without restarting an unchanged transition."""
        state = "alarm" if alarm else state
        streak = min(max(streak, 0), CONSECUTIVE_FRAMES) if state == "monitoring" else 0
        priority = priority if state == "fall" else None
        if state == "monitoring":
            color = QColor(AMBER if streak else OK)
        elif state == "fall" and priority in PRIORITY_META:
            color = QColor(PRIORITY_META[priority][3])
        elif state in ("alarm", "error"):
            color = QColor(DANGER)
        elif state in ("idle", "stopping"):
            color = QColor(BORDER_SUBTLE)

        previous_state, _, previous_streak, _ = self._reticle
        reticle = (state, QColor(color), streak, priority)
        if reticle == self._reticle:
            return
        self._reticle = reticle

        if state == "starting":
            start, target = 0.0, 1.0
            duration = BASE if previous_state != state else INSTANT
        elif state == "monitoring":
            start = self._reticle_progress if previous_state == state else 0.0
            target = streak / CONSECUTIVE_FRAMES
            duration = FAST if previous_streak != streak else INSTANT
        else:
            start = target = 0.0
            duration = INSTANT

        if motion is not None:
            self._reticle_motion = motion
        if self._reticle_motion is not None:
            self._reticle_progress = start
            self._reticle_motion.animate_value(
                self, start, target, duration if motion and start != target else INSTANT,
                self._set_reticle_progress, key="reticle_progress",
            )
        else:
            self._reticle_progress = target
        self.update()

    def _set_reticle_progress(self, progress: float) -> None:
        if progress != self._reticle_progress:
            self._reticle_progress = progress
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        # Frame geometry stays fixed as the reticle's stroke changes.
        rect = QRectF(self.rect()).adjusted(2.5, 2.5, -2.5, -2.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 14, 14)
        painter.fillPath(path, QColor("#06090D"))
        has_frame = self._pixmap is not None and not self._pixmap.isNull()
        painter.save()
        painter.setClipPath(path)
        if has_frame:
            scale = min(rect.width() / self._pixmap.width(), rect.height() / self._pixmap.height())
            w, h = self._pixmap.width() * scale, self._pixmap.height() * scale
            target = QRectF(rect.x() + (rect.width() - w) / 2, rect.y() + (rect.height() - h) / 2, w, h)
            painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
        else:
            self._paint_placeholder(painter, rect)
        painter.restore()
        self._paint_reticle(painter, rect, path)
        if has_frame and self._reticle[0] in ("monitoring", "fall", "alarm"):
            self._paint_live_tag(painter, rect)
        painter.end()

    def _paint_reticle(self, painter, rect, path):
        state, color, _, priority = self._reticle
        if state in ("starting", "monitoring"):
            length = (32 * self._reticle_progress if state == "starting"
                      else 22 + 36 * self._reticle_progress)
            if length > 0:
                self._paint_corners(painter, rect, color, length)
            return

        width = {"fall": 4 if priority == "critical" else 3, "alarm": 4, "error": 2}.get(state, 1)
        style = Qt.PenStyle.DashLine if state == "error" else Qt.PenStyle.SolidLine
        painter.setPen(QPen(color, width, style))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        if state == "fall" and priority in PRIORITY_META:
            glyph, label, _, _ = PRIORITY_META[priority]
            self._paint_notch(painter, rect, color, f"{glyph}  {label}")
        elif state == "alarm":
            self._paint_notch(painter, rect, color, "LOCAL ALARM", speaker=True)
        elif state == "error":
            self._paint_notch(painter, rect, color, "!  ERROR")

    def _paint_corners(self, painter, rect, color, length):
        radius = min(14, length / 2)
        corner = QPainterPath()
        corner.moveTo(0, length)
        corner.lineTo(0, radius)
        corner.quadTo(0, 0, radius, 0)
        corner.lineTo(length, 0)
        painter.setPen(QPen(color, 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for x, dx in ((rect.left(), 1), (rect.right(), -1)):
            for y, dy in ((rect.top(), 1), (rect.bottom(), -1)):
                painter.save()
                painter.translate(x, y)
                painter.scale(dx, dy)
                painter.drawPath(corner)
                painter.restore()

    def _paint_notch(self, painter, rect, color, text, *, speaker=False):
        font = QFont(QApplication.font())
        font.setPixelSize(12)
        font.setWeight(QFont.Weight.Bold)
        painter.setFont(font)
        left_pad = 34 if speaker else 10
        width = painter.fontMetrics().horizontalAdvance(text) + left_pad + 10
        # Keep the notch below the first row of worker-drawn OpenCV labels.
        tag = QRectF(rect.left() + 12, rect.top() + 28, width, 26)
        painter.setPen(QPen(color, 1))
        painter.setBrush(QColor(BG))
        painter.drawRoundedRect(tag, 8, 8)
        if speaker:
            paint_speaker(painter, QRectF(tag.left() + 9, tag.top() + 4, 18, 18), color)
        painter.setPen(QColor(TEXT))
        painter.drawText(tag.adjusted(left_pad, 0, -10, 0),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)

    def _paint_live_tag(self, painter, rect):
        font = QFont(QApplication.font())
        font.setPixelSize(11)
        font.setWeight(QFont.Weight.Bold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.2)
        painter.setFont(font)
        text = "LIVE"
        width = painter.fontMetrics().horizontalAdvance(text) + 30
        tag = QRectF(rect.right() - width - 14, rect.top() + 14, width, 24)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 150))
        painter.drawRoundedRect(tag, 12, 12)
        painter.setBrush(QColor(DANGER))
        painter.drawEllipse(QRectF(tag.left() + 10, tag.center().y() - 4, 8, 8))
        painter.setPen(QColor(TEXT))
        painter.drawText(tag.adjusted(22, 0, 0, 0),
                         int((Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft).value), text)

    def _paint_placeholder(self, painter, rect):
        # Subtle dot grid gives the empty panel depth without competing with content.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(BORDER_SUBTLE))
        step = 24
        y = rect.top() + step
        while y < rect.bottom():
            x = rect.left() + step
            while x < rect.right():
                painter.drawEllipse(QRectF(x - 1, y - 1, 2, 2))
                x += step
            y += step
        cx, cy = rect.center().x(), rect.center().y() - 34
        # Camera glyph: rounded body + lens.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(FAINT), 2))
        painter.drawRoundedRect(QRectF(cx - 30, cy - 20, 60, 40), 9, 9)
        painter.drawEllipse(QRectF(cx - 11, cy - 11, 22, 22))
        painter.drawRoundedRect(QRectF(cx - 12, cy - 27, 24, 7), 3, 3)
        title_font = QFont(QApplication.font())
        title_font.setPixelSize(17)
        title_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor(TEXT))
        painter.drawText(QRectF(rect.left() + 24, cy + 36, rect.width() - 48, 28),
                         int(Qt.AlignmentFlag.AlignCenter.value), self._title)
        detail_font = QFont(QApplication.font())
        detail_font.setPixelSize(13)
        painter.setFont(detail_font)
        painter.setPen(QColor(MUTED))
        painter.drawText(QRectF(rect.left() + 40, cy + 66, rect.width() - 80, 60),
                         int((Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop).value)
                         | int(Qt.TextFlag.TextWordWrap.value),
                         self._detail)

