"""Read-only presentation of the camera worker's post-fall reports."""
from .common import (
    AMBER, BORDER_SUBTLE, CONSECUTIVE_FRAMES, GUI_PATTERN_LABEL, PRIORITY_META, SURFACE_2, TEXT,
    QColor, QFont, QFrame, QHBoxLayout, QLabel, QPainter, QPainterPath, QPen, QPushButton,
    QRectF, QSizePolicy, Qt, QVBoxLayout, QWidget, Signal, caption, make_label, set_label_color,
)
from .fallanalysis import PRIORITIES, STILL_CRITICAL_S, pattern_detail
from .motion import MotionController
from .urgencymeter import UrgencyMeter

_ESTIMATE = "App estimate from posture and movement — not a medical assessment."
_READING_FOOTER = "Estimates from a 2D camera view. Not yet checked on real footage."
_SIGN_FIELDS = ("first_contact", "direction", "arms", "chest_s", "sway", "reaching", "sat_first")
_TYPE_LABELS = {"sudden": "Sudden descent", "gradual": "Gradual descent", "unclear": "Fall type unclear"}
_STATUS_LABELS = {"moving": "Moving", "recovered": "Got up", "watching": "Watching"}
_PRIORITY_ORDER = {priority: index for index, priority in enumerate(PRIORITIES)}
_HELP_LABELS = {
    "with_them": "✓ With them",
    "approaching": "→ Coming over",
    "no_response": "! Nobody has responded",
    "nearby": "◈ Someone nearby",
    "alone": "○ Nobody nearby",
}


def _seconds(value: float) -> int:
    return max(0, int(value))


def _ids(people) -> str:
    return ", ".join(f"#{person_id}" for person_id in people)


def _priority_text(priority: str) -> str:
    glyph, word, rungs, _ = PRIORITY_META[priority]
    return f"{glyph}  {word}  {'▮' * rungs}{'▯' * (3 - rungs)}"


def _reading_label(text: str = "", *, muted: bool = False) -> QLabel:
    label = make_label(text, 12, obj="muted" if muted else None, wrap=True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


class StillnessGauge(QWidget):
    """Show reported stillness against the analysis threshold."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fraction = 0.0
        self._color = QColor(AMBER)
        self.setFixedHeight(8)
        self.setMinimumWidth(38)
        self.setAccessibleName("Stillness")

    def set_reading(self, still_s: float, priority: str) -> None:
        fraction = min(max(still_s / STILL_CRITICAL_S, 0.0), 1.0)
        color = QColor(PRIORITY_META[priority][3])
        if (fraction, color) != (self._fraction, self._color):
            self._fraction, self._color = fraction, color
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        track = QPainterPath()
        track.addRoundedRect(rect, 3, 3)
        painter.setBrush(QColor(SURFACE_2))
        painter.setPen(QPen(QColor(BORDER_SUBTLE), 1))
        painter.drawPath(track)
        if self._fraction:
            painter.setClipPath(track)
            painter.fillRect(QRectF(rect.x(), rect.y(), rect.width() * self._fraction, rect.height()), self._color)
        painter.end()


class CaseRowWidget(QFrame):
    """Keep a person's disclosure and widget identity while reports update."""

    def __init__(self, person_id: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.person_id = person_id
        self._signature = None
        self.setObjectName("caseRow")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(5)

        header = QHBoxLayout()
        header.setSpacing(8)
        self.badge = make_label("", 12, QFont.Weight.Bold, obj="caseBadge")
        header.addWidget(self.badge)
        header.addWidget(make_label(f"#{person_id}", 13, QFont.Weight.DemiBold, mono=True))
        # Experimental demo identity (identity.py): shown only when enrolled and matched.
        self.name = make_label("", 12, QFont.Weight.DemiBold, obj="muted")
        self.name.setToolTip("Demo identity (experimental): a camera match, not proof of who this is.")
        self.name.hide()
        header.addWidget(self.name)
        self.reading = _reading_label()
        header.addWidget(self.reading, 1)
        layout.addLayout(header)

        status = QHBoxLayout()
        status.setSpacing(8)
        self.down = make_label("", 11, QFont.Weight.DemiBold, mono=True)
        self.gauge = StillnessGauge()
        self.stillness = make_label("", 11, obj="muted")
        status.addWidget(self.down)
        status.addWidget(self.gauge, 1)
        status.addWidget(self.stillness)
        layout.addLayout(status)
        self.help = _reading_label(muted=True)
        layout.addWidget(self.help)

        self.disclosure = QPushButton("▸ Why this reading?")
        self.disclosure.setObjectName("caseLink")
        self.disclosure.setCheckable(True)
        self.disclosure.toggled.connect(self._toggle_details)
        layout.addWidget(self.disclosure)
        self.details = QWidget()
        detail_layout = QVBoxLayout(self.details)
        detail_layout.setContentsMargins(8, 0, 0, 4)
        detail_layout.setSpacing(5)
        self.explanation = _reading_label()
        detail_layout.addWidget(self.explanation)
        detail_layout.addWidget(_reading_label(_READING_FOOTER, muted=True))
        layout.addWidget(self.details)
        self.details.hide()

    def set_name(self, name: str | None) -> None:
        text = f"· {name}" if name and name != "Unknown" else ""
        if text != self.name.text():
            self.name.setText(text)
            self.name.setVisible(bool(text))

    def _toggle_details(self, expanded: bool) -> None:
        self.disclosure.setText("▾ Why this reading?" if expanded else "▸ Why this reading?")
        self.details.setVisible(expanded)

    def update_report(self, report: dict) -> None:
        priority = report["priority"]
        status = report.get("status", "watching")
        down = _seconds(report.get("down_s", 0))
        still = _seconds(report.get("still_s", 0))
        longest = _seconds(report.get("longest_still_s", 0))
        kind = report.get("fall_type", "unclear")
        pattern = report.get("pattern")
        descent = report.get("descent_s")
        type_note = report.get("type_note")
        borderline = report.get("borderline", False)
        moved = report.get("moved", False)
        helpers = tuple(report.get("helpers", ()))
        help_after = report.get("help_after_s")
        help_kind, nearby = self._help_state(report)
        signature = (priority, status, down, still, longest, kind, pattern,
                     descent, type_note, borderline, moved, helpers, help_after, help_kind, nearby,
                     *(report.get(key) for key in _SIGN_FIELDS))
        if signature == self._signature:
            return
        self._signature = signature

        self.badge.setText(_priority_text(priority))
        set_label_color(self.badge, PRIORITY_META[priority][3])
        type_label = _TYPE_LABELS.get(kind, _TYPE_LABELS["unclear"])
        self.reading.setText(GUI_PATTERN_LABEL.get(pattern, f"{type_label} (estimate)"))
        minutes, seconds = divmod(down, 60)
        self.down.setText(f"Down {minutes}:{seconds:02d}")
        current_still = still if status not in ("moving", "recovered") else 0
        stillness = (f"Still {current_still} of {STILL_CRITICAL_S:g} s"
                     if current_still or status == "still" else _STATUS_LABELS.get(status, "Watching"))
        self.stillness.setText(stillness)
        self.gauge.set_reading(current_still, priority)
        self.help.setText(_HELP_LABELS[help_kind] + (f" ({_ids(nearby)})" if nearby else ""))

        type_detail = f"Type estimate · {type_label}"
        if kind in ("sudden", "gradual") and descent is not None:
            type_detail += f" · {descent:.1f} s descent"
            if borderline:
                type_detail += " · Borderline"
        elif type_note:
            type_detail += f" · {type_note}"
        lines = [type_detail]
        signs = pattern_detail(report)
        if signs:
            lines.append(f"Signs · {signs}")
        movement = " · Movement seen after the fall" if moved and status != "moving" else ""
        lines.append(f"After the fall · {stillness} · Longest still {longest} s{movement}")
        if helpers or help_after is not None:
            helper_text = f" ({_ids(helpers)})" if helpers else ""
            timing = f" after {help_after:g} s" if help_after is not None else ""
            lines.append(f"Help · Reached them{timing}{helper_text}")
        if pattern == "chest":
            lines.append("A held phone or cup can look like a hand near the chest.")
        if kind == "unclear":
            lines.append("Starting from a seat or already low can make the descent hard to judge.")
        self.explanation.setText("\n".join(lines))

    @staticmethod
    def _help_state(report: dict) -> tuple[str, tuple[int, ...]]:
        if people := report.get("with_them"):
            return "with_them", tuple(people)
        if people := report.get("approaching"):
            return "approaching", tuple(people)
        if report.get("no_response"):
            return "no_response", ()
        if people := report.get("nearby"):
            return "nearby", tuple(people)
        return "alone", ()


class CasePanel(QFrame):
    open_log_requested = Signal()

    def __init__(self, motion: MotionController | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self._motion = motion
        self._rows: dict[int, CaseRowWidget] = {}
        self._order = ()
        self._summary = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)
        header = QHBoxLayout()
        header.addWidget(caption("Cases"))
        header.addStretch()
        self.count = make_label("Standby", 11, QFont.Weight.DemiBold, obj="chip")
        header.addWidget(self.count)
        layout.addLayout(header)
        self.meter = UrgencyMeter()
        layout.addWidget(self.meter)
        self.scale = QWidget()
        scale_layout = QHBoxLayout(self.scale)
        scale_layout.setContentsMargins(0, 0, 0, 0)
        for word in ("Check", "Urgent", "Critical"):
            label = make_label(word, 11, obj="muted")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            scale_layout.addWidget(label, 1)
        layout.addWidget(self.scale)
        self.scale.hide()
        self.reading = make_label("", 13, QFont.Weight.DemiBold)
        layout.addWidget(self.reading)
        self.reading.hide()
        self.estimate = _reading_label(_ESTIMATE, muted=True)
        layout.addWidget(self.estimate)
        self.estimate.hide()

        self._rows_layout = QVBoxLayout()
        self._rows_layout.setSpacing(8)
        layout.addLayout(self._rows_layout)
        self.last_event = QPushButton()
        self.last_event.setObjectName("caseLink")
        font = QFont(self.last_event.font())
        font.setPixelSize(11)
        self.last_event.setFont(font)
        self.last_event.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.last_event.clicked.connect(self.open_log_requested)
        layout.addWidget(self.last_event)
        self.last_event.hide()

    def update_cases(self, *, state: str, reports: dict[int, dict], current: dict | None,
                     priority: str | None, last_finished: dict | None, streak: int, leader_id: int,
                     names: dict[int, str] | None = None) -> None:
        """Display the current event and any recovery reports still sent by the worker."""
        current_ids = current["people"] if current is not None else ()
        watching = state in ("monitoring", "fall", "alarm")
        visible = [(pid, report) for pid, report in reports.items()
                   if watching and report.get("priority") in PRIORITY_META
                   and (pid in current_ids or report.get("status") == "recovered")]
        visible.sort(key=lambda case: (_PRIORITY_ORDER[case[1]["priority"]], case[0]))
        active = sum(reports.get(pid, {}).get("status") != "recovered" for pid in current_ids) if watching else 0
        priority = priority if watching and current is not None else None
        streak = streak if state == "monitoring" and current is None else 0
        last = None
        if current is None and state in ("idle", "monitoring") and last_finished:
            last = (last_finished["fall_detected_at"][11:16], last_finished["ended_at"][11:16],
                    last_finished["ended_by"])
        summary = (watching, active, priority, streak, leader_id if streak else 0, last)
        if summary != self._summary:
            self._summary = summary
            count = f"{active} active" if active or streak else "All clear" if watching else "Standby"
            self.count.setText(count)
            self.scale.setVisible(priority is not None)
            self.estimate.setVisible(priority is not None)
            reading, color = "", TEXT
            if priority is not None:
                self.meter.set_priority(priority, self._motion)
                reading, color = _priority_text(priority), PRIORITY_META[priority][3]
            else:
                self.meter.set_streak(streak, self._motion)
                if streak:
                    who = f" · #{leader_id}" if leader_id else ""
                    reading = f"Possible fall{who} · {streak} of {CONSECUTIVE_FRAMES} frames"
                    color = AMBER
            self.reading.setText(reading)
            self.reading.setVisible(bool(reading))
            set_label_color(self.reading, color)
            text = f"Last event {last[0]} → {last[1]} · {last[2]} · Fall log ›" if last else ""
            self.last_event.setText(text)
            self.last_event.setToolTip(text)
            self.last_event.setVisible(last is not None)

        order = tuple(pid for pid, _ in visible)
        if order != self._order:
            for pid in self._rows.keys() - set(order):
                row = self._rows.pop(pid)
                self._rows_layout.removeWidget(row)
                row.hide()
                row.deleteLater()
            for index, pid in enumerate(order):
                row = self._rows.get(pid)
                if row is None:
                    row = self._rows[pid] = CaseRowWidget(pid, self)
                    self._rows_layout.insertWidget(index, row)
                    row.show()
                elif self._rows_layout.indexOf(row) != index:
                    self._rows_layout.removeWidget(row)
                    self._rows_layout.insertWidget(index, row)
            self._order = order
        for pid, report in visible:
            self._rows[pid].update_report(report)
            self._rows[pid].set_name((names or {}).get(pid))
