"""The Case Desk view of the device's existing fall log."""
from collections import Counter

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QButtonGroup, QStyle, QStyledItemDelegate, QStyleOptionViewItem

from .common import *  # shared Qt imports, constants, and helpers
from .falllog import FallLog

_EMPTY_TEXT = "No events logged on this device yet. Events appear here after a confirmed fall-like posture."
_FILTER_EMPTY_TEXT = "No events match this priority filter."
_DETAIL_PROMPT = "Select an event to inspect location, alarm times, stillness, and pattern signs."


def _value(row: dict, key: str, unit: str = "") -> str:
    value = row.get(key)
    return f"{value}{unit}" if value not in (None, "") else "—"


def _ids(row: dict, key: str) -> str:
    return ", ".join(f"#{person_id}" for person_id in (row.get(key) or "").split(";") if person_id) or "—"


class _PriorityDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        tone = index.data(Qt.ItemDataRole.UserRole)
        if not tone:
            super().paint(painter, option, index)
            return
        cell = QStyleOptionViewItem(option)
        self.initStyleOption(cell, index)
        text, cell.text = cell.text, ""
        style = cell.widget.style() if cell.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, cell, painter, cell.widget)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(cell.font)
        badge = QRectF(cell.rect).adjusted(8, 6, -8, -6)
        badge.setWidth(min(badge.width(), cell.fontMetrics.horizontalAdvance(text) + 16))
        tint = QColor(tone)
        tint.setAlpha(42)
        border = QColor(tone)
        border.setAlpha(125)
        painter.setPen(QPen(border, 1))
        painter.setBrush(tint)
        painter.drawRoundedRect(badge, 5, 5)
        painter.setPen(QColor(tone))
        text = cell.fontMetrics.elidedText(text, Qt.TextElideMode.ElideRight, max(0, int(badge.width()) - 8))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()


class FallLogDialog(QDialog):
    """Filter the recorded history and show any ongoing event above it."""

    cleared = Signal()
    COLUMNS = ("Time", "Priority", "Type", "Pattern", "Duration", "Help", "Ended by")
    PRIORITY_COLUMN = 1
    PATTERN_COLUMN = 3

    def __init__(self, log: FallLog, parent=None):
        super().__init__(parent)
        self.log = log
        self._priority_filter = None
        self._history = []
        self._visible = []
        self._detail_signature = None
        title_text = f"Fall log · {log.device}"
        self.setWindowTitle(title_text)
        self.resize(1120, 690)
        self.setMinimumWidth(680)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        header = QHBoxLayout()
        heading = QVBoxLayout()
        heading.setSpacing(3)
        title = make_label(title_text, 22, QFont.Weight.DemiBold, obj="dialogTitle")
        title.setTextFormat(Qt.TextFormat.PlainText)
        heading.addWidget(title)
        self.summary = make_label("", 12, obj="subtitle", wrap=True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        heading.addWidget(self.summary)
        header.addLayout(heading, 1)
        folder = QPushButton("Open log file location")
        folder.setToolTip(str(self.log.path))
        folder.clicked.connect(self.open_folder)
        header.addWidget(folder, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)

        filters = QHBoxLayout()
        filters.setSpacing(6)
        filters.addWidget(caption("Priority"))
        self._filter_group = QButtonGroup(self)
        self.filter_buttons = {}
        for priority in (None, "critical", "urgent", "check", "recovered"):
            if priority is None:
                label, text, tone = "All", "All", TEXT
            else:
                glyph, word, _, tone = PRIORITY_META[priority]
                label = word.capitalize()
                text = f"{glyph} {label}"
            chip = QPushButton(text)
            chip.setObjectName("logFilter")
            chip.setAccessibleName(label)
            chip.setStyleSheet(f"QPushButton {{ color: {tone}; }}")
            chip.setCheckable(True)
            self._filter_group.addButton(chip)
            chip.clicked.connect(lambda _checked=False, key=priority: self._set_filter(key))
            filters.addWidget(chip)
            self.filter_buttons[priority] = chip
        self.filter_buttons[None].setChecked(True)
        self.filter_buttons["recovered"].setToolTip("Recovered events and events that ended with Got up.")
        filters.addStretch()
        layout.addLayout(filters)

        self.error_bar = QFrame()
        self.error_bar.setObjectName("logError")
        error_layout = QHBoxLayout(self.error_bar)
        error_layout.setContentsMargins(12, 6, 8, 6)
        self.error_text = make_label("", 13, wrap=True)
        self.error_text.setTextFormat(Qt.TextFormat.PlainText)
        error_layout.addWidget(self.error_text, 1)
        self.retry_button = QPushButton("Retry")
        self.retry_button.clicked.connect(lambda: self.refresh(retry=True))
        error_layout.addWidget(self.retry_button)
        self.error_bar.hide()
        layout.addWidget(self.error_bar)

        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(36)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.table.setAlternatingRowColors(True)
        self.table.setItemDelegateForColumn(self.PRIORITY_COLUMN, _PriorityDelegate(self.table))
        table_header = self.table.horizontalHeader()
        table_header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        table_header.setStretchLastSection(True)
        for column, width in enumerate((146, 138, 122, 270, 88, 174, 134)):
            self.table.setColumnWidth(column, width)
        self.table.itemSelectionChanged.connect(self._refresh_detail)
        layout.addWidget(self.table, 1)

        self.empty = make_label("", 13, obj="subtitle", wrap=True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty)
        layout.addWidget(self._build_detail())

        buttons = QHBoxLayout()
        self.clear_button = QPushButton("Clear log…")
        self.clear_button.setToolTip("Remove all recorded falls from this list (a backup copy is kept)")
        self.clear_button.clicked.connect(self.clear_log)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons.addWidget(self.clear_button)
        buttons.addStretch()
        buttons.addWidget(close)
        layout.addLayout(buttons)

        # Keeps the duration of an ongoing fall ticking while the window is open.
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._tick)
        self.refresh()

    def _build_detail(self) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)
        layout.addWidget(caption("Event details"))
        self.detail_prompt = make_label(_DETAIL_PROMPT, 12, obj="muted", wrap=True)
        layout.addWidget(self.detail_prompt)
        self.detail_body = QWidget()
        grid = QGridLayout(self.detail_body)
        grid.setContentsMargins(0, 2, 0, 2)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self.detail_fields = {}
        groups = ("Event", "Local alarm", "After the fall", "Location", "Help", "Pattern signs")
        for index, title in enumerate(groups):
            group = QVBoxLayout()
            group.setSpacing(3)
            group.setAlignment(Qt.AlignmentFlag.AlignTop)
            group.addWidget(caption(title))
            label = make_label("", 12, wrap=True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            group.addWidget(label)
            grid.addLayout(group, index // 2, index % 2)
            self.detail_fields[title] = label
        self.detail_body.hide()
        layout.addWidget(self.detail_body)
        return card

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    @Slot()
    def _tick(self):
        if self.log.current is not None:
            self._update_view()
        elif self._visible and self._visible[0][2]:
            self.refresh()

    def _set_filter(self, priority: str | None) -> None:
        if priority != self._priority_filter:
            self._priority_filter = priority
            self._update_view()

    def refresh(self, *, retry: bool = False) -> None:
        # FallLog reports failures but keeps the message after a successful read.
        if retry and (self.log.last_error or "").startswith("Could not read the fall log:"):
            self.log.last_error = None
        try:
            rows = self.log.rows()
        except UnicodeError as error:
            self.log.last_error = f"Could not read the fall log: {error}"
            rows = []
        counts = Counter()
        history = []
        # Count duplicate keys oldest-first so prepending a new event preserves the selection.
        for row in reversed(rows):
            identity = tuple(row.get(key) for key in ("fall_detected_at", "ended_at", "utc_offset", "person_ids"))
            counts[identity] += 1
            history.append((("recorded", identity, counts[identity]), row, False))
        self._history = list(reversed(history))
        self._update_view()

    def _live_row(self) -> dict:
        current = self.log.current
        start = current["start"]
        offset = start.strftime("%z")
        stamp = lambda moment: moment.strftime("%Y-%m-%d %H:%M:%S") if moment else ""
        return {
            "fall_detected_at": stamp(start),
            "ended_at": "Ongoing",
            "utc_offset": f"{offset[:3]}:{offset[3:]}" if offset else "",
            "duration": format_duration(self.log.ongoing_seconds()),
            **self._location_fields(current["location"]),
            "alarm_after_seconds": current["alarm_after"],
            "alarm_rang_at": stamp(current["alarm_rang"]),
            "alarm_silenced_at": stamp(current["alarm_silenced"]),
            "person_ids": ";".join(str(i) for i in sorted(current["people"])),
            "after_fall": FallLog.after_fall_text(current),
            "longest_still_seconds": f"{current['longest_still']:.0f}",
            "no_movement_alert_at": stamp(current["critical_at"]),
            "people_nearby": ";".join(str(i) for i in sorted(current["nearby"])),
            "helped_by": ";".join(str(i) for i in current["helpers"]),
            "help_after_seconds": (f"{current['help_after']:.0f}" if current["help_after"] is not None else ""),
            **FallLog.type_fields(current),
            "priority": self.log.priority_now(),
        }

    def _matches_filter(self, row: dict) -> bool:
        return (self._priority_filter is None or row.get("priority") == self._priority_filter
                or (self._priority_filter == "recovered" and row.get("ended_by") == "Got up"))

    def _update_view(self) -> None:
        saved = [entry for entry in self._history if self._matches_filter(entry[1])]
        entries = saved
        if self.log.current is not None:
            entries = [(("live", self.log.current["start"]), self._live_row(), True), *saved]
        self._sync_table(entries)

        filtering = self._priority_filter is not None
        live = bool(entries and entries[0][2])
        count = len(self._history)
        summary = f"{count} recorded event{'s' if count != 1 else ''}"
        if live:
            summary += " · 1 live"
        matched = len(saved) + int(live and self._matches_filter(entries[0][1]))
        if filtering:
            summary += f" · {matched} matching"
        self.summary.setText(summary)
        error = self.log.last_error or ""
        self.error_text.setText(error)
        self.error_bar.setVisible(bool(error))
        filter_empty = filtering and not matched and bool(self._history or live)
        self.empty.setText(_FILTER_EMPTY_TEXT if filter_empty else _EMPTY_TEXT)
        self.empty.setVisible(not error and (filter_empty or not entries))
        self.table.setVisible(bool(entries))
        self.clear_button.setEnabled(bool(self._history))

    def _selected_index(self) -> int | None:
        selected = self.table.selectionModel().selectedRows()
        return selected[0].row() if selected else None

    def _sync_table(self, entries: list) -> None:
        if entries == self._visible:
            return
        previous = self._visible
        self._visible = entries
        old_keys = [key for key, _, _ in previous]
        new_keys = [key for key, _, _ in entries]
        if old_keys == new_keys:
            for index, (entry, old) in enumerate(zip(entries, previous)):
                if entry != old:
                    self._write_row(index, entry[1], entry[2])
        else:
            index = self._selected_index()
            selected = old_keys[index] if index is not None and index < len(old_keys) else None
            x = self.table.horizontalScrollBar().value()
            y = self.table.verticalScrollBar().value()
            with QSignalBlocker(self.table.selectionModel()):
                self.table.clearSelection()
                self.table.setRowCount(len(entries))
                for index, (_, row, ongoing) in enumerate(entries):
                    self._write_row(index, row, ongoing)
                if selected in new_keys:
                    self.table.selectRow(new_keys.index(selected))
            self.table.horizontalScrollBar().setValue(x)
            self.table.verticalScrollBar().setValue(y)
        self._refresh_detail()

    def _write_row(self, index: int, row: dict, ongoing: bool) -> None:
        timestamp = row.get("fall_detected_at") or ""
        shown_time = timestamp[:16] or "—"
        if ongoing:
            shown_time = f"● LIVE · {timestamp[11:16]}"
        priority = PRIORITY_META.get(row.get("priority"))
        values = (
            shown_time, f"{priority[0]} {priority[1]}" if priority else "—",
            FallLog.type_text({"fall_type": row.get("fall_type"), "descent_seconds": row.get("descent_seconds")}),
            GUI_PATTERN_LABEL.get(row.get("fall_pattern"), "—"),
            _value(row, "duration"), FallLog.help_text(row), _value(row, "ended_by"),
        )
        for column, text in enumerate(values):
            item = self.table.item(index, column)
            if item is None:
                item = QTableWidgetItem()
                self.table.setItem(index, column, item)
            item.setText(text)
            item.setToolTip(timestamp if column == 0 else text)
            if ongoing:
                item.setBackground(QColor(SURFACE_RAISED))
            else:
                item.setData(Qt.ItemDataRole.BackgroundRole, None)
            tone = priority[3] if column == self.PRIORITY_COLUMN and priority else None
            item.setData(Qt.ItemDataRole.UserRole, tone)
            if tone or (ongoing and column == 0):
                item.setForeground(QColor(tone or ACCENT))
            else:
                item.setData(Qt.ItemDataRole.ForegroundRole, None)

    def _refresh_detail(self) -> None:
        index = self._selected_index()
        entry = self._visible[index] if index is not None and index < len(self._visible) else None
        if entry == self._detail_signature:
            return
        self._detail_signature = entry
        if entry is None:
            self.detail_body.hide()
            self.detail_prompt.show()
            return
        _, row, _ = entry
        coordinates = "—"
        if row.get("latitude") not in (None, "") and row.get("longitude") not in (None, ""):
            coordinates = f"{row['latitude']}, {row['longitude']}"
        groups = {
            "Event": [f"Start  {_value(row, 'fall_detected_at')}", f"End  {_value(row, 'ended_at')}",
                      f"UTC offset  {_value(row, 'utc_offset')}   ·   People  {_ids(row, 'person_ids')}"],
            "Local alarm": [f"Delay  {_value(row, 'alarm_after_seconds', ' s')}",
                            f"Rang  {_value(row, 'alarm_rang_at')}", f"Silenced  {_value(row, 'alarm_silenced_at')}"],
            "After the fall": [_value(row, "after_fall"),
                               f"Longest still  {_value(row, 'longest_still_seconds', ' s')}",
                               f"No-movement alert  {_value(row, 'no_movement_alert_at')}"],
            "Location": [coordinates, f"Accuracy  {_value(row, 'accuracy_m', ' m')}",
                         f"Source  {_value(row, 'location_source')}"],
            "Help": [f"Nearby  {_ids(row, 'people_nearby')}   ·   Helped by  {_ids(row, 'helped_by')}",
                     f"Help arrived after  {_value(row, 'help_after_seconds', ' s')}"],
            "Pattern signs": [_value(row, "pattern_signs")],
        }
        for title, lines in groups.items():
            label = self.detail_fields[title]
            detail = "\n".join(lines)
            label.setMinimumHeight(label.fontMetrics().lineSpacing() * (detail.count("\n") + 1))
            label.setText(detail)
        self.detail_prompt.hide()
        self.detail_body.show()

    @Slot()
    def clear_log(self):
        count = len(self.log.rows())
        if not count or not self._confirm_clear(count):
            return
        backup = self.log.clear()
        self.refresh()
        if backup is not None:
            self.summary.setText(self.summary.text() + f"\nCleared. Backup: {backup}")
        self.cleared.emit()

    def _confirm_clear(self, count: int) -> bool:
        """Ask before clearing; Cancel is the default button."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Clear fall log")
        box.setText(f"Clear all {count} recorded fall{'s' if count != 1 else ''} from this log?")
        details = ("The list will start empty. A backup copy is kept in "
                   "runtime/logs/falls/cleared/ in case you need it later.")
        if self.log.current is not None:
            details += " The fall being detected now is not affected; it is logged when it ends."
        box.setInformativeText(details)
        clear = box.addButton("Clear log", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        return box.clickedButton() is clear

    @staticmethod
    def _location_fields(location):
        if location is None:
            return {"latitude": "", "longitude": "", "accuracy_m": "", "location_source": "unavailable"}
        lat, lon, accuracy, source = location
        return {"latitude": f"{lat}", "longitude": f"{lon}",
                "accuracy_m": f"{accuracy:.0f}" if accuracy else "", "location_source": source}

    @Slot()
    def open_folder(self):
        FALL_LOG_DIR.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(FALL_LOG_DIR)))

