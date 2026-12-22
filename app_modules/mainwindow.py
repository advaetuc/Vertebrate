"""MainWindow class."""
from PySide6.QtGui import QKeySequence, QScreen, QShortcut
from PySide6.QtWidgets import QAbstractSpinBox, QGraphicsOpacityEffect, QPlainTextEdit, QTextEdit

from .common import *  # shared Qt imports, constants, and helpers
from .alarmring import AlarmRing
from .alarmsound import AlarmSound
from .camerathread import CameraThread
from .caregivers import (
    CaregiverDialog, DiscordNotifier, caregiver_config_problem, caregiver_embed, notification_embed, video_embed,
)
from .casepanel import CasePanel
from .diagnostics import DiagnosticsPopover
from .fallanalysis import HISTORY_SECONDS, PRIORITY_STYLE
from .falllog import FallLog
from .identity import FaceModels, IdentityControl, ProfileStore, models_missing
from .identitydialog import IdentityDialog
from .notifypolicy import NotifyPlanner, NotifySnapshot
from .recorder import (RECORD_INTERVAL_RANGE, RECORD_INTERVAL_S, RECORDINGS_DIR, ClipMatcher, FallRecorder,
                       cache_size, clear_cache)
from .falllogdialog import FallLogDialog
from .focusrail import FocusRail
from .locationfeed import LocationFeed
from .logomark import LogoMark
from .motion import BASE, MotionController
from .stattile import StatTile
from .videoview import VideoView


class _CollapsibleCard(QFrame):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("card")
        self._title = title
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 12)
        layout.setSpacing(4)
        self.toggle = QPushButton()
        self.toggle.setObjectName("caseLink")
        self.toggle.setAccessibleName(title)
        self.toggle.setCheckable(True)
        self.toggle.toggled.connect(self._set_expanded)
        layout.addWidget(self.toggle)
        self.summary = make_label("", 12, obj="muted")
        layout.addWidget(self.summary)
        self.body = QWidget()
        self.content = QVBoxLayout(self.body)
        self.content.setContentsMargins(4, 2, 4, 4)
        self.content.setSpacing(8)
        layout.addWidget(self.body)
        self._set_expanded(False)

    def _set_expanded(self, expanded: bool) -> None:
        title = self._title.replace("&", "&&")
        self.toggle.setText(f"{'▾' if expanded else '▸'}  {title}")
        self.summary.setVisible(not expanded)
        self.body.setVisible(expanded)


class _StatusBanner(QFrame):
    """Paint the fixed banner surface and badge independently of its copy."""

    def __init__(self):
        super().__init__()
        self.appearance = ("idle", None)
        self.setFixedHeight(76)

    def set_appearance(self, state: str, priority: str | None) -> bool:
        appearance = state, priority
        if appearance == self.appearance:
            return False
        self.appearance = appearance
        inset = 62 if state in ("fall", "alarm", "error") else 18
        self.layout().setContentsMargins(inset, 6, 12, 6)
        self.update()
        return True

    def paintEvent(self, event):
        state, priority = self.appearance
        glyph, tone = "", BORDER_SUBTLE
        if state == "fall":
            glyph, _, _, tone = PRIORITY_META[priority]
        elif state == "alarm":
            tone = DANGER
        elif state == "error":
            glyph, tone = "!", DANGER

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        surface = QPainterPath()
        surface.addRoundedRect(rect, 12, 12)
        painter.fillPath(surface, QColor(DANGER_DEEP if state == "alarm" else SURFACE))
        if state == "fall":
            tint = QColor(tone)
            tint.setAlpha(32)
            painter.fillPath(surface, tint)
        painter.setPen(QPen(QColor(tone), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(surface)

        if glyph or state == "alarm":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(tone))
            painter.drawRoundedRect(QRectF(1, 12, 4, rect.height() - 24), 2, 2)
            badge = QRectF(16, rect.center().y() - 17, 34, 34)
            painter.setBrush(QColor(BG if state == "alarm" else tone))
            painter.drawRoundedRect(badge, 9, 9)
            if state == "alarm":
                paint_speaker(painter, badge.adjusted(7, 7, -7, -7), QColor("#FFFFFF"))
            else:
                font = QFont(QApplication.font())
                font.setPixelSize(20)
                font.setWeight(QFont.Weight.Bold)
                painter.setFont(font)
                painter.setPen(QColor(BG))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, glyph)
        painter.end()


class MainWindow(QMainWindow):
    MIN_WIDTH = 960
    COMPACT_BREAKPOINT = 920
    VIDEO_WAIT_EXTRA_S = 90  # an end-of-fall message waits at most interval + this for its video
    # A finished fall video (recorder.FallRecorder.on_clip, emitted from its compressor
    # thread; delivered queued to the GUI thread).
    clip_ready = Signal(object)

    def __init__(self):
        super().__init__()
        self.worker = None
        self._stopping = False
        self._closing = False
        self._error = None
        self._state = None
        self._state_detail = None
        self._manual_focus = False
        self._layout_screen = None
        self._people = 0
        self._leader_id = 0  # person closest to a confirmed fall (0 = none)
        self._evidence = 0   # that person's fallen-posture frames so far (0..CONSECUTIVE_FRAMES)
        self._aftermath = {}  # {person ID: post-fall report} from the camera thread
        self._planners: dict[int, NotifyPlanner] = {}  # one per person in the ongoing fall (notifypolicy)
        self._frame_times = deque(maxlen=30)
        self._detect_fps = None  # frames the detector processes per second (camera thread)
        self._falls_today = 0
        self.location = LocationFeed(self)
        self.fall_log = FallLog(device_name())
        self.log_dialog = None
        self.alarm = AlarmSound(self)
        self.settings = QSettings("Vertebrate", "Vertebrate")  # per-user, per-device preferences
        self.motion = MotionController(self)
        # Experimental demo identities (identity.py): local profiles, the on/off
        # switch the camera thread reads, and the latest labels for the Cases list.
        self.identity_store = ProfileStore()
        self.identity_control = IdentityControl(self._setting_bool("identity/enabled", False),
                                                self.identity_store.snapshot())
        self._identity_labels: dict[int, str] = {}
        self._identity_status: dict | None = None
        self._identity_latest = None  # the latest IdentityResult while names are on
        # {person ID: {"name", "state", "evidence_age_s", "sent"}} bound when that
        # person's fall is confirmed; text for the banner, Cases, alert and log only.
        self._fall_identities: dict[int, dict] = {}
        self.identity_dialog = None
        self.notifier = DiscordNotifier(self.settings, self)  # caregiver alerts (off until set up)
        self.notifier.result.connect(self.notification_result)
        # Fall video (recorder.py): the recorder of the current or last camera session,
        # end-of-fall messages waiting for their video, and clips still uploading.
        self.recorder: FallRecorder | None = None
        self._clip_matcher = ClipMatcher()
        self._sending_clips: set[str] = set()
        self._last_fall = {"people": set(), "location": None}
        self.clip_ready.connect(self.on_clip_ready)
        self.video_timer = QTimer(self)
        self.video_timer.setInterval(1000)
        self.video_timer.timeout.connect(self._release_expired_messages)
        self._last_notice = None  # time, delivery state, detail, and kind of the latest receipt
        self.setWindowTitle("Vertebrate · Fall Monitor")
        self.resize(1360, 860)
        self.setMinimumSize(self.MIN_WIDTH, 600)

        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(28, 18, 28, 16)
        outer.setSpacing(18)
        outer.addWidget(self._build_header())
        body = QHBoxLayout()
        body.setSpacing(20)
        body.addLayout(self._build_main(), 1)
        self.sidebar = self._build_sidebar()
        self.focus_rail = FocusRail()
        self.focus_rail.hide()
        body.addWidget(self.sidebar)
        body.addWidget(self.focus_rail)
        outer.addLayout(body, 1)
        footer = make_label(f"{LOCAL_DEMO_FOOTER}  ·  Caregiver alerts are optional.",
                            12, obj="caption")
        outer.addWidget(footer)
        self.setCentralWidget(root)
        self.setStyleSheet(STYLESHEET)

        self.start_button.clicked.connect(self.start_camera)
        self.stop_button.clicked.connect(self.stop_camera)
        self.log_button.clicked.connect(self.open_log)
        self.silence_button.clicked.connect(self.silence_alarm)
        self.retry_button.clicked.connect(self.start_camera)
        self.inline_silence_button.clicked.connect(self.silence_alarm)
        self.focus_rail.expand_button.clicked.connect(self.toggle_focus_mode)
        self.focus_rail.camera_button.clicked.connect(self._toggle_monitoring)
        self.focus_rail.silence_button.clicked.connect(self._silence_if_ringing)
        self.focus_rail.log_button.clicked.connect(self.open_log)
        self.alarm_delay.valueChanged.connect(self.alarm_delay_changed)
        self._setup_shortcuts()
        self.stop_timer = QTimer(self)
        self.stop_timer.setSingleShot(True)
        self.stop_timer.setInterval(5000)
        self.stop_timer.timeout.connect(self.stop_timeout)
        # Checks the ongoing fall against the alarm delay independently of frame rate.
        self.alarm_timer = QTimer(self)
        self.alarm_timer.setInterval(250)
        self.alarm_timer.timeout.connect(self.check_alarm)
        self.clock_timer = QTimer(self)  # header clock, location card, stats decay
        self.clock_timer.setInterval(1000)
        self.clock_timer.timeout.connect(self.tick)
        self.clock_timer.start()

        self.update_log_button()
        self.refresh_caregiver_card()
        self.alarm_delay_changed(self.alarm_delay.value(), save=False)
        self.set_state("idle")
        self.tick()

    # -- layout --------------------------------------------------------------
    def _build_header(self) -> QFrame:
        header = QFrame()
        header.setObjectName("header")
        row = QHBoxLayout(header)
        row.setContentsMargins(0, 0, 0, 16)
        row.setSpacing(14)
        row.addWidget(LogoMark())
        names = QVBoxLayout()
        names.setSpacing(1)
        names.addWidget(make_label("VERTEBRATE", 18, QFont.Weight.Bold, spacing=3.0))
        names.addWidget(make_label("Fall-posture monitoring", 12, obj="muted"))
        row.addLayout(names)
        row.addStretch()
        device = make_label(self.fall_log.device, 12, obj="chip")
        device.setToolTip("This device. Its fall log and alarm setting are kept separately.")
        row.addWidget(device)
        self.identity_chip = make_label("ID on", 12, QFont.Weight.DemiBold, obj="chip")
        self.identity_chip.setAccessibleName("Demo identity matching is on")
        self.identity_chip.setToolTip("Demo identity matching is on (experimental). Names show only in this window.")
        self.identity_chip.setVisible(self.identity_control.snapshot()[0])
        row.addWidget(self.identity_chip)
        self.clock_label = make_label("", 13, mono=True, obj="muted")
        row.addWidget(self.clock_label)
        row.addSpacing(4)
        self.pill = make_label("", 12, QFont.Weight.Bold, spacing=1.0)
        row.addWidget(self.pill)
        self.diagnostics_button = QPushButton("⚙")
        self.diagnostics_button.setObjectName("step")
        self.diagnostics_button.setAccessibleName("Diagnostics")
        self.diagnostics_button.setToolTip("Diagnostics")
        self.diagnostics = DiagnosticsPopover(self.motion, self)
        self.diagnostics_button.clicked.connect(self._open_diagnostics)
        row.addWidget(self.diagnostics_button)
        self.focus_button = QPushButton("◧")
        self.focus_button.setObjectName("focusToggle")
        self.focus_button.setCheckable(True)
        self.focus_button.setAccessibleName("Focus mode")
        self.focus_button.setToolTip("Focus mode (F)")
        self.focus_button.clicked.connect(self.toggle_focus_mode)
        row.addWidget(self.focus_button)
        return header

    @Slot()
    def _open_diagnostics(self) -> None:
        self.diagnostics.open_at(self.diagnostics_button)

    def _build_main(self) -> QVBoxLayout:
        column = QVBoxLayout()
        column.setSpacing(14)

        self.banner = _StatusBanner()
        banner = QHBoxLayout(self.banner)
        banner.setContentsMargins(18, 6, 12, 6)
        banner.setSpacing(12)
        banner_copy = QWidget()
        banner_copy.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        texts = QVBoxLayout(banner_copy)
        texts.setContentsMargins(0, 0, 0, 0)
        texts.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        texts.setSpacing(1)
        self.banner_title = make_label("", 17, QFont.Weight.Bold)
        self.banner_detail = make_label("", 12, wrap=True)
        for label in (self.banner_title, self.banner_detail):
            label.setTextFormat(Qt.TextFormat.PlainText)
        texts.addWidget(self.banner_title)
        texts.addWidget(self.banner_detail)
        self.banner_opacity = QGraphicsOpacityEffect(banner_copy)
        self.banner_opacity.setOpacity(1.0)
        banner_copy.setGraphicsEffect(self.banner_opacity)
        self.silence_button = QPushButton("Silence alarm")
        self.silence_button.setObjectName("silence")
        self.silence_button.setAccessibleName("Silence alarm")
        self.silence_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.silence_button.setVisible(False)
        self.retry_button = QPushButton("Retry")
        self.retry_button.setObjectName("primary")
        self.retry_button.setAccessibleName("Retry")
        self.retry_button.hide()
        banner.addWidget(banner_copy, 1)
        banner.addWidget(self.silence_button)
        banner.addWidget(self.retry_button)
        column.addWidget(self.banner)

        card = QFrame()
        card.setObjectName("card")
        inner = QVBoxLayout(card)
        inner.setContentsMargins(16, 14, 16, 16)
        inner.setSpacing(12)
        top = QHBoxLayout()
        top.addWidget(caption("Live view"))
        top.addStretch()
        top.addWidget(make_label("Camera 0  ·  YOLO11n pose  ·  on-device CPU", 12, obj="muted"))
        inner.addLayout(top)
        self.video = VideoView()
        self.video.setMinimumSize(448, 260)
        self.video.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        inner.addWidget(self.video, 1)
        column.addWidget(card, 1)

        controls = QHBoxLayout()
        controls.setSpacing(10)
        self.start_button = QPushButton("Start monitoring")
        self.start_button.setObjectName("primary")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("ghost")
        self.stop_button.setEnabled(False)
        self.log_button = QPushButton("Fall log")
        self.log_button.setObjectName("ghost")
        self.log_button.setToolTip(f"Falls recorded on {self.fall_log.device}")
        for button in (self.start_button, self.stop_button, self.log_button):
            button.setAccessibleName(button.text())
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        controls.addStretch()
        controls.addWidget(self.log_button)
        column.addLayout(controls)
        return column

    def _card(self, title: str):
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 18)
        layout.setSpacing(12)
        layout.addWidget(caption(title))
        return card, layout

    def _build_sidebar(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(360)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setStyleSheet("background: transparent;")
        inner = QWidget()
        inner.setObjectName("sideInner")
        column = QVBoxLayout(inner)
        column.setContentsMargins(0, 0, 8, 0)
        column.setSpacing(14)

        self.status_card = QFrame()
        self.status_card.setObjectName("statusCard")
        status = QVBoxLayout(self.status_card)
        status.setContentsMargins(18, 16, 18, 18)
        status.setSpacing(6)
        status.addWidget(caption("Status"))
        self.status_title = make_label("", 26, QFont.Weight.Bold)
        self.status_detail = make_label("", 13, obj="muted", wrap=True)
        status.addWidget(self.status_title)
        status.addWidget(self.status_detail)
        column.addWidget(self.status_card)

        self.case_panel = CasePanel(self.motion)
        self.case_panel.setAccessibleName("Cases")
        self.case_panel.open_log_requested.connect(self.open_log)
        column.addWidget(self.case_panel)

        column.addWidget(self._build_alarm_card())
        column.addWidget(self._build_caregiver_card())
        column.addWidget(self._build_video_card())
        column.addWidget(self._build_identity_card())
        column.addWidget(self._build_stats_card())
        column.addStretch()
        scroll.setWidget(inner)
        return scroll

    def _build_alarm_card(self) -> QFrame:
        card, layout = self._card("Local alarm")
        control = QHBoxLayout()
        control.setSpacing(14)
        self.alarm_ring = AlarmRing()
        control.addWidget(self.alarm_ring)
        setting = QVBoxLayout()
        setting.setSpacing(4)
        setting.addWidget(make_label("Ring if fallen for", 13))
        row = QHBoxLayout()
        row.setSpacing(8)
        minus = QPushButton("−")
        plus = QPushButton("+")
        minus.setAccessibleName("Decrease local alarm delay")
        plus.setAccessibleName("Increase local alarm delay")
        self.alarm_delay = QSpinBox()
        self.alarm_delay.setAccessibleName("Local alarm delay in seconds")
        self.alarm_delay.setRange(0, ALARM_MAX_S)
        self.alarm_delay.setSingleStep(5)
        self.alarm_delay.setSuffix(" s")
        self.alarm_delay.setSpecialValueText("Off")  # shown at 0
        self.alarm_delay.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.alarm_delay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.alarm_delay.setToolTip("Seconds a fall may last before the siren rings. 0 turns the alarm off.")
        try:
            saved = int(self.settings.value("alarm_after_s", ALARM_DEFAULT_S))
        except (TypeError, ValueError):
            saved = ALARM_DEFAULT_S
        self.alarm_delay.setValue(min(max(saved, 0), ALARM_MAX_S))
        for button, steps in ((minus, -1), (plus, 1)):
            button.setObjectName("step")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setAutoRepeat(True)
            button.clicked.connect(lambda _checked=False, s=steps: self.alarm_delay.stepBy(s))
        row.addWidget(minus)
        row.addWidget(self.alarm_delay)
        row.addWidget(plus)
        row.addStretch()
        setting.addLayout(row)
        control.addLayout(setting, 1)
        layout.addLayout(control)
        self.alarm_hint = make_label("", 12, obj="muted", wrap=True)
        layout.addWidget(self.alarm_hint)
        self.inline_silence_button = QPushButton("Silence alarm")
        self.inline_silence_button.setObjectName("silence")
        self.inline_silence_button.setAccessibleName("Silence alarm")
        self.inline_silence_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.inline_silence_button.hide()
        layout.addWidget(self.inline_silence_button)
        return card

    def _build_caregiver_card(self) -> QFrame:
        self.caregiver_card = _CollapsibleCard("Caregiver alerts")
        layout = self.caregiver_card.content
        self.care_status = make_label("", 15, QFont.Weight.DemiBold)
        self.care_detail = make_label("", 12, obj="muted", wrap=True)
        self.care_receipt = make_label("", 12, QFont.Weight.DemiBold, obj="receipt")
        self.care_receipt.hide()
        self.care_button = QPushButton("Set up Discord…")
        self.care_button.setObjectName("ghost")
        self.care_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.care_button.clicked.connect(self.open_caregivers)
        layout.addWidget(self.care_status)
        layout.addWidget(self.care_detail)
        layout.addWidget(self.care_receipt, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self.care_button)
        return self.caregiver_card

    def _build_video_card(self) -> QFrame:
        self.video_card = _CollapsibleCard("Fall video")
        layout = self.video_card.content
        self.video_toggle = QCheckBox("Record and send fall video")
        self.video_toggle.setAccessibleName("Record and send fall video")
        self.video_toggle.setToolTip("Records in segments; keeps only those with a fall, compresses them and "
                                     "sends them to Discord. Segments without a fall are deleted.")
        self.video_toggle.setChecked(self._setting_bool("video/enabled", True))
        self.video_toggle.toggled.connect(self._video_settings_changed)
        layout.addWidget(self.video_toggle)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(make_label("Recording interval", 13))
        self.video_interval = QSpinBox()
        self.video_interval.setAccessibleName("Recording interval in seconds")
        self.video_interval.setRange(*RECORD_INTERVAL_RANGE)
        self.video_interval.setSingleStep(5)
        self.video_interval.setSuffix(" s")
        self.video_interval.setToolTip("Length of each recording segment. A segment with a fall goes on "
                                       "until the fall ends.")
        try:
            saved = int(self.settings.value("video/interval_s", int(RECORD_INTERVAL_S)))
        except (TypeError, ValueError):
            saved = int(RECORD_INTERVAL_S)
        self.video_interval.setValue(min(max(saved, RECORD_INTERVAL_RANGE[0]), RECORD_INTERVAL_RANGE[1]))
        self.video_interval.valueChanged.connect(self._video_settings_changed)
        row.addWidget(self.video_interval)
        row.addStretch()
        layout.addLayout(row)
        self.video_detail = make_label("", 12, obj="muted", wrap=True)
        layout.addWidget(self.video_detail)
        self.clear_cache_button = QPushButton("Clear video cache")
        self.clear_cache_button.setObjectName("ghost")
        self.clear_cache_button.setAccessibleName("Clear video cache")
        self.clear_cache_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_cache_button.clicked.connect(self.clear_video_cache)
        layout.addWidget(self.clear_cache_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.refresh_video_card()
        return self.video_card

    def _build_identity_card(self) -> QFrame:
        self.identity_card = _CollapsibleCard("Demo identities")
        layout = self.identity_card.content
        self.identity_toggle = QCheckBox("Name enrolled people (experimental)")
        self.identity_toggle.setAccessibleName("Name enrolled people")
        self.identity_toggle.setToolTip("Matches faces in the live view against up to three enrolled, consenting "
                                        "participants. Shows Unknown when unsure. Never affects fall detection.")
        self.identity_toggle.setChecked(self.identity_control.snapshot()[0])
        self.identity_toggle.toggled.connect(self._identity_toggled)
        layout.addWidget(self.identity_toggle)
        self.identity_share_toggle = QCheckBox("Include resident names in alerts and fall log")
        self.identity_share_toggle.setAccessibleName("Include resident names in alerts and fall log")
        self.identity_share_toggle.setToolTip("Off by default. With names on, a fallen person's likely name is added "
                                              "to their Discord alert and the fall log. Only with every "
                                              "participant's consent.")
        self.identity_share_toggle.setChecked(self._setting_bool("identity/share_in_alerts", False))
        self.identity_share_toggle.toggled.connect(self._share_toggled)
        layout.addWidget(self.identity_share_toggle)
        self.identity_detail = make_label("", 12, obj="muted", wrap=True)
        layout.addWidget(self.identity_detail)
        self.identity_button = QPushButton("Manage profiles…")
        self.identity_button.setObjectName("ghost")
        self.identity_button.setAccessibleName("Manage demo identity profiles")
        self.identity_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.identity_button.clicked.connect(self.open_identities)
        layout.addWidget(self.identity_button, alignment=Qt.AlignmentFlag.AlignLeft)
        self.refresh_identity_card()
        return self.identity_card

    @Slot(bool)
    def _identity_toggled(self, enabled: bool) -> None:
        self.settings.setValue("identity/enabled", enabled)
        self.identity_control.set_enabled(enabled)
        if not enabled:
            self._identity_labels = {}
            self._identity_latest = None
            self._fall_identities = {}
            self.fall_log.set_residents({})
            self._refresh_cases()
        self.identity_chip.setVisible(enabled)
        self.refresh_identity_card()

    @Slot(bool)
    def _share_toggled(self, share: bool) -> None:
        if share and not self._confirm_share_alerts():
            self.identity_share_toggle.blockSignals(True)
            self.identity_share_toggle.setChecked(False)
            self.identity_share_toggle.blockSignals(False)
            return
        self.settings.setValue("identity/share_in_alerts", share)
        self.refresh_identity_card()

    def _confirm_share_alerts(self) -> bool:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Include resident names?")
        box.setText("Add likely resident names to Discord alerts and the fall log?")
        box.setInformativeText("Turn this on only if every enrolled participant's consent covers sending their "
                               "name, their fall and the location to the caregivers' Discord channel and "
                               "recording them in this computer's fall log. A name is a camera guess; caregivers "
                               "are asked to confirm in person.")
        include = box.addButton("Include names", QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        return box.clickedButton() is include

    def _sharing_names(self) -> bool:
        """Names go to Discord and the fall log only with BOTH switches on."""
        return self.identity_toggle.isChecked() and self.identity_share_toggle.isChecked()

    def refresh_identity_card(self) -> None:
        count = len(self.identity_store.profiles)
        active = len(self.identity_store.snapshot())
        enabled = self.identity_toggle.isChecked()
        share = self._sharing_names()
        where = ("Names also go to the fall log and Discord alerts; never into fall videos." if share else
                 "Names show only in this window; alerts, video and the log use person numbers.")
        self.identity_share_toggle.setEnabled(enabled)
        self.identity_chip.setToolTip("Demo identity matching is on (experimental). " + (
            "Likely names also go to the fall log and Discord alerts (participants must have agreed)." if share
            else "Names show only in this window; alerts and the fall log use person numbers."))
        status = self._identity_status or {}
        if self.identity_store.error:
            detail = self.identity_store.error
        elif models_missing():
            detail = "Face model files are missing in models/ (see README). Fall monitoring is not affected."
        elif not enabled:
            detail = f"Off. {count} of 3 profiles enrolled."
        elif status.get("state") == "error":
            detail = f"Stopped after an error; fall monitoring goes on. {status.get('detail', '')}"
        elif not active:
            detail = f"On, but no enabled profiles. Add people under Manage profiles. {where}"
        else:
            named = sum(1 for label in self._identity_labels.values() if label != "Unknown")
            live = f" · {named} named now" if self.worker is not None and self._identity_labels else ""
            detail = f"On · {active} profile(s){live}. {where}"
        self.identity_detail.setText(detail)
        self.identity_card.summary.setText(f"ID {'on' if enabled else 'off'} · {count} enrolled")

    @Slot()
    def open_identities(self) -> None:
        if self.identity_dialog is None:
            self.identity_dialog = IdentityDialog(self.identity_store, FaceModels, self,
                                                  monitoring=lambda: self.worker is not None)
            self.identity_dialog.profiles_changed.connect(self._identity_profiles_changed)
        self.identity_dialog.refresh()
        self.identity_dialog.show()
        self.identity_dialog.raise_()
        self.identity_dialog.activateWindow()

    @Slot()
    def _identity_profiles_changed(self) -> None:
        self.identity_control.set_profiles(self.identity_store.snapshot())
        self.refresh_identity_card()

    @Slot(object)
    def show_identity(self, result) -> None:
        """Latest demo identity labels and status from the camera thread (never
        used by fall detection, the alarm, notification planners or fall video;
        names reach alerts and the log only through _bind_fall_identities)."""
        if self.sender() is not self.worker or self._stopping:
            return
        self._identity_labels = dict(result.labels) if self.identity_toggle.isChecked() else {}
        self._identity_latest = result if self.identity_toggle.isChecked() else None
        self._identity_status = dict(result.status)
        self.diagnostics.record_identity(self._identity_status)
        self.refresh_identity_card()
        self._refresh_cases()

    def _setting_bool(self, key: str, default: bool) -> bool:
        value = self.settings.value(key, default)
        return value.lower() in ("1", "true", "yes") if isinstance(value, str) else bool(value)

    @Slot()
    def _video_settings_changed(self, *_args) -> None:
        self.settings.setValue("video/enabled", self.video_toggle.isChecked())
        self.settings.setValue("video/interval_s", self.video_interval.value())
        self.refresh_video_card()

    def refresh_video_card(self) -> None:
        used = cache_size(RECORDINGS_DIR)
        enabled = self.video_toggle.isChecked()
        recording = self.worker is not None and getattr(self.worker, "recorder", None) is not None
        if recording:
            state = f"Recording in {self.recorder.interval:.0f} s segments; only segments with a fall are kept."
        elif enabled:
            state = "Records while monitoring; only segments with a fall are kept."
        else:
            state = "Off: nothing is recorded."
        if self.worker is not None and enabled != recording:
            state += " Changes apply from the next Start."
        self.video_detail.setText(f"{state}\nVideo cache: {used / 1e6:.1f} MB")
        self.clear_cache_button.setEnabled(used > 0)
        self.video_card.summary.setText(f"Video {'on' if enabled else 'off'} · {used / 1e6:.1f} MB cached")

    @Slot()
    def clear_video_cache(self) -> None:
        used = cache_size(RECORDINGS_DIR)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Clear video cache")
        box.setText(f"Delete the cached fall videos ({used / 1e6:.1f} MB)?")
        box.setInformativeText("Deleted videos cannot be recovered. A recording in progress and videos "
                               "still being compressed or sent are kept.")
        clear = box.addButton("Delete videos", QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        if box.clickedButton() is not clear:
            return
        keep = set(self._sending_clips) | (self.recorder.busy_paths() if self.recorder is not None else set())
        files, freed = clear_cache(RECORDINGS_DIR, keep)
        print(f"[video] cache cleared: {files} file(s), {freed / 1e6:.1f} MB", file=sys.stderr, flush=True)
        self.refresh_video_card()

    def _build_stats_card(self) -> QFrame:
        self.stats_card = _CollapsibleCard("Stats & Location")
        layout = self.stats_card.content
        tiles = QHBoxLayout()
        tiles.setSpacing(6)
        self.stat_people = StatTile("People in view")
        self.stat_fps = StatTile("Frames / second")
        self.stat_today = StatTile("Posture events today")
        for tile in (self.stat_people, self.stat_fps, self.stat_today):
            tile.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            tiles.addWidget(tile, 1)
        layout.addLayout(tiles)
        layout.addWidget(caption("Location"))
        self.location_coords = make_label("—", 15, QFont.Weight.DemiBold, mono=True, wrap=True)
        self.location_detail = make_label("", 12, obj="muted", wrap=True)
        layout.addWidget(self.location_coords)
        layout.addWidget(self.location_detail)
        return self.stats_card

    def showEvent(self, event):
        super().showEvent(event)
        handle = self.windowHandle()
        if self._layout_screen is None and handle is not None:
            handle.screenChanged.connect(self._watch_layout_screen)
            self._watch_layout_screen(handle.screen())

    @Slot(QScreen)
    def _watch_layout_screen(self, screen: QScreen | None) -> None:
        if self._layout_screen is not None:
            self._layout_screen.availableGeometryChanged.disconnect(self._fit_to_screen)
        self._layout_screen = screen
        if screen is not None:
            screen.availableGeometryChanged.connect(self._fit_to_screen)
            self._fit_to_screen()

    @Slot()
    def _fit_to_screen(self) -> None:
        width = self._layout_screen.availableGeometry().width()
        self.setMinimumWidth(min(self.MIN_WIDTH, width))
        # A display narrower than the normal minimum must be able to reach the rail.
        if width < self.MIN_WIDTH and self.width() > width:
            self.resize(width, self.height())
        self._sync_focus_mode()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.centralWidget() is not None:
            self._sync_focus_mode()

    @Slot()
    def toggle_focus_mode(self) -> None:
        if self.width() >= self.COMPACT_BREAKPOINT:
            self._manual_focus = not self._manual_focus
        self._sync_focus_mode()

    def _sync_focus_mode(self) -> None:
        forced = self.width() < self.COMPACT_BREAKPOINT
        compact = forced or self._manual_focus
        focus = QApplication.focusWidget()
        leaving = self.sidebar if compact else self.focus_rail
        move_focus = focus is not None and (focus is leaving or leaving.isAncestorOf(focus))
        self.sidebar.setVisible(not compact)
        self.focus_rail.setVisible(compact)
        self.focus_button.setChecked(compact)
        self.focus_button.setEnabled(not forced)
        self.focus_button.setToolTip("Widen the window to expand the sidebar" if forced else "Focus mode (F)")
        self.focus_rail.set_forced_compact(forced)
        if move_focus:
            target = self.focus_rail.log_button if forced else self.focus_button
            target.setFocus(Qt.FocusReason.OtherFocusReason)

    def _setup_shortcuts(self) -> None:
        self._add_shortcut("Ctrl+Return", self._toggle_monitoring)
        self._add_shortcut("Ctrl+L", self.open_log)
        self._silence_shortcut = self._add_shortcut("Ctrl+M", self._silence_if_ringing)
        self._focus_shortcut = self._add_shortcut("F", self.toggle_focus_mode)
        QApplication.instance().focusChanged.connect(self._update_focus_shortcut)

    def _add_shortcut(self, keys: str, action) -> QShortcut:
        shortcut = QShortcut(QKeySequence(keys), self)
        if IS_MACOS and keys.startswith("Ctrl+"):
            # Qt's Ctrl denotes Command on macOS. Also accept the physical Control key.
            shortcut.setKeys([QKeySequence(keys), QKeySequence(keys.replace("Ctrl+", "Meta+"))])
        shortcut.setAutoRepeat(False)
        shortcut.activated.connect(action)
        return shortcut

    @Slot(QWidget, QWidget)
    def _update_focus_shortcut(self, _previous: QWidget | None, focus: QWidget | None) -> None:
        while focus is not None:
            if isinstance(focus, (QLineEdit, QAbstractSpinBox, QComboBox, QTextEdit, QPlainTextEdit)):
                self._focus_shortcut.setEnabled(False)
                return
            focus = focus.parentWidget()
        self._focus_shortcut.setEnabled(True)

    @Slot()
    def _toggle_monitoring(self) -> None:
        if not self._stopping:
            button = self.start_button if self.worker is None else self.stop_button
            button.click()

    @Slot()
    def _silence_if_ringing(self) -> None:
        if self.alarm.ringing:
            self.silence_alarm()

    # -- state & visuals -----------------------------------------------------
    def set_state(self, state: str, detail: str | None = None) -> None:
        changed = state != self._state
        self._state, self._state_detail = state, detail
        if changed:
            self._style_state_cards()
            running = self.worker is not None and state in ("starting", "monitoring", "fall", "alarm")
            self.diagnostics.set_running(running)
        self.apply_state()

    def _who(self) -> str:
        current = self.fall_log.current
        if current is None:
            return "Person"
        names = [(pid, b["name"]) for pid, b in sorted(self._fall_identities.items())
                 if pid in current["people"] and b["name"] != "Unknown"]
        if not names:
            return people_text(current["people"])
        if len(current["people"]) == 1:
            return f"{people_text(current['people'])} · likely {names[0][1]}"
        return people_text(current["people"]) + " · " + ", ".join(f"#{pid} likely {name}" for pid, name in names)

    def _fall_detail(self) -> str:
        if self.fall_log.current is None:
            return "Fall posture detected."
        fallen_for = format_duration(self.fall_log.ongoing_seconds())
        movement = self._movement_text()
        movement = f" {movement}" if movement else ""
        return f"{self._who()} down for {fallen_for}.{movement} {self._alarm_timing_text()}"

    def _alarm_timing_text(self) -> str:
        if self.alarm_delay.value() == 0:
            return "The alarm is off."
        if self.fall_log.current["alarm_rang"] is None:
            return f"Alarm in {self._alarm_remaining()} s."
        return "Alarm silenced."

    def _movement_text(self) -> str:
        """'#2 not moving for 18 s.' / '#2 moving.' for the people in the ongoing fall."""
        current = self.fall_log.current
        if current is None:
            return ""
        parts = []
        for pid in sorted(current["people"]):
            report = self._aftermath.get(pid)
            if report is None:
                continue
            if report["status"] == "still":
                parts.append(f"#{pid} not moving for {format_duration(report['still_s'])}")
            elif report["status"] == "moving":
                parts.append(f"#{pid} moving")
            elif report["status"] == "recovered":
                parts.append(f"#{pid} got up")
        text = (", ".join(parts) + ".") if parts else ""
        help_text = self._help_text()
        return f"{text} {help_text}".strip()

    def _help_text(self) -> str:
        """Who is around the people in the ongoing fall: '#1 is with them.',
        '#3 is coming over.', '2 people nearby (#1, #3).', 'Nobody else nearby.'"""
        current = self.fall_log.current
        if current is None:
            return ""
        reports = [self._aftermath[pid] for pid in sorted(current["people"]) if pid in self._aftermath]
        if not reports:
            return ""
        def ids(key):
            found = sorted({i for r in reports for i in r.get(key, ()) if i not in current["people"]})
            return found, ", ".join(f"#{i}" for i in found)
        with_them, with_text = ids("with_them")
        coming, coming_text = ids("approaching")
        nearby, nearby_text = ids("nearby")
        if with_them:
            return f"{with_text} {'is' if len(with_them) == 1 else 'are'} with them."
        if coming:
            return f"{coming_text} {'is' if len(coming) == 1 else 'are'} coming over."
        if nearby:
            if current["no_response"]:
                return f"{nearby_text} nearby but nobody has gone to them."
            return f"{len(nearby)} {'person' if len(nearby) == 1 else 'people'} nearby ({nearby_text})."
        return "Nobody else nearby."

    def _alarm_remaining(self) -> int:
        return max(0, int(self.alarm_delay.value() - self.fall_log.ongoing_seconds() + 0.999))

    def _style_state_cards(self) -> None:
        state = self._state
        pill_text, color = STATE_STYLE[state]
        self.pill.setText(f"●  {pill_text}")
        self.pill.setStyleSheet(
            f"QLabel {{ color: {color}; background: {rgba(color, .12)}; border: 1px solid {rgba(color, .38)};"
            f" border-radius: 12px; padding: 5px 12px; }}")
        set_label_color(self.status_title, TEXT if state in ("idle", "stopping") else color)
        self.status_card.setStyleSheet(
            f"QFrame#statusCard {{ border: 1px solid {rgba(color, .40)}; border-radius: 16px;"
            f" background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {rgba(color, .18)},"
            f" stop:0.65 {SURFACE}, stop:1 {SURFACE}); }}")

    def apply_state(self) -> None:
        state = self._state
        if state == "fall":
            title, detail = "Fall detected", self._fall_detail()
        elif state == "alarm":
            title = "Local alarm"
            detail = (f"{self._who()} down for {format_duration(self.fall_log.ongoing_seconds())}. "
                      "Siren ringing on this device.")
        else:
            title, detail = {
                "idle": ("Standby", "Camera is off. Press Start monitoring to begin."),
                "starting": ("Starting…", "Loading the pose model and opening the camera."),
                "monitoring": ("All clear", self._monitoring_detail()),
                "stopping": ("Stopping…", "Releasing the camera."),
                "error": ("Something went wrong", "Check the message below and try again."),
            }[state]

        self.status_title.setText(title)
        self.status_detail.setText(self._state_detail or detail)
        priority = self.fall_log.priority_now() if state == "fall" else None
        self._refresh_reticle(priority)
        self._refresh_banner(priority)
        self._refresh_alarm_display()
        has_worker = self.worker is not None
        control = self.stop_button if has_worker else self.start_button
        self.focus_rail.set_camera(has_worker=has_worker, enabled=control.isEnabled() and not self._stopping)
        self.refresh_stats()

    def _refresh_reticle(self, priority: str | None) -> None:
        state = self._state
        self.video.set_reticle(state, QColor(STATE_STYLE[state][1]), streak=self._evidence,
                               priority=priority, motion=self.motion)

    def _refresh_banner(self, priority: str | None = None) -> None:
        state = self._state
        detail = ""
        if state in ("fall", "alarm"):
            minutes, seconds = divmod(max(0, int(self.fall_log.ongoing_seconds())), 60)
            duration = f"{minutes}:{seconds:02d}"
        if state == "fall":
            _, word, _, _ = PRIORITY_META[priority]
            still = self.fall_log.still_people()
            posture = "No movement" if still else "Fall-like posture"
            who = people_text(still) if still else self._who()
            title = f"{word} · {posture} · {who} · down {duration}"
            current = self.fall_log.current
            timing = self._alarm_timing_text() + " " if current else ""
            moving = current and any(self._aftermath.get(pid, {}).get("status") == "moving"
                                     for pid in current["people"])
            movement = "Movement detected. " if moving and not still else ""
            detail = f"{timing}{movement}{HONESTY_SUBTEXT}"
        elif state == "alarm":
            title = f"LOCAL ALARM — {self._who()} down for {duration}"
            detail = HONESTY_SUBTEXT
        elif state == "monitoring":
            if self._evidence:
                who = f" · #{self._leader_id}" if self._leader_id else ""
                title = f"Possible fall{who} · {self._evidence} of {CONSECUTIVE_FRAMES} frames"
            else:
                people = "person" if self._people == 1 else "people"
                title = f"Monitoring · {self._people} {people} in view"
        else:
            title = {
                "idle": CAMERA_OFF_TEXT,
                "starting": "Starting camera and model…",
                "stopping": "Stopping camera…",
                "error": "Camera error",
            }[state]
            detail = self._state_detail or ""

        self.banner_title.setText(title)
        self.banner_detail.setText(detail)
        self.banner_detail.setToolTip(detail if state == "error" else "")
        self.banner_detail.setVisible(bool(detail))
        self.silence_button.setVisible(state == "alarm" and self.alarm.ringing)
        self.retry_button.setVisible(state == "error")
        self.retry_button.setEnabled(self.worker is None and self.start_button.isEnabled())
        if self.banner.set_appearance(state, priority):
            self.banner_opacity.setOpacity(.75)
            self.motion.animate_value(self.banner, .75, 1.0, BASE,
                                      self.banner_opacity.setOpacity, key="banner_fade")

    def _monitoring_detail(self) -> str:
        people = "No one in view" if self._people == 0 else (
            "1 person in view" if self._people == 1 else f"{self._people} people in view")
        return f"{people}. No fall posture detected."

    def refresh_live_text(self) -> None:
        """Refresh monitoring copy and the reticle target from the latest frame."""
        if self._state == "monitoring" and not self._state_detail:
            self.status_detail.setText(self._monitoring_detail())
        self._refresh_reticle(None)
        self._refresh_banner()
        self.refresh_stats()

    def refresh_stats(self) -> None:
        running = self.worker is not None and self._state in ("monitoring", "fall", "alarm")
        self.stat_people.set(str(self._people) if running else "—")
        now = time.monotonic()
        recent = [t for t in self._frame_times if now - t <= 2.0]
        fps = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0.0
        if self._detect_fps is not None:
            fps = self._detect_fps  # the rate fall analysis actually gets
        self.stat_fps.set(f"{fps:.1f}" if running else "—")
        self.stat_today.set(str(self._falls_today), WARN if self._falls_today else None)
        if running:
            people = "person" if self._people == 1 else "people"
            summary = f"{self._people} {people} · {fps:.1f} fps"
        else:
            summary = "Monitoring off"
        self.stats_card.summary.setText(f"{summary} · {self._falls_today} today")
        self._refresh_cases()

    def _refresh_alarm_display(self) -> None:
        delay = self.alarm_delay.value()
        current = self.fall_log.current
        ringing = self.alarm.ringing
        countdown = delay > 0 and not ringing and current is not None and current["alarm_rang"] is None
        remaining = self._alarm_remaining() if countdown else None
        self.alarm_ring.set_reading(delay, remaining, ringing=ringing)
        self.focus_rail.set_alarm(delay, remaining, ringing=ringing)
        self.inline_silence_button.setVisible(ringing)
        self._silence_shortcut.setEnabled(ringing)

    def _refresh_cases(self) -> None:
        current = self.fall_log.current
        priority = self.fall_log.priority_now() if current is not None else None
        self.case_panel.update_cases(
            state=self._state, reports=self._aftermath, current=current,
            priority=priority,
            last_finished=self.fall_log.last_finished, streak=self._evidence, leader_id=self._leader_id,
            names={**self._identity_labels, **{pid: b["name"] for pid, b in self._fall_identities.items()}},
        )
        active = (sum(self._aftermath.get(pid, {}).get("status") != "recovered"
                      for pid in current["people"]) if current is not None else 0)
        if self._state not in ("fall", "alarm"):
            priority = None
        self.focus_rail.set_badge(self._state, priority, active if priority else 0)

    def refresh_location(self) -> None:
        fix = self.location.current_fix()
        if fix is None:
            running = self.worker is not None
            self.location_coords.setText("—")
            self.location_detail.setText(self.location.problem_text() if running
                                         else "Starts with monitoring. Shown on the video as a watermark.")
            return
        lat, lon, accuracy, source = fix
        self.location_coords.setText(
            f"{abs(lat):.5f}° {'N' if lat >= 0 else 'S'}\n{abs(lon):.5f}° {'E' if lon >= 0 else 'W'}")
        detail = f"±{accuracy:.0f} m  ·  via {source}" if accuracy else f"via {source}"
        self.location_detail.setText(detail)

    @Slot()
    def tick(self):
        self.clock_label.setText(QDateTime.currentDateTime().toString("ddd d MMM  ·  HH:mm:ss"))
        self.refresh_location()
        self.diagnostics.refresh()
        self.apply_state()

    # -- camera lifecycle ----------------------------------------------------
    @Slot()
    def start_camera(self):
        if self.worker is not None:
            return
        self._error = None
        self._stopping = False
        self._frame_times.clear()
        self._detect_fps = None
        self._people = 0
        self._leader_id = 0
        self._planners = {}
        self._aftermath = {}
        self._evidence = 0
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.video.show_message("Starting camera…", "Loading the pose model. This takes a few seconds.")
        self.recorder = (FallRecorder(self.video_interval.value(), on_clip=self.clip_ready.emit)
                         if self.video_toggle.isChecked() else None)
        self.worker = CameraThread(self, recorder=self.recorder, identity=self.identity_control)
        self.worker.identity_ready.connect(self.show_identity, Qt.ConnectionType.QueuedConnection)
        self.worker.frame_ready.connect(self.show_frame, Qt.ConnectionType.QueuedConnection)
        self.worker.stats_ready.connect(self.show_stats, Qt.ConnectionType.QueuedConnection)
        self.worker.error.connect(self.show_error, Qt.ConnectionType.QueuedConnection)
        self.worker.finished.connect(self.camera_finished, Qt.ConnectionType.QueuedConnection)
        self.set_state("starting")
        self.location.start()
        self.alarm_timer.start()
        self.worker.start()

    @Slot()
    def stop_camera(self):
        if self.worker is None or self._stopping:
            return
        self._stopping = True
        self.stop_alarm()  # Someone is at the device; stopping the camera also stops the alarm.
        self.stop_button.setEnabled(False)
        self.worker.requestInterruption()
        self.set_state("stopping")
        self.stop_timer.start()

    @Slot(QImage, bool, int, int, int, list, object)  # must match CameraThread.frame_ready
    def show_frame(self, image, is_fallen, evidence, leader_id, people, confirmed_ids, aftermath):
        worker = self.sender()
        try:
            if worker is not self.worker or self._stopping:
                return
            paint_watermark(image, self.location.watermark_lines())  # image is our detached copy
            self.video.set_frame(QPixmap.fromImage(image))
            self._frame_times.append(time.monotonic())
            self._people = people
            self._leader_id = leader_id
            self._aftermath = aftermath
            self._evidence = evidence
            was_falling = self.fall_log.current is not None
            ending = self._event_context() if was_falling else None
            if self.fall_log.update(is_fallen, self.location.current_fix(), confirmed_ids):
                self.log_changed()
                if not was_falling and self.fall_log.current is not None:
                    self._planners = {}  # a new fall: nothing sent for anyone yet
                elif was_falling and self.fall_log.current is None:
                    self._finish_planners(None, ending)
                    self._fall_identities = {}
            self._bind_fall_identities()
            # Caregivers get one message per person-fall (notifypolicy), not one per change.
            if {"critical", "helper"} & set(self.fall_log.note_aftermath(aftermath)):
                self.log_changed()
            self.check_alarm()  # also steps the notification planners
            # An ongoing fall event (including its 2 s grace) keeps the fall state,
            # so the banner does not flicker on single missed frames.
            if self.alarm.ringing:
                state = "alarm"
            elif is_fallen or self.fall_log.current is not None:
                state = "fall"
            else:
                state = "monitoring"
            if state != self._state:
                self.set_state(state)
            elif state == "monitoring":
                self.refresh_live_text()  # people count / stats
            else:
                if state == "fall":
                    priority = self.fall_log.priority_now()
                    if self.banner.appearance != (state, priority):
                        self._refresh_reticle(priority)
                        self._refresh_banner(priority)
                self._refresh_cases()
        finally:
            if worker is not None:
                worker.frame_consumed()

    @Slot(float, float, int)
    def show_stats(self, fps, inference_ms, history_frames):
        if self.sender() is not self.worker or self._stopping:
            return
        self._detect_fps = fps
        self.diagnostics.record_stats(fps, inference_ms, history_frames)
        self.refresh_video_card()  # the cache grows while recording
        self.stat_fps.setToolTip(f"Detection rate {fps:.1f} frames/s · model {inference_ms:.0f} ms per frame\n"
                                 f"A {HISTORY_SECONDS:.0f}-second pose history holds {history_frames} frames per person.")

    @Slot(str)
    def show_error(self, message):
        self._error = message
        self.stop_alarm()
        self.set_state("error", message)

    @Slot()
    def camera_finished(self):
        self.stop_timer.stop()
        self.alarm_timer.stop()
        self.stop_alarm()
        # A fall still in progress ends here; record why.
        reason = f"Error: {self._error}" if self._error else ("App closed" if self._closing else "Camera stopped")
        if self.fall_log.current is not None:
            self._finish_planners(reason, self._event_context())  # outcome unknown, never Recovered
        if self.fall_log.close_event(reason):
            self.log_changed()
        self._fall_identities = {}
        self._identity_latest = None
        self.location.stop()
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.deleteLater()
        self._stopping = False
        self._people = 0
        self._leader_id = 0
        self._planners = {}
        self._aftermath = {}
        self._frame_times.clear()
        self._detect_fps = None
        self._evidence = 0
        self._identity_labels = {}
        self._identity_status = None
        self.diagnostics.record_identity(None)
        self.refresh_identity_card()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        if self._error:
            self.video.show_message("Camera unavailable", self._error)
            self.set_state("error", self._error)
        else:
            self.video.show_message(CAMERA_OFF_TEXT, "")
            self.set_state("idle")
        if self._closing:
            self.close()

    @Slot()
    def stop_timeout(self):
        if self.worker is not None:
            self.set_state("stopping", "The camera driver has not released yet. This window stays responsive.")

    # -- alarm ---------------------------------------------------------------
    @Slot()
    def check_alarm(self):
        """Ring once per fall when it has lasted the chosen delay; stop when it ends."""
        current = self.fall_log.current
        if current is None:
            if self.alarm.ringing:
                self.stop_alarm()  # The fall ended (posture cleared or camera stopped).
                if self._state == "alarm":
                    self.set_state("monitoring")
            return
        delay = self.alarm_delay.value()
        if (delay > 0 and not self.alarm.ringing and current["alarm_rang"] is None
                and self.fall_log.ongoing_seconds() >= delay):
            self.fall_log.mark_alarm(delay)
            self.alarm.start()
            self.set_state("alarm")
            self.silence_button.setFocus()  # Space/Enter silences it
            self.raise_()
            self.activateWindow()
            self.log_changed()
        self._step_planners()

    @Slot()
    def silence_alarm(self):
        if self.alarm.ringing:
            self.fall_log.mark_silenced()
            self.log_changed()
        self.stop_alarm()
        if self._state == "alarm":
            self.set_state("fall" if self.fall_log.current is not None else "monitoring")

    def stop_alarm(self):
        self.alarm.stop()
        self.silence_button.setVisible(False)
        self.inline_silence_button.hide()
        self.focus_rail.silence_button.hide()
        self._silence_shortcut.setEnabled(False)

    @Slot(int)
    def alarm_delay_changed(self, value, save=True):
        if save:
            self.settings.setValue("alarm_after_s", value)
        self.alarm_hint.setText(
            "Falls are still logged, but no siren will ring." if value == 0 else
            f"A siren sounds on this device if a fall lasts {format_duration(value)}. "
            "It stops when the person gets up or someone silences it.")
        if value == 0 and self.alarm.ringing:
            self.silence_alarm()  # Turning the alarm off while it rings silences it.
        if self._state is not None:
            self.apply_state()

    # -- fall log ------------------------------------------------------------
    def update_log_button(self):
        rows = self.fall_log.rows()
        today = datetime.now().strftime("%Y-%m-%d")
        self._falls_today = sum(1 for row in rows if row.get("fall_detected_at", "").startswith(today))
        self.log_button.setText(f"Fall log  ·  {len(rows)}" if rows else "Fall log")

    def log_changed(self):
        self.update_log_button()
        if self.log_dialog is not None and self.log_dialog.isVisible():
            self.log_dialog.refresh()

    @Slot()
    def open_log(self):
        if self.log_dialog is None:
            self.log_dialog = FallLogDialog(self.fall_log, self)  # non-modal: video keeps running
            self.log_dialog.cleared.connect(self.log_changed)       # update the button and "Falls today"
        self.log_dialog.show()
        self.log_dialog.raise_()
        self.log_dialog.activateWindow()

    # -- caregiver alerts ----------------------------------------------------
    def _send_caregiver(self, kind: str, title: str, description: str, location, mention: bool,
                        extra_fields=None, priority: str | None = None) -> None:
        color = PRIORITY_STYLE[priority][2] if priority in PRIORITY_STYLE else None
        embed = caregiver_embed(kind, self.fall_log.device, title, description, location, extra_fields, color)
        if self.notifier.send(kind, embed, mention):
            self._record_notice(kind)

    # One notification per person-fall: MainWindow only builds snapshots and
    # sends what NotifyPlanner returns; the policy lives in notifypolicy.py.
    def _event_context(self) -> dict:
        """Facts about the ongoing fall that outlive it (read before FallLog ends it)."""
        current = self.fall_log.current
        if current is None:
            return {}
        return {"people": set(current["people"]), "location": current["location"],
                "siren_rang": current["alarm_rang"] is not None, "nearby": set(current["nearby"]),
                "helpers": list(current["helpers"]), "no_response": bool(current["no_response"]),
                "event_s": self.fall_log.ongoing_seconds()}

    def _snapshot(self, pid: int, context: dict, *, fall_active: bool = True,
                  stop_reason: str | None = None) -> NotifySnapshot:
        report = self._aftermath.get(pid) or {}
        return NotifySnapshot(
            priority=report.get("priority"), critical_basis=report.get("critical_basis"),
            posture_now=report.get("posture_now"), fall_active=fall_active,
            down_s=float(report.get("down_s") or context.get("event_s", 0.0)),
            siren_delay_s=float(self.alarm_delay.value()), siren_rang=context.get("siren_rang", False),
            stop_reason=stop_reason, report=dict(report))

    def _step_planners(self) -> None:
        context = self._event_context()
        now = time.monotonic()
        for pid in sorted(context.get("people", ())):
            planner = self._planners.setdefault(pid, NotifyPlanner(pid))
            self._deliver(pid, planner.step(now, self._snapshot(pid, context)), context)

    def _finish_planners(self, stop_reason: str | None, context: dict | None) -> None:
        """The fall ended (stop_reason None) or monitoring stopped: anyone not yet
        notified gets their one message now."""
        context = context or {}
        now = time.monotonic()
        if context.get("people"):  # for the fall video, which arrives after the fall
            self._last_fall = {"people": set(context["people"]), "location": context.get("location")}
        for pid in sorted(context.get("people", ())):
            planner = self._planners.setdefault(pid, NotifyPlanner(pid))
            snapshot = self._snapshot(pid, context, fall_active=False, stop_reason=stop_reason)
            self._deliver(pid, planner.step(now, snapshot), context)
        self._planners = {}

    def _bind_fall_identities(self) -> None:
        """Bind each fallen person's demo identity when their fall is confirmed.
        Until their message is sent, a guarded update may name an Unknown person
        or withdraw a name, but only while nobody else is near them, so a
        helper's face never names (or un-names) the person who fell. Reads
        nothing the fall pipeline, alarm or planners use; changes none of it."""
        current = self.fall_log.current
        if current is None or not self.identity_toggle.isChecked():
            return
        latest = self._identity_latest
        labels, states = (latest.labels, latest.states) if latest is not None else ({}, {})
        for pid in sorted(current["people"]):
            live, bound = labels.get(pid), self._fall_identities.get(pid)
            if bound is None:
                name = live or "Unknown"
                age = latest.evidence_age_s.get(pid) if latest is not None and name != "Unknown" else None
                self._fall_identities[pid] = {"name": name, "state": states.get(pid, "Unknown"),
                                              "evidence_age_s": age, "sent": False}
                continue
            good = live == "Unknown" or states.get(pid) == "Confirmed"
            if bound["sent"] or live is None or live == bound["name"] or not good or not self._alone(pid):
                continue
            if bound["name"] == "Unknown":  # named after confirmation: no "seen before the fall"
                bound.update(name=live, state=states[pid], evidence_age_s=None)
            else:  # conflicting evidence: when unsure, Unknown
                bound.update(name="Unknown", state="Unknown", evidence_age_s=None)
        self.fall_log.set_residents({pid: b["name"] for pid, b in self._fall_identities.items()}
                                    if self._sharing_names() else {})

    def _alone(self, pid: int) -> bool:
        """Nobody near, with, coming to or (so far) helping this fallen person."""
        report = self._aftermath.get(pid)
        return report is not None and not any(report.get(key) for key in ("nearby", "with_them", "approaching",
                                                                            "helpers"))

    def _shared_resident(self, pid: int):
        """(name, seconds seen before the fall) for the alert, or None unless shared."""
        bound = self._fall_identities.get(pid)
        if bound is None or bound["name"] == "Unknown" or not self._sharing_names():
            return None
        return bound["name"], bound["evidence_age_s"]

    def _deliver(self, pid: int, notification, context: dict) -> None:
        if notification is None:
            return
        embed = notification_embed(notification, self.fall_log.device, pid, context.get("location"),
                                   nearby=context.get("nearby", ()), helpers=context.get("helpers", ()),
                                   no_response=context.get("no_response", False),
                                   resident=self._shared_resident(pid))
        if pid in self._fall_identities:
            self._fall_identities[pid]["sent"] = True  # the name in that message is final
        item = (notification.priority, embed, notification.ping)
        # Urgent and Critical messages (they ping) never wait. A Check / Recovered
        # message, sent when the fall ends, waits for the fall video and carries it.
        if self.recorder is not None and not notification.ping and self.notifier.active:
            self._clip_matcher.hold(item, time.monotonic(), self.recorder.interval + self.VIDEO_WAIT_EXTRA_S)
            self.video_timer.start()
            return
        self._send_message(item, None)

    def _send_message(self, item, clip_path: str | None) -> None:
        kind, embed, ping = item
        if clip_path is not None:
            embed = dict(embed, fields=list(embed.get("fields", []))[:9]
                         + [{"name": "Video", "value": "Attached: 5 s before the fall to 10 s after it",
                             "inline": False}])
            self._sending_clips.add(clip_path)
        if self.notifier.send(kind, embed, ping, file_path=clip_path):
            self._record_notice(kind)

    @Slot(object)
    def on_clip_ready(self, clip: dict) -> None:
        """A fall video is compressed: attach it to the end-of-fall message waiting
        for it, or send it on its own (the urgent alert already went out)."""
        path = None if clip.get("error") else clip.get("path")
        held, others = self._clip_matcher.clip_arrived()
        for item in others:
            self._send_message(item, None)
        if held is not None:
            self._send_message(held, path)
        elif path is not None and self.notifier.active:
            embed = video_embed(self.fall_log.device, clip, self._last_fall["people"], self._last_fall["location"])
            self._send_message(("video", embed, False), path)
        if not self._clip_matcher.pending():
            self.video_timer.stop()
        self.refresh_video_card()

    @Slot()
    def _release_expired_messages(self, now: float | None = None) -> None:
        """End-of-fall messages whose video did not come in time go out without it."""
        for item in self._clip_matcher.expired(time.monotonic() if now is None else now):
            self._send_message(item, None)
        if not self._clip_matcher.pending():
            self.video_timer.stop()

    @Slot(str, bool, str)
    def notification_result(self, kind, delivered, detail):
        if getattr(self.notifier, "idle", True):
            self._sending_clips.clear()  # every queued upload has finished
        if kind == "test" and not self.notifier.config.get("fixed"):
            return  # the setup window shows its own result
        self._record_notice(kind, delivered, detail)

    def _record_notice(self, kind: str, delivered: bool | None = None, detail: str = "") -> None:
        self._last_notice = (datetime.now().strftime("%H:%M"), delivered, detail, kind)
        self.refresh_caregiver_card()

    def refresh_caregiver_card(self) -> None:
        config = self.notifier.config
        if self.notifier.active:
            fixed = config.get("fixed", False)
            via = "fixed channel" if fixed else ("bot" if config["mode"] == "bot" else "webhook")
            self.care_status.setText(f"Discord · on ({via})")
            set_label_color(self.care_status, OK)
            self.care_detail.setText("Sends: one message per person per fall")
            self.care_button.setText("Send test message" if fixed else "Discord settings…")
            summary = "Discord on"
        else:
            self.care_status.setText("Not set up" if not config["enabled"] else "Needs attention")
            set_label_color(self.care_status, MUTED if not config["enabled"] else WARN)
            self.care_detail.setText("Notify caregivers in a Discord channel when someone falls."
                                     if not config["enabled"] else caregiver_config_problem(config) or "")
            self.care_button.setText("Set up Discord…")
            summary = "Discord · needs attention" if config["enabled"] else "Discord · off"
        self.care_receipt.setVisible(self._last_notice is not None)
        if self._last_notice is not None:
            at, delivered, detail, kind = self._last_notice
            if delivered is None:
                short = label = f"◐ Sending… {at}"
                tone = MUTED
            elif delivered:
                short = f"✓ Sent {at}"
                name = {"end": "Fall ended"}.get(kind, kind.capitalize())
                label, tone = f"{short} ({name})", OK
            else:
                short = f"✕ Failed {at}"
                label, tone = f"{short} — Not resent", DANGER
            self.care_receipt.setText(label)
            set_label_color(self.care_receipt, tone)
            self.care_receipt.setToolTip(detail if delivered is False else "")
            summary += f" · {short}"
        self.caregiver_card.summary.setText(summary)

    @Slot()
    def open_caregivers(self):
        if self.notifier.config.get("fixed"):  # fixed channel: the button just sends a test
            embed = caregiver_embed("test", self.fall_log.device, "✅ Vertebrate test message",
                                    f"Caregiver alerts from **{self.fall_log.device}** are working. "
                                    "Real alerts will look like this, with times and location.")
            if self.notifier.send("test", embed, mention=False, config=self.notifier.config):
                self._record_notice("test")
            return
        dialog = CaregiverDialog(self.notifier, self.fall_log.device, self)
        dialog.exec()  # modal: monitoring keeps running underneath
        self.refresh_caregiver_card()

    def closeEvent(self, event: QCloseEvent):
        if self.worker is not None:
            self._closing = True
            self.stop_camera()
            event.ignore()  # Never destroy a running QThread or block the GUI.
        else:
            self._release_expired_messages(float("inf"))  # waiting for a video: send them now, without it
            self.notifier.flush(3.0)  # let a last "fall ended" alert go out (bounded wait)
            event.accept()

