"""Shared imports, settings, constants, and helper functions."""
r"""Standalone webcam pose demo for Windows and macOS.

Run:  Windows  .venv\Scripts\python.exe app.py
      macOS    .venv/bin/python app.py

No VERTEBRATE imports, baseline, or configuration schema. Geometry is per-frame;
a small built-in tracker (tracking.py) follows each person so a fall is confirmed
only when the SAME person shows the fallen posture in five consecutive frames.
Uses existing local YOLO weights; does not download weights or upload footage.
The live view carries a location/time watermark: a serial GPS receiver is used
when one is found, otherwise the operating system's location service (its own
GPS chip if the device has one, else Wi-Fi/network positioning).
Confirmed fall alerts are logged per device under DATA_DIR/logs/falls/
(times, duration, location; never images) and listed by the Fall log button.
If a fall lasts longer than the user-set delay, a siren rings on this device
until the person gets up or someone presses Silence.
"""

from collections import deque

from datetime import datetime

from pathlib import Path

import csv

import json

import os

import platform

import queue

import re

import ssl

import sys

import threading

import time

import urllib.error

import urllib.request

import wave

from .paths import data_root, resource_root

APP_DIR = resource_root()
DATA_DIR = data_root()

os.environ["YOLO_OFFLINE"] = "true"

os.environ["ULTRALYTICS_OFFLINE"] = "1"

os.environ["YOLO_AUTOINSTALL"] = "false"

os.environ["YOLO_CONFIG_DIR"] = str(DATA_DIR / "logs" / "standalone-yolo")

import cv2

import numpy as np

from PySide6.QtCore import (
    QCoreApplication, QDateTime, QLocationPermission, QObject, QRectF, QSettings, QSysInfo, Qt,
    QThread, QTimer, QUrl, Signal, Slot,
)

from PySide6.QtGui import (
    QCloseEvent, QColor, QDesktopServices, QFont, QFontDatabase, QImage, QLinearGradient, QPainter,
    QPainterPath, QPalette, QPen, QPixmap,
)

from PySide6.QtPositioning import QGeoPositionInfo, QGeoPositionInfoSource

from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

try:  # Qt Multimedia plays the alarm; without it the app falls back to system beeps.
    from PySide6.QtMultimedia import QSoundEffect
except ImportError:
    QSoundEffect = None

IS_WINDOWS = sys.platform == "win32"

IS_MACOS = sys.platform == "darwin"

CONSECUTIVE_FRAMES = 5

DET_CONF_MIN = 0.45  # person boxes below this model confidence are ignored (Fall Engine v2 Phase 1)

MODEL_IMGSZ = int(os.environ.get("VERTEBRATE_IMGSZ", "416"))
CAPTURE_WIDTH, CAPTURE_HEIGHT = map(int, os.environ.get("VERTEBRATE_CAPTURE_SIZE", "640x480").lower().split("x"))
OPENVINO_DIR_NAME = "yolo11n-pose_openvino_model"

GREEN, RED = (80, 220, 100), (60, 60, 255)  # OpenCV BGR

SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
    (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
    (13, 15), (12, 14), (14, 16),
)

LOCATION_INTERVAL_MS = 2000  # Requested update interval; the OS may deliver less often.

STALE_AFTER_S = 60           # Older fixes are labelled with their age.

GPS_FRESH_S = 10             # A GPS fix younger than this beats the system fix.

GPS_BAUD = int(os.environ.get("VERTEBRATE_GPS_BAUD", "9600"))

GPS_VENDOR_IDS = {0x1546, 0x091E}  # u-blox, Garmin

GPS_WORDS = ("gps", "gnss", "u-blox", "ublox", "nmea", "sirf", "garmin")

SYSTEM_SOURCE = "winrt" if IS_WINDOWS else "corelocation" if IS_MACOS else ""

FALL_LOG_DIR = DATA_DIR / "logs" / "falls"

END_GRACE_S = 2.0

LOG_FIELDS = (
    "device", "fall_detected_at", "ended_at", "utc_offset", "duration", "duration_seconds",
    "latitude", "longitude", "accuracy_m", "location_source", "ended_by",
    "alarm_after_seconds", "alarm_rang_at", "alarm_silenced_at", "person_ids",
    "after_fall", "longest_still_seconds", "no_movement_alert_at",
    "people_nearby", "helped_by", "help_after_seconds",
    "fall_type", "descent_seconds", "priority", "fall_pattern", "pattern_signs",
)

ALARM_DEFAULT_S = 30

ALARM_MAX_S = 600

ALARM_SOUND = DATA_DIR / "sounds" / "alarm.wav"  # generated

if IS_WINDOWS:
    CAMERA_BACKENDS =(cv2.CAP_DSHOW, cv2.CAP_MSMF)  # DirectShow opens faster; MSMF as fallback.
    CAMERA_HELP = ("Cannot open camera 0. Close other camera apps and allow desktop apps in "
                   "Settings > Privacy & security > Camera.")
elif IS_MACOS:
    CAMERA_BACKENDS = (cv2.CAP_AVFOUNDATION,)
    CAMERA_HELP = ("Cannot open camera 0. Allow your terminal or editor in System Settings > "
                   "Privacy & Security > Camera. If macOS just asked for access, press Start again.")
else:
    CAMERA_BACKENDS = (cv2.CAP_ANY,)
    CAMERA_HELP = "Cannot open camera 0. Close other camera apps and check camera permissions."

# Close-range guard ---------------------------------------------------------
# Someone very near the camera fills the frame: only the head and shoulders are
# in view and their box is wide, which used to look like lying down. Such a
# person is labelled "too close" and not judged; and the wide-box rule needs
# the lower body (a hip plus a knee or ankle) to be visible.
TOO_CLOSE_AREA = 0.45   # box covers more than this share of the frame
EDGE_PX = 4             # a box side this close to the frame edge is cut off
HIPS = (11, 12)         # COCO keypoint indices
LEGS = (13, 14, 15, 16)  # knees and ankles
TOO_CLOSE_BGR = (0, 170, 255)  # OpenCV BGR, for "too close" (UI hex colours are defined further down)


def joint_visible(keypoints, index: int) -> bool:
    """Ultralytics zeroes joints it is not confident about."""
    if keypoints is None or len(keypoints) <= index:
        return False
    x, y = keypoints[index][0], keypoints[index][1]
    return bool(np.isfinite(x) and np.isfinite(y) and x > 0 and y > 0)


def lower_body_visible(keypoints) -> bool:
    return (any(joint_visible(keypoints, i) for i in HIPS)
            and any(joint_visible(keypoints, i) for i in LEGS))


def too_close(box, frame_w: int, frame_h: int) -> bool:
    """Box covers most of the frame, or runs from its top edge to its bottom edge
    (a standing person close up; someone lying down never spans the full height)."""
    if frame_w <= 0 or frame_h <= 0:
        return False
    x1, y1, x2, y2 = map(float, box)
    area_share = max(0.0, x2 - x1) * max(0.0, y2 - y1) / (frame_w * frame_h)
    spans_height = y1 <= EDGE_PX and y2 >= frame_h - EDGE_PX
    return area_share > TOO_CLOSE_AREA or spans_height


def posture_state(box, keypoints, frame_w: int, frame_h: int) -> str:
    """'too_close', 'fallen' or 'standing' for one detected person."""
    if too_close(box, frame_w, frame_h):
        return "too_close"
    return "fallen" if fallen_geometry(box, keypoints) else "standing"


def fallen_geometry(box, keypoints):
    """OR rule: a wide box (only when the lower body is visible, so a close-up
    head and shoulders cannot count) or an inverted spine; missing (zeroed)
    joints cannot define a spine."""
    x1, y1, x2, y2 = map(float, box)
    height = y2 - y1
    wide = height > 0 and (x2 - x1) / height > 1.2 and lower_body_visible(keypoints)
    inverted = False
    if keypoints is not None and len(keypoints) >= 13:
        core = np.asarray(keypoints)[[5, 6, 11, 12]]
        if np.isfinite(core).all() and np.all(core[:, 1] > 0):
            shoulder_y = (float(core[0, 1]) + float(core[1, 1])) / 2
            hip_y = (float(core[2, 1]) + float(core[3, 1])) / 2
            inverted = shoulder_y > hip_y + 20.0
    return bool(wide or inverted)

def watch_label(report) -> str:
    """Label suffix for a person being watched after a fall (see fallanalysis.py)."""
    from .fallanalysis import watch_label as label  # fallanalysis imports this module
    return label(report)

def bystander_label(fallen_reports, person_id) -> str:
    """Label suffix for a helper (see fallanalysis.py)."""
    from .fallanalysis import bystander_label as label  # fallanalysis imports this module
    return label(fallen_reports, person_id)

def annotate(frame, result, tracker, timestamp=None):
    """Paint this result onto its own frame and update per-person confirmation.
    `tracker` is a tracking.PersonTracker (worker thread only). With a
    timestamp (time.monotonic()), each person's pose history is updated too.
    Returns (confirmed person IDs, leading person's streak, leading person's ID
    or 0, number of people detected). Two boxes of one person (whole body and
    visible joints only) count, and are drawn, once."""
    return _annotate_with_aftermath(frame, result, tracker, timestamp)[:4]


def _annotate_with_aftermath(frame, result, tracker, timestamp):
    """Annotate and return the same per-frame reports used for the labels."""
    boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.empty((0, 4))
    points = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else None
    kp_confs = (result.keypoints.conf.cpu().numpy()
                if result.keypoints is not None and result.keypoints.conf is not None else None)
    joints_list = [points[i] if points is not None and i < len(points) else None for i in range(len(boxes))]
    confs_list = [kp_confs[i] if kp_confs is not None and i < len(kp_confs) else None for i in range(len(boxes))]
    frame_h, frame_w = frame.shape[:2]
    states = [posture_state(box, joints, frame_w, frame_h) for box, joints in zip(boxes, joints_list)]
    fallen = [state == "fallen" for state in states]  # "too close" never counts towards a fall
    tracks = tracker.update(boxes, fallen, joints_list, states, timestamp, confs=confs_list)
    fallen_reports = tracker.aftermath() if hasattr(tracker, "aftermath") else {}
    for box, joints, state, track in zip(boxes, joints_list, states, tracks):
        if hasattr(track, "box") and not np.allclose(tuple(map(float, box)), track.box):
            continue  # a second box of the same person: the tracker kept the other one
        is_fallen = state == "fallen"
        helping = is_fallen and getattr(track, "helping", False)  # kneeling beside someone who fell
        partial = getattr(track, "partial", False)  # too little of the body to judge the posture
        color = GREEN if helping else RED if is_fallen else TOO_CLOSE_BGR if state == "too_close" else GREEN
        if partial:
            color = RED if track.confirmed or track.streak else TOO_CLOSE_BGR
        thickness = 4 if track.confirmed else 2
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        watch = fallen_reports.get(track.id)
        if watch is None and getattr(track, "watch", None):
            watch = track.watch.report(track.watch.last_t)
        if track.confirmed:
            text = f"#{track.id} FALL CONFIRMED" + watch_label(watch)
        elif watch and watch["status"] == "recovered":
            text = f"#{track.id} Got up"
        elif helping:
            text = f"#{track.id} Helping" + bystander_label(fallen_reports, track.id)
        elif is_fallen:
            text = f"#{track.id} Fallen posture {track.streak}/{CONSECUTIVE_FRAMES}"
        elif partial:
            text = f"#{track.id} Partly visible" + (f" {track.streak}/{CONSECUTIVE_FRAMES}" if track.streak else "")
        elif state == "too_close":
            text = f"#{track.id} Too close to camera"
        else:
            text = f"#{track.id} Standing" + bystander_label(fallen_reports, track.id)
        cv2.putText(frame, text, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2, cv2.LINE_AA)
        if joints is None:
            continue
        visible = np.isfinite(joints).all(axis=1) & (joints[:, 0] > 0) & (joints[:, 1] > 0)
        for a, b in SKELETON:
            if max(a, b) < len(joints) and visible[a] and visible[b]:
                cv2.line(frame, tuple(map(int, joints[a])), tuple(map(int, joints[b])), color, 2, cv2.LINE_AA)
        for point in joints[visible]:
            cv2.circle(frame, tuple(map(int, point)), 3, color, -1, cv2.LINE_AA)
    leader = tracker.leader()
    people = len({id(track) for track in tracks})
    return (tracker.confirmed_ids(), (leader.streak if leader else 0),
            (leader.id if leader else 0), people, fallen_reports)

def local_weights():
    root = APP_DIR
    for path in (root / "yolo11n-pose.pt", root / "models" / "yolo11n-pose.pt"):
        if path.is_file() and path.stat().st_size > 0:
            return path
    raise FileNotFoundError("Place yolo11n-pose.pt beside app.py or in models/. No automatic download is attempted.")


def resolve_model_source() -> Path:
    """Prefer a local OpenVINO export on Windows x64 when its runtime is available."""
    if (IS_WINDOWS and platform.machine().lower() in {"amd64", "x86_64"}
            and os.environ.get("VERTEBRATE_BACKEND", "").strip().lower() != "pytorch"):
        for root in (APP_DIR, APP_DIR / "models"):
            path = root / OPENVINO_DIR_NAME
            # Ultralytics 8.3.203 opens the first XML and its matching BIN.
            xml = next(path.glob("*.xml"), None)
            if xml is None or not xml.is_file() or not xml.with_suffix(".bin").is_file():
                continue
            try:
                import openvino
            except (ImportError, OSError):
                break
            return path
    return local_weights()


def open_camera(index: int = 0):
    """Open the webcam with this platform's preferred capture backend(s).
    Called from the camera worker, which releases it after the reader stops."""
    for backend in CAMERA_BACKENDS:
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH),
                                (cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT),
                                (cv2.CAP_PROP_BUFFERSIZE, 1)):
                try:
                    capture.set(prop, value)
                except cv2.error:
                    pass  # Some drivers reject unsupported capture properties.
            return capture
        capture.release()
    raise RuntimeError(CAMERA_HELP)

def find_gps_port() -> str | None:
    """Name of a serial/USB/Bluetooth NMEA GPS receiver, or None.
    VERTEBRATE_GPS_PORT overrides detection; only likely GPS devices are opened."""
    override = os.environ.get("VERTEBRATE_GPS_PORT", "").strip()
    if override.lower() in ("off", "none", "0"):
        return None
    if override:
        return override
    try:
        from PySide6.QtSerialPort import QSerialPortInfo
    except ImportError:
        return None
    for port in QSerialPortInfo.availablePorts():
        text = f"{port.description()} {port.manufacturer()}".lower()
        vendor = port.vendorIdentifier() if port.hasVendorIdentifier() else None
        if vendor in GPS_VENDOR_IDS or any(word in text for word in GPS_WORDS):
            return port.portName()
    return None

def paint_watermark(image: QImage, lines: list[str]) -> None:
    """Draw a high-contrast location and time plate in the bottom-left.
    GUI thread only. Sized from the frame width so it scales with the video."""
    if image.isNull() or not lines:
        return
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        size = max(11, image.width() // 55)
        font = QFont()
        font.setPixelSize(size)
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        pad = max(6, size // 2)
        line_height = metrics.height()
        rows = []
        for line in lines:
            stale = re.search(r"(\(fix \d+ min old\)|\b\d+ min old)\s*$", line)
            if stale:
                text = line[:stale.start()].rstrip()
                rows.append((f"{text}  " if text else "", f"◷ {stale.group(1)}"))
            else:
                rows.append((line, ""))
        width = max(metrics.horizontalAdvance(text) + metrics.horizontalAdvance(age)
                    for text, age in rows) + 2 * pad
        height = line_height * len(lines) + 2 * pad
        x, y = 2 * pad, image.height() - height - 2 * pad
        painter.setPen(QPen(QColor(255, 255, 255, 28), 1))
        painter.setBrush(QColor(11, 15, 20, 224))
        painter.drawRoundedRect(QRectF(x, y, width, height), pad, pad)
        for i, (text, age) in enumerate(rows):
            baseline = y + pad + metrics.ascent() + i * line_height
            painter.setPen(QColor(TEXT))
            painter.drawText(x + pad, baseline, text)
            if age:
                painter.setPen(QColor(AMBER))
                painter.drawText(x + pad + metrics.horizontalAdvance(text), baseline, age)
    finally:
        painter.end()

def device_name() -> str:
    """Readable name of this computer, used to keep one fall log per device."""
    name = QSysInfo.machineHostName() or platform.node() or "this-device"
    return name.removesuffix(".local")

def people_text(ids) -> str:
    """'Person #3', 'People #3 and #5', 'People #2, #3 and #5'."""
    ids = sorted(ids)
    if not ids:
        return "Person"
    tags = [f"#{i}" for i in ids]
    if len(tags) == 1:
        return f"Person {tags[0]}"
    return "People " + ", ".join(tags[:-1]) + f" and {tags[-1]}"


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min {secs:02d} s"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"

def ensure_alarm_sound(path: Path = ALARM_SOUND) -> Path:
    """Write a loud two-tone siren (one 1 s loop) as a WAV file if it is missing."""
    if path.is_file() and path.stat().st_size > 0:
        return path
    rate, half = 44100, 22050
    t = np.arange(half) / rate
    ramp = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01)  # 10 ms fades: no clicks at joins
    tones = [np.tanh(3 * np.sin(2 * np.pi * freq * t)) * ramp for freq in (960, 720)]  # bright, square-ish
    samples = (np.concatenate(tones) * 0.9 * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return path

BG = "#0B0F14"

SURFACE = "#11161E"

SURFACE_2 = "#0D1218"

SURFACE_RAISED = "#18202B"

BORDER_SUBTLE = "#1E2733"

BORDER_STRONG = "#334155"

BORDER = BORDER_SUBTLE

TEXT = "#E6EDF5"

MUTED = "#A9B4C2"

TEXT_SUBTLE = "#8B97A8"

FAINT = "#5F6B7B"

ACCENT = "#2DD4BF"

ACCENT_2 = "#38BDF8"

FOCUS = "#9CCBFF"

OK = "#34D399"

AMBER = "#F5B83D"

WARN = "#FF8A4C"

DANGER = "#F04452"

DANGER_DEEP = "#A51D2B"

# GUI presentation only. Priority entries are (glyph, label, filled rungs, color).
PRIORITY_META = {
    "check": ("◔", "CHECK", 1, AMBER),
    "urgent": ("▲", "URGENT", 2, WARN),
    "critical": ("⬣", "CRITICAL", 3, DANGER),
    "recovered": ("✓", "RECOVERED", 0, OK),
}

GUI_PATTERN_LABEL = {
    "collapse": "Collapse-like (estimate)",
    "slip": "Slip-like (estimate)",
    "trip": "Trip-like (estimate)",
    "chest": "Hand near chest (possible sign)",
    "unsteady": "Unsteady before falling (estimate)",
    "controlled": "Slow, controlled descent (estimate)",
}

HONESTY_SUBTEXT = "Detected posture only — not a confirmed injury. Nobody is called."
LOCAL_DEMO_FOOTER = "Local demo — no external emergency dispatch."
CAMERA_OFF_TEXT = "Camera off. Nothing is recorded or uploaded."

STATE_STYLE = {
    "idle": ("STANDBY", FAINT),
    "starting": ("STARTING", ACCENT_2),
    "monitoring": ("LIVE", OK),
    "fall": ("FALL DETECTED", WARN),
    "alarm": ("ALARM", DANGER),
    "stopping": ("STOPPING", FAINT),
    "error": ("ERROR", DANGER),
}

def rgba(color: str, alpha: float) -> str:
    c = QColor(color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {alpha:.2f})"

def make_label(text: str = "", size: int = 14, weight=QFont.Weight.Normal, *, mono: bool = False,
               obj: str | None = None, spacing: float = 0.0, wrap: bool = False) -> QLabel:
    """Label with an explicit font, so typography never depends on stylesheet inheritance."""
    label = QLabel(text)
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont) if mono else QFont(QApplication.font())
    font.setPixelSize(size)
    font.setWeight(weight)
    if spacing:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    label.setFont(font)
    if obj:
        label.setObjectName(obj)
    label.setWordWrap(wrap)
    return label

def caption(text: str) -> QLabel:
    return make_label(text.upper(), 11, QFont.Weight.Bold, obj="caption", spacing=1.4)

def set_label_color(label: QLabel, color: str) -> None:
    palette = label.palette()
    role = QPalette.ColorRole.WindowText
    tone = QColor(color)
    if palette.color(role) != tone:
        palette.setColor(role, tone)
        label.setPalette(palette)

def paint_speaker(painter: QPainter, rect: QRectF, color: QColor) -> None:
    """Draw the local alarm speaker inside a square in logical pixels."""
    painter.save()
    painter.translate(rect.topLeft())
    painter.scale(rect.width() / 20, rect.height() / 20)
    body = QPainterPath()
    body.moveTo(2, 7)
    body.lineTo(6, 7)
    body.lineTo(11, 3)
    body.lineTo(11, 17)
    body.lineTo(6, 13)
    body.lineTo(2, 13)
    body.closeSubpath()
    painter.fillPath(body, color)
    waves = QPainterPath()
    waves.moveTo(14, 7)
    waves.quadTo(17, 10, 14, 13)
    waves.moveTo(16, 4)
    waves.quadTo(22, 10, 16, 16)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawPath(waves)
    painter.restore()

STYLESHEET = f"""
QMainWindow, QDialog {{ background: {BG}; }}
QWidget#root, QWidget#sideInner {{ background: transparent; }}
QLabel {{ background: transparent; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#caption {{ color: {TEXT_SUBTLE}; }}
QLabel#chip {{ color: {MUTED}; background: {SURFACE_RAISED}; border: 1px solid {BORDER_SUBTLE};
              border-radius: 12px; padding: 5px 12px; }}
QLabel#caseBadge {{ background: {BG}; border: 1px solid {BORDER_SUBTLE};
                   border-radius: 5px; padding: 3px 6px; }}
QLabel#receipt {{ background: {SURFACE_RAISED}; border: 1px solid {BORDER_SUBTLE};
                 border-radius: 8px; padding: 4px 8px; }}
QLabel#railBadge {{ background: {SURFACE_2}; border: 1px solid {BORDER_SUBTLE}; border-radius: 8px; }}
QLabel#dialogTitle {{ font-size: 22px; font-weight: 600; }}
QLabel#subtitle {{ color: {MUTED}; }}
QFrame#header {{ border: none; border-bottom: 1px solid {BORDER_SUBTLE}; }}
QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER_SUBTLE}; border-radius: 12px; }}
QFrame#tile {{ background: {SURFACE_2}; border: 1px solid {BORDER_SUBTLE}; border-radius: 12px; }}
QFrame#caseRow {{ background: {SURFACE_2}; border: 1px solid {BORDER_SUBTLE}; border-radius: 8px; }}
QFrame#diagnostics {{ background: {SURFACE}; border: 1px solid {BORDER_STRONG}; border-radius: 12px; }}
QFrame#focusRail {{ background: {SURFACE}; border: 1px solid {BORDER_SUBTLE}; border-radius: 12px; }}
QFrame#logError {{ background: {SURFACE}; border: 1px solid {BORDER_STRONG};
                  border-left: 3px solid {DANGER}; border-radius: 8px; }}

QPushButton, QSpinBox, QLineEdit, QComboBox, QCheckBox {{
    color: {TEXT}; border: 1px solid {BORDER_STRONG}; border-radius: 8px; min-height: 34px; }}
QPushButton {{ background: {SURFACE_RAISED}; padding: 0 16px; font-weight: 600; }}
QPushButton:hover {{ background: #222D3B; }}
QPushButton:pressed {{ background: {SURFACE_2}; }}
QPushButton#primary {{ color: {BG}; background: {ACCENT}; font-weight: 700; }}
QPushButton#primary:hover {{ background: #5EEAD4; }}
QPushButton#primary:pressed {{ background: #20BBA9; }}
QPushButton#ghost {{ background: transparent; }}
QPushButton#ghost:hover {{ background: {SURFACE_RAISED}; }}
QPushButton#ghost:pressed {{ background: {SURFACE_2}; }}
QPushButton#caseLink {{ color: {MUTED}; background: transparent; text-align: left; padding: 0 5px; }}
QPushButton#caseLink:!focus {{ border-color: transparent; }}
QPushButton#caseLink:hover {{ color: {TEXT}; background: {SURFACE_RAISED}; }}
QPushButton#caseLink:pressed {{ background: {SURFACE_2}; }}
QPushButton#logFilter {{ border-radius: 16px; padding: 0 12px; }}
QPushButton#logFilter:checked {{ background: {SURFACE_2}; }}
QPushButton#logFilter:checked:!focus {{ border-color: {ACCENT}; }}
QPushButton#step, QPushButton#focusToggle {{
    padding: 0px; min-width: 34px; max-width: 34px; min-height: 34px; max-height: 34px; font-size: 18px; }}
QPushButton#focusToggle:checked {{ color: {ACCENT}; background: {SURFACE_2}; }}
QPushButton#focusToggle:checked:!focus {{ border-color: {ACCENT}; }}
QPushButton#railButton {{ padding: 0; font-size: 17px; }}
QPushButton#silence {{ color: {DANGER_DEEP}; background: #FFFFFF; font-weight: 800; }}
QPushButton#silence:hover {{ background: #FFE4E6; }}
QPushButton#silence:pressed {{ background: #FECDD3; }}
QFrame#focusRail QPushButton#silence {{ padding: 0; }}

QSpinBox, QLineEdit, QComboBox {{ background: {SURFACE_2}; padding: 0 10px;
                                selection-background-color: #2B6F8F; }}
QSpinBox {{ padding: 0 4px; min-width: 72px; font-weight: 700; }}
QComboBox {{ padding-right: 24px; }}
QSpinBox:hover, QLineEdit:hover, QComboBox:hover {{ background: {SURFACE}; }}
QComboBox:on {{ background: {SURFACE_RAISED}; }}
QComboBox QAbstractItemView {{ color: {TEXT}; background: {SURFACE_RAISED};
                              border: 1px solid {BORDER_STRONG}; selection-background-color: #1F3A4D; }}
QCheckBox {{ border-color: transparent; padding: 0 6px; spacing: 8px; }}
QCheckBox:hover {{ background: {SURFACE_RAISED}; }}
QCheckBox:pressed {{ background: {SURFACE}; }}

QPushButton:focus, QSpinBox:focus, QLineEdit:focus, QComboBox:focus, QCheckBox:focus {{
    border: 2px solid {FOCUS}; }}
QPushButton:disabled, QPushButton#primary:disabled, QPushButton#ghost:disabled,
QPushButton#silence:disabled, QSpinBox:disabled, QLineEdit:disabled, QComboBox:disabled, QCheckBox:disabled {{
    color: {FAINT}; background: {SURFACE}; border: 1px solid {BORDER_SUBTLE}; }}
QSpinBox QLineEdit, QComboBox QLineEdit {{
    background: transparent; border: none; padding: 0; min-height: 0; }}

QScrollArea {{ background: transparent; border: none; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER_STRONG}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {FAINT}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER_STRONG}; border-radius: 4px; min-width: 30px; }}
QScrollBar::handle:horizontal:hover {{ background: {FAINT}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}

QToolTip {{ color: {TEXT}; background: {SURFACE_RAISED}; border: 1px solid {BORDER_STRONG};
            padding: 6px 8px; }}

QTableWidget {{ color: {TEXT}; background: {SURFACE_2}; alternate-background-color: {SURFACE};
               gridline-color: {BORDER_SUBTLE}; border: 1px solid {BORDER_SUBTLE}; border-radius: 12px; }}
QTableWidget::item {{ padding: 6px 10px; }}
QTableWidget::item:selected {{ background: #1F3A4D; color: {TEXT}; }}
QHeaderView::section {{ background: {SURFACE_RAISED}; color: {MUTED}; border: none;
                       border-bottom: 1px solid {BORDER_SUBTLE}; padding: 9px 10px; font-weight: 600; }}
"""

def apply_dark_theme(application: QApplication) -> None:
    """Fusion + a dark palette gives the same look on Windows and macOS."""
    application.setStyle("Fusion")
    try:  # Qt 6.8+: dark native title bars on Windows 11 and macOS.
        application.styleHints().setColorScheme(Qt.ColorScheme.Dark)
    except AttributeError:
        pass
    palette = QPalette()
    roles = QPalette.ColorRole
    for role, color in ((roles.Window, BG), (roles.WindowText, TEXT), (roles.Base, SURFACE_2),
                        (roles.AlternateBase, SURFACE), (roles.Text, TEXT), (roles.Button, SURFACE_RAISED),
                        (roles.ButtonText, TEXT), (roles.Highlight, "#2B6F8F"), (roles.HighlightedText, "#FFFFFF"),
                        (roles.ToolTipBase, SURFACE_RAISED), (roles.ToolTipText, TEXT),
                        (roles.PlaceholderText, TEXT_SUBTLE),
                        (roles.Link, ACCENT_2)):
        palette.setColor(role, QColor(color))
    for role in (roles.Text, roles.ButtonText, roles.WindowText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(FAINT))
    application.setPalette(palette)
    # Segoe UI on Windows, SF Pro on macOS: whatever the platform's UI font is.
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    font.setPixelSize(14)
    application.setFont(font)
