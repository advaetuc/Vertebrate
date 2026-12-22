"""Experimental demo identities: name up to three consenting, enrolled people in
the live view from photos they supplied. Face recognition with OpenCV's own
YuNet face detector and SFace face recogniser (ONNX files placed in models/ by
hand; never downloaded). Everything runs locally.

Identity is an ANNOTATION on a temporary track: it never changes fall
confirmation, analysis, priority, the alarm, the fall log, caregiver messages or
the fall video. When the evidence is weak, ambiguous or missing the person is
"Unknown". Any failure turns identity off for the session; fall monitoring goes on.

Threading: the GUI thread owns ProfileStore and IdentityControl's setters (and
its own FaceModels for enrolment); the camera thread owns an IdentityEngine (its
own FaceModels and IdentityMatcher) and reads IdentityControl snapshots.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .fallanalysis import HIPS, SHOULDERS, joint_midpoint, torso_upright

APP_DIR = Path(__file__).resolve().parent.parent
IDENTITY_DIR = APP_DIR / "runtime" / "identity"   # Git-ignored with runtime/
PROFILE_FILE_NAME = "profiles.json"
MODEL_DIR = APP_DIR / "models"
DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"     # OpenCV Zoo, MIT
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"  # OpenCV Zoo, Apache-2.0
MODEL_ID = "opencv-yunet-2023mar+sface-2021dec"          # descriptors are only comparable within one model
STORE_VERSION = 1

MAX_PROFILES = 3
MAX_PHOTOS = 5            # photos chosen per profile in the photo picker
TOPUP_VIEWS = 8           # camera views one top-up adds (operator-driven, monitoring stopped)
TOPUP_INTERVAL_S = 0.7    # seconds between camera frames considered during a top-up
MAX_DESCRIPTORS = 16      # descriptors stored per profile (photos + camera views); never truncated
LABEL_MAX_CHARS = 24      # labels are drawn with OpenCV's ASCII-only font

# Provisional gates. They are NOT validated accuracy figures: tune them with the
# validation clips described in docs/PERSON_IDENTITY_DEMO.md before a demo.
ENROLL_SCORE_MIN = 0.90   # face detector confidence for an enrolment photo
ENROLL_FACE_MIN_PX = 80   # face width in an enrolment photo
LIVE_SCORE_MIN = 0.85     # face detector confidence for a live face
LIVE_FACE_MIN_PX = 40     # face width in the live view (smaller faces are not judged)
MATCH_MIN = 0.45          # cosine similarity of the best profile (OpenCV's own LFW cut-off is 0.363)
MATCH_MARGIN = 0.08       # ...and at least this much above the next-best profile
STRANGER_MAX = 0.28       # a usable face this unlike EVERY profile is a stranger (between: abstain)
SIMILAR_PROFILE = 0.40    # an enrolment photo this close to ANOTHER profile is refused
OPENCV_SFACE_FLOOR = 0.363  # OpenCV's own SFace same-person cut-off (LFW); no threshold goes below it
SAME_PROFILE_MIN = 0.363  # a new photo or view must be this close to EVERY accepted one of its profile (provisional)
VOTE_WINDOW = 6           # recent match scores kept per track (for one-profile-one-person ties)
VOTES_NEEDED = 3          # agreeing MATCH observations in a row before a label is shown (or switched)
VOTE_MAX_AGE_S = 6.0      # ...all within this many seconds
STRANGER_DROP = 3         # STRANGER observations since the label's last MATCH that withdraw it
CONFIRMED_FRESH_S = 4.0   # a name with a MATCH this recent is "Confirmed", older is "Carried"
LIVE_SHARPNESS_MIN = 40.0 # variance of the Laplacian of the grey face crop; below = blurred (provisional)
TURN_EYE_MARGIN = 0.15    # the nose must lie this share of the eye distance inside both eyes
TILT_MAX_DEG = 30.0       # eye line steeper than this = tilted head
OVERLAP_INVALIDATE_IOU = 0.45  # two upright people this overlapped may swap tracker IDs: names reset
IDENTITY_INTERVAL_S = 0.5 # faces are looked for at most this often (camera thread)
HEAD_CROP_SIZE = 320      # upright head crops are at most this many pixels square (never enlarged)
EYE_CONF_MIN = 0.5        # both eyes at least this confident give the head roll
HEAD_EYE_SCALE = 4.5      # head crop side = this x the eye distance
HEAD_TORSO_SCALE = 1.0    # ...or this x the shoulder-hip length when the eyes are unsure
HEAD_ABOVE_SHOULDER = 0.45  # head centre this many torso lengths above the shoulders, along the torso
RETRY_ANGLES_DEG = (30.0, -30.0)  # extra rolls tried when the roll did not come from confident eyes
EXCLUSIVE_GROW = 0.2      # a face is skipped if another person's nose or eye lies in it (grown by this)
EMIT_EVERY_S = 1.0        # the window gets the labels at least this often when they do not change

NOSE_EYES = (0, 1, 2)     # COCO keypoints used to tie a face to a person


# -- storage ------------------------------------------------------------------

def identity_dir() -> Path:
    return IDENTITY_DIR


def normalized(vector) -> np.ndarray:
    v = np.asarray(vector, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def clean_label(text: str) -> tuple[str | None, str]:
    """(label, "") or (None, reason). Printable ASCII only: the live view draws
    labels with OpenCV's Hershey font, which has no other characters."""
    label = " ".join(str(text).split())
    if not label:
        return None, "Enter a display name or alias."
    if len(label) > LABEL_MAX_CHARS:
        return None, f"Use at most {LABEL_MAX_CHARS} characters."
    if any(not (32 <= ord(ch) < 127) for ch in label):
        return None, "Use plain English letters, digits and punctuation (the video font has no others)."
    return label, ""


@dataclass
class Profile:
    profile_id: str
    display_label: str
    created_at: str
    consent_at: str
    embeddings: np.ndarray           # (n, 128) unit vectors; no photos are kept
    model_id: str = MODEL_ID
    enabled: bool = True

    @property
    def compatible(self) -> bool:
        return self.model_id == MODEL_ID and len(self.embeddings) > 0

    def to_json(self) -> dict:
        return {"profile_id": self.profile_id, "display_label": self.display_label,
                "created_at": self.created_at, "consent_at": self.consent_at,
                "model_id": self.model_id, "enabled": self.enabled,
                "embeddings": [[round(float(x), 6) for x in row] for row in self.embeddings]}

    @classmethod
    def from_json(cls, data: dict) -> "Profile":
        rows = np.array(data.get("embeddings") or [], dtype=np.float32).reshape(-1, 128)
        return cls(str(data["profile_id"]), str(data["display_label"]), str(data.get("created_at", "")),
                   str(data.get("consent_at", "")), np.array([normalized(r) for r in rows], dtype=np.float32)
                   .reshape(-1, 128), str(data.get("model_id", "")), bool(data.get("enabled", True)))


class ProfileStore:
    """Up to MAX_PROFILES demo profiles in one small JSON file under runtime/.
    GUI thread only. Saves are atomic (write a temp file, then replace)."""

    def __init__(self, directory: Path | None = None):
        self.directory = Path(directory) if directory is not None else identity_dir()
        self.path = self.directory / PROFILE_FILE_NAME
        self.profiles: list[Profile] = []
        self.error = ""
        self.load()

    def load(self) -> None:
        self.profiles, self.error = [], ""
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.profiles = [Profile.from_json(p) for p in data.get("profiles", [])][:MAX_PROFILES]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.error = f"Could not read {self.path.name}: {type(exc).__name__}"

    def save(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = {"version": STORE_VERSION, "model_id": MODEL_ID,
                   "note": "Demo identity descriptors only (no photos). Delete this file to remove them.",
                   "profiles": [p.to_json() for p in self.profiles]}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    def get(self, profile_id: str) -> Profile | None:
        return next((p for p in self.profiles if p.profile_id == profile_id), None)

    def add(self, label: str, embeddings, consent_at: str | None = None) -> Profile:
        clean, reason = clean_label(label)
        if clean is None:
            raise ValueError(reason)
        if len(self.profiles) >= MAX_PROFILES:
            raise ValueError(f"The demo holds at most {MAX_PROFILES} profiles. Delete one first.")
        if any(p.display_label.lower() == clean.lower() for p in self.profiles):
            raise ValueError("Another profile already uses this name.")
        rows = [normalized(e) for e in embeddings]
        if not rows:
            raise ValueError("Add at least one usable photo.")
        if len(rows) > MAX_DESCRIPTORS:
            raise ValueError(f"A profile holds at most {MAX_DESCRIPTORS} face views.")
        now = datetime.now().isoformat(timespec="seconds")
        profile = Profile(secrets.token_hex(8), clean, now, consent_at or now, np.array(rows, dtype=np.float32))
        self.profiles.append(profile)
        self.save()
        return profile

    def add_descriptors(self, profile_id: str, descriptors) -> int:
        """Append camera top-up views to a profile; refuses (changing nothing)
        a batch that would pass MAX_DESCRIPTORS. Returns how many were added."""
        profile = self._require(profile_id)
        rows = [normalized(d) for d in descriptors]
        if len(profile.embeddings) + len(rows) > MAX_DESCRIPTORS:
            raise ValueError(f"A profile holds at most {MAX_DESCRIPTORS} face views "
                             f"({len(profile.embeddings)} stored).")
        if rows:
            profile.embeddings = np.vstack([profile.embeddings, np.array(rows, dtype=np.float32)])
            self.save()
        return len(rows)

    def rename(self, profile_id: str, label: str) -> None:
        clean, reason = clean_label(label)
        if clean is None:
            raise ValueError(reason)
        if any(p.display_label.lower() == clean.lower() and p.profile_id != profile_id for p in self.profiles):
            raise ValueError("Another profile already uses this name.")
        self._require(profile_id).display_label = clean
        self.save()

    def set_enabled(self, profile_id: str, enabled: bool) -> None:
        self._require(profile_id).enabled = bool(enabled)
        self.save()

    def delete(self, profile_id: str) -> None:
        self._require(profile_id)
        self.profiles = [p for p in self.profiles if p.profile_id != profile_id]
        if self.profiles:
            self.save()
        else:
            self.delete_all()

    def delete_all(self) -> None:
        """Remove every profile and the identity folder (descriptors and metadata)."""
        self.profiles = []
        if self.directory.exists():
            shutil.rmtree(self.directory)

    def snapshot(self) -> tuple:
        """Immutable (profile_id, label, embeddings) for enabled, compatible profiles."""
        return tuple((p.profile_id, p.display_label, p.embeddings.copy())
                     for p in self.profiles if p.enabled and p.compatible)

    def _require(self, profile_id: str) -> Profile:
        profile = self.get(profile_id)
        if profile is None:
            raise KeyError(profile_id)
        return profile


class IdentityControl:
    """What the GUI tells the camera thread: on/off and the enrolled profiles.
    Thread-safe; the camera thread only reads snapshots."""

    def __init__(self, enabled: bool = False, profiles: tuple = ()):
        self._lock = threading.Lock()
        self._enabled = bool(enabled)
        self._profiles = tuple(profiles)
        self._version = 0

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if self._enabled != bool(enabled):
                self._enabled = bool(enabled)
                self._version += 1

    def set_profiles(self, profiles: tuple) -> None:
        with self._lock:
            self._profiles = tuple(profiles)
            self._version += 1

    def snapshot(self) -> tuple[bool, tuple, int]:
        with self._lock:
            return self._enabled, self._profiles, self._version


# -- models -------------------------------------------------------------------

def model_paths(model_dir: Path | None = None) -> tuple[Path, Path]:
    base = Path(model_dir) if model_dir is not None else MODEL_DIR
    return base / DETECTOR_FILE, base / RECOGNIZER_FILE


def models_missing(model_dir: Path | None = None) -> list[str]:
    return [p.name for p in model_paths(model_dir) if not (p.is_file() and p.stat().st_size > 0)]


class FaceModels:
    """OpenCV YuNet + SFace. One instance per thread (OpenCV DNN nets are not
    shared between threads). Raises FileNotFoundError when a file is missing."""
    backend = "OpenCV YuNet + SFace (CPU)"

    def __init__(self, model_dir: Path | None = None):
        import cv2
        missing = models_missing(model_dir)
        if missing:
            raise FileNotFoundError("Missing in models/: " + ", ".join(missing))
        detector, recognizer = model_paths(model_dir)
        self._cv2 = cv2
        self._detector = cv2.FaceDetectorYN.create(str(detector), "", (320, 320), 0.6, 0.3, 50)
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer), "")

    def detect(self, image) -> np.ndarray:
        """Faces as rows [x, y, w, h, 10 landmark coordinates, score] in image pixels."""
        h, w = image.shape[:2]
        self._detector.setInputSize((int(w), int(h)))
        _ok, faces = self._detector.detect(image)
        return np.empty((0, 15), dtype=np.float32) if faces is None else np.asarray(faces, dtype=np.float32)

    def embed(self, image, face_row) -> np.ndarray:
        aligned = self._recognizer.alignCrop(image, np.asarray(face_row, dtype=np.float32))
        return normalized(self._recognizer.feature(aligned))


def read_image(path) -> np.ndarray | None:
    """Read a photo (any path, including non-ASCII names on Windows). Returns BGR or None."""
    import cv2
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        return None
    longest = max(image.shape[:2])
    if longest > 1600:  # phone photos: smaller is faster and detects as well
        scale = 1600 / longest
        image = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)),
                           interpolation=cv2.INTER_AREA)
    return image


def _single_face(models, image):
    """(face row, "") for one large, clear face alone in the image, else (None, guidance)."""
    if image is None:
        return None, "Could not open this image."
    faces = [f for f in models.detect(image) if f[-1] >= 0.6]
    if not faces:
        return None, "No face found. Use a clear, front-facing photo."
    faces.sort(key=lambda f: -float(f[2] * f[3]))
    best = faces[0]
    if len(faces) > 1 and float(faces[1][2] * faces[1][3]) > 0.25 * float(best[2] * best[3]):
        return None, "More than one face. Use or crop a photo with only this person."
    if float(best[2]) < ENROLL_FACE_MIN_PX:
        return None, "The face is too small. Move closer or crop the photo around the face."
    if float(best[-1]) < ENROLL_SCORE_MIN:
        return None, "The face is unclear. Use a sharper, well-lit, front-facing photo."
    return best, ""


def enrolment_descriptor(models, image) -> tuple[np.ndarray | None, str]:
    """(descriptor, "") for a usable enrolment photo, else (None, guidance)."""
    face, reason = _single_face(models, image)
    return (None, reason) if face is None else (models.embed(image, face), "")


def camera_view_descriptor(models, frame) -> tuple[np.ndarray | None, str]:
    """(descriptor, "") for a camera top-up frame: the enrolment checks plus the
    live quality gate (sharp, not turned or tilted); else (None, reason)."""
    face, reason = _single_face(models, frame)
    if face is None:
        return None, reason
    usable, why = face_quality(frame, face)
    return (models.embed(frame, face), "") if usable else (None, f"Face {why}.")


def consistency_problem(descriptor, accepted) -> str:
    """"" when the descriptor matches EVERY accepted descriptor of its profile
    (>= SAME_PROFILE_MIN), else guidance. Catches a wrong person's photo (F8)."""
    if len(accepted) == 0:
        return ""
    scores = np.asarray(accepted, dtype=np.float32).reshape(-1, 128) @ normalized(descriptor)
    if float(scores.min()) >= SAME_PROFILE_MIN:
        return ""
    return "does not look like this person's other photos; check it is the same person or use a clearer one"


def similar_profile(descriptor, profiles, exclude_id: str | None = None):
    """(label, score) of the most similar OTHER stored profile at or above
    SIMILAR_PROFILE, enabled or not (Profile objects); else None."""
    e = normalized(descriptor)
    best = None
    for p in profiles:
        if p.profile_id == exclude_id or not p.compatible:
            continue
        score = float(np.max(p.embeddings @ e))
        if score >= SIMILAR_PROFILE and (best is None or score > best[1]):
            best = (p.display_label, score)
    return best


# -- matching -----------------------------------------------------------------

def similarities(embedding, profiles: tuple) -> list[tuple[float, str]]:
    """[(best cosine similarity to that profile's descriptors, profile_id)], best first."""
    e = normalized(embedding)
    scores = [(float(np.max(emb @ e)) if len(emb) else -1.0, pid) for pid, _label, emb in profiles]
    return sorted(scores, reverse=True)


MATCH, STRANGER, ABSTAIN = "match", "stranger", "abstain"


def classify(scores: list[tuple[float, str]]) -> tuple[str, str | None, float]:
    """One usable face: MATCH (a profile above MATCH_MIN and MATCH_MARGIN ahead
    of the next-best), STRANGER (below STRANGER_MAX for every profile) or
    ABSTAIN (anything in between: changes nothing)."""
    if not scores:
        return ABSTAIN, None, 0.0
    best, pid = scores[0]
    second = scores[1][0] if len(scores) > 1 else -1.0
    if best >= MATCH_MIN and best - second >= MATCH_MARGIN:
        return MATCH, pid, best
    if best < STRANGER_MAX:
        return STRANGER, None, best
    return ABSTAIN, None, best


def decide(scores: list[tuple[float, str]]) -> tuple[str | None, float]:
    """The profile an observation matches, or None; see classify()."""
    kind, pid, best = classify(scores)
    return (pid if kind == MATCH else None), best


def face_quality(frame, face_row, scale: float = 1.0) -> tuple[bool, str]:
    """(True, "") when a live face is good enough to judge: detector score,
    width (in original frame pixels: `scale` is the crop's shrink factor), nose
    between the eyes (not turned), eye line level (not tilted) and a sharp crop.
    All-zero landmarks (test fakes) skip the turn and tilt checks."""
    import cv2
    x, y, w, h = (float(v) for v in face_row[:4])
    if float(face_row[-1]) < LIVE_SCORE_MIN:
        return False, "low detector score"
    if w / scale < LIVE_FACE_MIN_PX:
        return False, "face too small"
    marks = np.asarray(face_row[4:14], dtype=np.float32)
    if np.any(marks):
        (rx, ry), (lx, ly), (nx, _ny) = marks[0:2], marks[2:4], marks[4:6]
        span = abs(lx - rx)
        if span <= 0 or not (min(rx, lx) + TURN_EYE_MARGIN * span <= nx <= max(rx, lx) - TURN_EYE_MARGIN * span):
            return False, "face turned"
        dx, dy = (lx - rx, ly - ry) if lx >= rx else (rx - lx, ry - ly)
        if abs(np.degrees(np.arctan2(dy, dx))) > TILT_MAX_DEG:
            return False, "head tilted"
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(fw, int(x + w)), min(fh, int(y + h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False, "face outside the frame"
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < LIVE_SHARPNESS_MIN:
        return False, "blurred"
    return True, ""


def current_pose(track, t: float):
    """(joints, confs) of this track from THIS frame (history.latest at time t),
    else (None, None): stale Track.joints are never used for a head crop."""
    history = getattr(track, "history", None)
    latest = history.latest if history is not None else None
    if latest is None or latest.t != t:
        return None, None
    return latest.joints, latest.confs


def head_plan(box, joints, confs) -> tuple[np.ndarray, float, float, str]:
    """(centre, side, roll degrees, source) of a head crop: roll from the eye
    line when both eyes are confident, else from the hip-to-shoulder axis, else
    the top of the box with 0 degrees. Roll is clockwise in the image (y down)."""
    def seen(i, conf_min=0.0):
        return (joints is not None and np.isfinite(joints[i]).all()
                and (confs is None or conf_min <= 0 or float(confs[i]) >= conf_min))
    if seen(1, EYE_CONF_MIN) and seen(2, EYE_CONF_MIN):
        left, right = joints[1].astype(np.float64), joints[2].astype(np.float64)  # COCO 1 = person's left eye
        distance = float(np.hypot(*(left - right)))
        if distance >= 4:
            roll = float(np.degrees(np.arctan2(left[1] - right[1], left[0] - right[0])))
            centre = joints[0].astype(np.float64) if seen(0) else (left + right) / 2
            return centre, HEAD_EYE_SCALE * distance, roll, "eyes"
    if joints is not None:
        shoulders, hips = joint_midpoint(joints, SHOULDERS), joint_midpoint(joints, HIPS)
        if shoulders is not None and hips is not None:
            up = (shoulders - hips).astype(np.float64)
            length = float(np.hypot(*up))
            if length >= 10:
                roll = float(np.degrees(np.arctan2(up[0], -up[1])))
                return shoulders + up * HEAD_ABOVE_SHOULDER, HEAD_TORSO_SCALE * length, roll, "torso"
    x1, y1, x2, _y2 = (float(v) for v in box)
    side = max(1.0, x2 - x1)
    return np.array([(x1 + x2) / 2, y1 + side / 2]), side, 0.0, "box"


def warp_head(frame, centre, side: float, roll: float):
    """(crop, matrix, scale): a square crop around `centre`, rotated by `roll`
    so the head is upright, at most HEAD_CROP_SIZE pixels and never enlarged.
    `matrix` maps frame pixels to crop pixels."""
    import cv2
    out = int(max(16, min(HEAD_CROP_SIZE, round(side))))
    scale = out / max(float(side), 1.0)
    cx, cy = float(centre[0]), float(centre[1])
    matrix = cv2.getRotationMatrix2D((cx, cy), float(roll), scale)
    matrix[0, 2] += out / 2 - cx
    matrix[1, 2] += out / 2 - cy
    crop = cv2.warpAffine(frame, matrix, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return crop, matrix, scale


def face_box_in_frame(face_row, matrix) -> tuple[float, float, float, float]:
    """The face box of a crop, mapped back to frame pixels (bounding box of its corners)."""
    import cv2
    x, y, w, h = (float(v) for v in face_row[:4])
    inverse = cv2.invertAffineTransform(matrix)
    corners = np.array([[x, y, 1], [x + w, y, 1], [x, y + h, 1], [x + w, y + h, 1]], dtype=np.float64)
    points = corners @ inverse.T
    return float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())


def head_points(joints, confs) -> list:
    """This frame's nose (already confidence-gated by the pose filter) and its
    eyes when at least EYE_CONF_MIN confident."""
    if joints is None:
        return []
    return [joints[i] for i in NOSE_EYES if np.isfinite(joints[i]).all()
            and (i == 0 or confs is None or float(confs[i]) >= EYE_CONF_MIN)]


def holds_other_head(box, points) -> bool:
    """True when any of these (other people's nose/eye) points lies in the grown box."""
    x1, y1, x2, y2 = box
    gx, gy = EXCLUSIVE_GROW * (x2 - x1), EXCLUSIVE_GROW * (y2 - y1)
    return any(x1 - gx <= px <= x2 + gx and y1 - gy <= py <= y2 + gy for px, py in points)


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _TrackVotes:
    label: str | None = None          # profile_id currently shown
    run_pid: str | None = None        # profile of the current run of agreeing MATCHes
    run: list = field(default_factory=list)  # their (t, score)
    strangers: int = 0                # STRANGER observations since the label's last MATCH
    last_match_t: float | None = None # time of the label's last MATCH
    scores: deque = field(default_factory=lambda: deque(maxlen=VOTE_WINDOW))  # the label's recent MATCH scores


class IdentityMatcher:
    """Turns three-way face observations into a cautious, track-level label:
    Unknown -> Confirmed (VOTES_NEEDED agreeing MATCHes) -> Carried (no MATCH
    for CONFIRMED_FRESH_S) and back to Unknown only on STRANGER_DROP strangers,
    a controlled switch, invalidation, or the profile going away. ABSTAIN never
    changes anything. Pure logic (no OpenCV): camera thread only."""

    def __init__(self):
        self.profiles: tuple = ()
        self.tracks: dict[int, _TrackVotes] = {}
        self.conflicts = 0

    def set_profiles(self, profiles: tuple) -> None:
        self.profiles = tuple(profiles)
        known = {pid for pid, _l, _e in self.profiles}
        for tid, state in self.tracks.items():  # a deleted or disabled profile is dropped at once
            if state.label not in known:
                self.invalidate(tid)
            elif state.run_pid not in known:
                state.run_pid, state.run = None, []

    def invalidate(self, track_id: int) -> None:
        """Back to Unknown until fresh faces confirm the person again."""
        if track_id in self.tracks:
            self.tracks[track_id] = _TrackVotes()

    def observe(self, track_id: int, t: float, embedding) -> tuple[str, str | None, float]:
        """One face of this track; None = no usable face (ABSTAIN)."""
        state = self.tracks.setdefault(track_id, _TrackVotes())
        if embedding is None:
            return ABSTAIN, None, 0.0
        kind, pid, score = classify(similarities(embedding, self.profiles))
        if kind == MATCH and pid == state.label:
            state.last_match_t, state.strangers = t, 0
            state.scores.append(score)
            state.run_pid, state.run = None, []
        elif kind == MATCH:
            if pid != state.run_pid:
                state.run_pid, state.run = pid, []
            state.run = [(rt, sc) for rt, sc in state.run if t - rt <= VOTE_MAX_AGE_S] + [(t, score)]
            if len(state.run) >= VOTES_NEEDED:  # a first name, or a controlled switch
                state.label, state.last_match_t, state.strangers = pid, t, 0
                state.scores = deque((sc for _rt, sc in state.run), maxlen=VOTE_WINDOW)
                state.run_pid, state.run = None, []
        elif kind == STRANGER:
            state.run_pid, state.run = None, []
            if state.label is not None:
                state.strangers += 1
                if state.strangers >= STRANGER_DROP:
                    self.invalidate(track_id)
        return kind, pid, score

    def labels(self, active_ids, t: float) -> dict[int, str | None]:
        """{track id: profile_id or None} for every track the tracker still
        holds (seen or missed); forgets the tracks it dropped."""
        active = set(active_ids)
        for tid in list(self.tracks):
            if tid not in active:
                del self.tracks[tid]
        # One profile names at most one person at a time: the stronger evidence keeps it.
        by_profile: dict[str, list[int]] = {}
        for tid, state in self.tracks.items():
            if state.label is not None:
                by_profile.setdefault(state.label, []).append(tid)
        for tids in by_profile.values():
            if len(tids) > 1:
                self.conflicts += 1
                keep = max(tids, key=lambda tid: (float(np.mean(self.tracks[tid].scores or [0.0])), -tid))
                for tid in tids:
                    if tid != keep:
                        self.invalidate(tid)
        return {tid: (self.tracks[tid].label if tid in self.tracks else None) for tid in active}

    def state_of(self, track_id: int, t: float) -> str:
        state = self.tracks.get(track_id)
        if state is None or state.label is None:
            return "Unknown"
        return "Confirmed" if t - state.last_match_t <= CONFIRMED_FRESH_S else "Carried"

    def evidence_age(self, track_id: int, t: float) -> float | None:
        """Seconds since the shown name's last MATCH; None without a name."""
        state = self.tracks.get(track_id)
        return None if state is None or state.label is None else t - state.last_match_t


# -- linking faces to tracked people ------------------------------------------

def assign_faces(faces: np.ndarray, people: list[tuple[int, tuple, np.ndarray | None]]) -> dict[int, int]:
    """{track id: face row index}. A face belongs to a person when its centre
    lies in the upper part of that person's box and, if the person's nose or eyes
    are visible, one of them lies in the face box (grown by 30 %). Each face and
    each person is used once; ambiguous faces (fitting two people) are skipped."""
    fits: dict[int, list[int]] = {}
    for fi, face in enumerate(faces):
        x, y, w, h = (float(v) for v in face[:4])
        cx, cy = x + w / 2, y + h / 2
        gx, gy = 0.3 * w, 0.3 * h
        for tid, box, joints in people:
            x1, y1, x2, y2 = box
            if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                continue
            if joints is not None:
                head = [joints[i] for i in NOSE_EYES
                        if i < len(joints) and np.isfinite(joints[i]).all() and joints[i][0] > 0 and joints[i][1] > 0]
                if head and not any(x - gx <= px <= x + w + gx and y - gy <= py <= y + h + gy for px, py in head):
                    continue
            elif cy > y1 + 0.5 * (y2 - y1):
                continue
            fits.setdefault(fi, []).append(tid)
    taken, result = set(), {}
    for fi, tids in fits.items():
        if len(tids) == 1 and tids[0] not in taken:
            taken.add(tids[0])
            result[tids[0]] = fi
    return result


# -- camera-thread engine -----------------------------------------------------

@dataclass
class IdentityResult:
    labels: dict           # {track id: display label or "Unknown"} for every held track
    status: dict           # {"enabled", "state", "backend", "ms", "profiles", "detail"}
    states: dict = field(default_factory=dict)          # {track id: "Unknown" / "Confirmed" / "Carried"}
    evidence_age_s: dict = field(default_factory=dict)  # {track id: seconds since the name's last MATCH}


class IdentityEngine:
    """Camera-thread side. Call process() once per frame AFTER the fall pipeline;
    it never touches tracker state. Loads the models lazily when first needed."""

    def __init__(self, control: IdentityControl, model_factory=FaceModels):
        self.control = control
        self.model_factory = model_factory
        self.models = None
        self.matcher = IdentityMatcher()
        self._version = -1
        self._last_run = -1e9
        self._last_emit = -1e9
        self._last_payload = None
        self.ms = 0.0
        self.state = "off"         # off / ready / missing / error
        self.detail = ""
        self.labels: dict[int, str] = {}
        self.states: dict[int, str] = {}
        self.evidence: dict[int, float] = {}
        self._overlapping: set = set()  # pairs of upright track IDs overlapping now

    def _sync(self) -> tuple[bool, tuple]:
        enabled, profiles, version = self.control.snapshot()
        if version != self._version:
            self._version = version
            self.matcher.set_profiles(profiles)
            if self.state in ("missing", "error") and enabled:
                self.state, self.models = "off", None  # retry after a change from the window
        return enabled, profiles

    def process(self, frame, tracks, t: float) -> IdentityResult | None:
        """Update labels for this frame. Returns a result when the window should
        hear about it (labels or status changed, or EMIT_EVERY_S passed)."""
        enabled, profiles = self._sync()
        visible = [tr for tr in tracks if getattr(tr, "misses", 0) == 0]
        held = [tr.id for tr in tracks]  # names are held while the tracker holds the track (F1)
        if not enabled or not profiles:
            self.labels, self.states, self.evidence = {}, {}, {}
            self.matcher.tracks.clear()
            if not enabled:
                self.state, self.detail = "off", ""
            elif self.state not in ("missing", "error"):
                self.state, self.detail = "no_profiles", ""
        elif self.state not in ("missing", "error") and t - self._last_run >= IDENTITY_INTERVAL_S:
            self._last_run = t
            try:
                self._run(frame, visible, t)
                self.state = "ready"
            except FileNotFoundError as exc:
                self.state, self.detail, self.labels = "missing", str(exc), {}
                self.states, self.evidence = {}, {}
            except Exception as exc:  # identity must never stop fall monitoring
                self.state, self.detail, self.labels = "error", f"{type(exc).__name__}: {exc}", {}
                self.states, self.evidence = {}, {}
                self.models = None
        if enabled and profiles and self.state == "ready":
            self._guard_overlaps(visible)
            names = {pid: label for pid, label, _e in profiles}
            current = self.matcher.labels(held, t)
            self.labels = {tid: names.get(current.get(tid)) or "Unknown" for tid in held}
            self.states = {tid: self.matcher.state_of(tid, t) for tid in held}
            self.evidence = {tid: round(age, 1) for tid in held
                             if (age := self.matcher.evidence_age(tid, t)) is not None}
        status = {"enabled": enabled, "state": self.state, "backend": FaceModels.backend,
                  "ms": round(self.ms, 1), "profiles": len(profiles), "detail": self.detail,
                  "conflicts": self.matcher.conflicts}
        payload = (tuple(sorted(self.labels.items())), tuple(sorted(self.states.items())),
                   tuple(sorted((k, v) for k, v in status.items() if k != "ms")))
        if payload != self._last_payload or t - self._last_emit >= EMIT_EVERY_S:
            self._last_payload, self._last_emit = payload, t
            return IdentityResult(dict(self.labels), status, dict(self.states), dict(self.evidence))
        return None

    def _guard_overlaps(self, visible) -> None:
        """When two visible upright people start to overlap heavily the tracker
        may swap their IDs: both names go back to Unknown until fresh faces
        confirm them (never a wrong name)."""
        upright = [tr for tr in visible if torso_upright(getattr(tr, "joints", None))]
        now = set()
        for i, a in enumerate(upright):
            for b in upright[i + 1:]:
                if box_iou(a.box, b.box) >= OVERLAP_INVALIDATE_IOU:
                    now.add(frozenset((a.id, b.id)))
        for pair in now - self._overlapping:
            for tid in pair:
                self.matcher.invalidate(tid)
        self._overlapping = now

    def _run(self, frame, visible, t: float) -> None:
        """One identity pass: for each visible person, an upright head crop from
        this frame's keypoints (YuNet + SFace on the crop only)."""
        if self.models is None:
            self.models = self.model_factory()
        start = time.perf_counter()
        poses = {tr.id: current_pose(tr, t) for tr in visible}
        heads = {tid: head_points(joints, confs) for tid, (joints, confs) in poses.items()}
        for tr in visible:
            joints, confs = poses[tr.id]
            others = [point for tid, points in heads.items() if tid != tr.id for point in points]
            self.matcher.observe(tr.id, t, self._head_descriptor(frame, tr.box, joints, confs, others))
        took = (time.perf_counter() - start) * 1000.0
        self.ms = took if self.ms == 0 else self.ms + 0.3 * (took - self.ms)

    def _head_descriptor(self, frame, box, joints, confs, others):
        """The descriptor of this person's face, or None (ABSTAIN) when no usable
        face is found, or the face found holds someone else's nose or eye."""
        centre, side, roll, source = head_plan(box, joints, confs)
        extra = () if source == "eyes" else RETRY_ANGLES_DEG  # retry only when the eyes did not give the roll
        for offset in (0.0,) + tuple(extra):
            crop, matrix, scale = warp_head(frame, centre, side, roll + offset)
            face = self._central_face(crop, scale)
            if face is None:
                continue
            if holds_other_head(face_box_in_frame(face, matrix), others):
                return None
            if face_quality(crop, face, scale)[0]:
                return self.models.embed(crop, face)
        return None

    def _central_face(self, crop, scale: float):
        """The detected face nearest the crop centre (within half the crop),
        large enough in frame pixels; None if there is none."""
        half = crop.shape[0] / 2
        best, best_d = None, half
        for face in self.models.detect(crop):
            if float(face[-1]) < LIVE_SCORE_MIN or float(face[2]) / scale < LIVE_FACE_MIN_PX:
                continue
            d = float(np.hypot(face[0] + face[2] / 2 - half, face[1] + face[3] / 2 - half))
            if d <= best_d:
                best, best_d = face, d
        return best


ID_BGR = (255, 200, 90)  # light blue tag (OpenCV BGR); distinct from the posture colours


def draw_identity_labels(frame, tracks, labels: dict) -> None:
    """Draw "ID: <name>" / "ID: Unknown" under each visible person's box, on a
    DISPLAY copy only (the camera thread never draws this on recorded frames)."""
    import cv2
    for tr in tracks:
        if getattr(tr, "misses", 0) != 0 or tr.id not in labels:
            continue
        x1, _y1, _x2, y2 = (int(v) for v in tr.box)
        text = f"ID: {labels[tr.id]}"
        y = min(frame.shape[0] - 8, y2 + 20)
        cv2.putText(frame, text, (max(4, x1), y), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (max(4, x1), y), cv2.FONT_HERSHEY_SIMPLEX, .6, ID_BGR, 2, cv2.LINE_AA)
