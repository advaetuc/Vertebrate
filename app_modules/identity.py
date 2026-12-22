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
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent
IDENTITY_DIR = APP_DIR / "runtime" / "identity"   # Git-ignored with runtime/
PROFILE_FILE_NAME = "profiles.json"
MODEL_DIR = APP_DIR / "models"
DETECTOR_FILE = "face_detection_yunet_2023mar.onnx"     # OpenCV Zoo, MIT
RECOGNIZER_FILE = "face_recognition_sface_2021dec.onnx"  # OpenCV Zoo, Apache-2.0
MODEL_ID = "opencv-yunet-2023mar+sface-2021dec"          # descriptors are only comparable within one model
STORE_VERSION = 1

MAX_PROFILES = 3
MAX_PHOTOS = 5            # descriptors kept per profile
LABEL_MAX_CHARS = 24      # labels are drawn with OpenCV's ASCII-only font

# Provisional gates. They are NOT validated accuracy figures: tune them with the
# validation clips described in docs/PERSON_IDENTITY_DEMO.md before a demo.
ENROLL_SCORE_MIN = 0.90   # face detector confidence for an enrolment photo
ENROLL_FACE_MIN_PX = 80   # face width in an enrolment photo
LIVE_SCORE_MIN = 0.85     # face detector confidence for a live face
LIVE_FACE_MIN_PX = 40     # face width in the live view (smaller faces are not judged)
MATCH_MIN = 0.45          # cosine similarity of the best profile (OpenCV's own LFW cut-off is 0.363)
MATCH_MARGIN = 0.08       # ...and at least this much above the next-best profile
SIMILAR_PROFILE = 0.40    # an enrolment photo this close to ANOTHER profile is refused
VOTE_WINDOW = 6           # recent face observations kept per track
VOTES_NEEDED = 3          # agreeing observations before a label is shown (or switched)
VOTE_MAX_AGE_S = 6.0      # older observations are forgotten
DROP_AFTER_MISMATCHES = 4 # a shown label goes back to Unknown after this many recent
                          # observations of the face that do not support it
IDENTITY_INTERVAL_S = 0.5 # faces are looked for at most this often (camera thread)
DETECT_MAX_WIDTH = 960    # the frame is shrunk to this width for face detection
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
        rows = [normalized(e) for e in embeddings][:MAX_PHOTOS]
        if not rows:
            raise ValueError("Add at least one usable photo.")
        now = datetime.now().isoformat(timespec="seconds")
        profile = Profile(secrets.token_hex(8), clean, now, consent_at or now, np.array(rows, dtype=np.float32))
        self.profiles.append(profile)
        self.save()
        return profile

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


def enrolment_descriptor(models, image) -> tuple[np.ndarray | None, str]:
    """(descriptor, "") for a usable enrolment photo, else (None, guidance)."""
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
    return models.embed(image, best), ""


# -- matching -----------------------------------------------------------------

def similarities(embedding, profiles: tuple) -> list[tuple[float, str]]:
    """[(best cosine similarity to that profile's descriptors, profile_id)], best first."""
    e = normalized(embedding)
    scores = [(float(np.max(emb @ e)) if len(emb) else -1.0, pid) for pid, _label, emb in profiles]
    return sorted(scores, reverse=True)


def decide(scores: list[tuple[float, str]]) -> tuple[str | None, float]:
    """One observation's vote: a profile only above MATCH_MIN AND MATCH_MARGIN
    ahead of the next-best profile; otherwise None (Unknown)."""
    if not scores:
        return None, 0.0
    best, pid = scores[0]
    second = scores[1][0] if len(scores) > 1 else -1.0
    if best >= MATCH_MIN and best - second >= MATCH_MARGIN:
        return pid, best
    return None, best


@dataclass
class _TrackVotes:
    votes: deque = field(default_factory=lambda: deque(maxlen=VOTE_WINDOW))  # (t, profile_id | None, score)
    label: str | None = None   # profile_id currently shown


class IdentityMatcher:
    """Turns per-observation votes into a cautious, track-level label.
    Pure logic (no OpenCV): one instance per camera session, camera thread only."""

    def __init__(self):
        self.profiles: tuple = ()
        self.tracks: dict[int, _TrackVotes] = {}
        self.conflicts = 0

    def set_profiles(self, profiles: tuple) -> None:
        self.profiles = tuple(profiles)
        known = {pid for pid, _l, _e in self.profiles}
        for state in self.tracks.values():  # a deleted or disabled profile is dropped at once
            if state.label not in known:
                state.label = None
            state.votes = deque(((t, v if v in known else None, s) for t, v, s in state.votes),
                                maxlen=VOTE_WINDOW)

    def observe(self, track_id: int, t: float, embedding) -> tuple[str | None, float]:
        vote = decide(similarities(embedding, self.profiles))
        self.tracks.setdefault(track_id, _TrackVotes()).votes.append((t, vote[0], vote[1]))
        return vote

    def labels(self, active_ids, t: float) -> dict[int, str | None]:
        """{track id: profile_id or None} for the active tracks; forgets the others."""
        active = set(active_ids)
        for tid in list(self.tracks):
            if tid not in active:
                del self.tracks[tid]
        proposals: dict[int, tuple[str | None, float]] = {}
        for tid, state in self.tracks.items():
            recent = [(v, s) for vt, v, s in state.votes if t - vt <= VOTE_MAX_AGE_S]
            counts = Counter(v for v, _s in recent if v is not None)
            leader, count = counts.most_common(1)[0] if counts else (None, 0)
            others = sum(c for p, c in counts.items() if p != leader)
            label = state.label
            if leader is not None and count >= VOTES_NEEDED and others == 0 and leader != label:
                label = leader            # a first label, or a controlled switch
            if label is not None:
                against = sum(1 for v, _s in recent if v != label)
                if against >= DROP_AFTER_MISMATCHES and counts.get(label, 0) == 0:
                    label = None          # the face is seen and keeps not matching
            mean = float(np.mean([s for v, s in recent if v == label])) if label and counts.get(label) else 0.0
            proposals[tid] = (label, mean)
        # One profile names at most one person at a time: the stronger evidence keeps it.
        by_profile: dict[str, list[int]] = {}
        for tid, (label, _mean) in proposals.items():
            if label is not None:
                by_profile.setdefault(label, []).append(tid)
        result = {tid: label for tid, (label, _m) in proposals.items()}
        for label, tids in by_profile.items():
            if len(tids) > 1:
                self.conflicts += 1
                keep = max(tids, key=lambda tid: (proposals[tid][1], -tid))
                for tid in tids:
                    if tid != keep:
                        result[tid] = None
        for tid, label in result.items():
            self.tracks[tid].label = label
        return {tid: result.get(tid) for tid in active}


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
    labels: dict           # {track id: display label or "Unknown"} for people in view
    status: dict           # {"enabled", "state", "backend", "ms", "profiles", "detail"}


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
        if not enabled or not profiles:
            self.labels = {}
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
            except Exception as exc:  # identity must never stop fall monitoring
                self.state, self.detail, self.labels = "error", f"{type(exc).__name__}: {exc}", {}
                self.models = None
        if enabled and profiles and self.state == "ready":
            names = {pid: label for pid, label, _e in profiles}
            current = self.matcher.labels([tr.id for tr in visible], t)
            self.labels = {tr.id: names.get(current.get(tr.id)) or "Unknown" for tr in visible}
        status = {"enabled": enabled, "state": self.state, "backend": FaceModels.backend,
                  "ms": round(self.ms, 1), "profiles": len(profiles), "detail": self.detail,
                  "conflicts": self.matcher.conflicts}
        payload = (tuple(sorted(self.labels.items())), tuple(sorted((k, v) for k, v in status.items() if k != "ms")))
        if payload != self._last_payload or t - self._last_emit >= EMIT_EVERY_S:
            self._last_payload, self._last_emit = payload, t
            return IdentityResult(dict(self.labels), status)
        return None

    def _run(self, frame, visible, t: float) -> None:
        import cv2
        if self.models is None:
            self.models = self.model_factory()
        start = time.perf_counter()
        h, w = frame.shape[:2]
        scale = min(1.0, DETECT_MAX_WIDTH / float(w))
        small = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else frame
        faces = self.models.detect(small)
        if len(faces):
            faces = faces.copy()
            faces[:, :14] /= scale  # back to full-frame pixels
            faces = faces[(faces[:, -1] >= LIVE_SCORE_MIN) & (faces[:, 2] >= LIVE_FACE_MIN_PX)]
        people = [(tr.id, tr.box, getattr(tr, "joints", None)) for tr in visible]
        for tid, fi in assign_faces(faces, people).items():
            self.matcher.observe(tid, t, self.models.embed(frame, faces[fi]))
        took = (time.perf_counter() - start) * 1000.0
        self.ms = took if self.ms == 0 else self.ms + 0.3 * (took - self.ms)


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
