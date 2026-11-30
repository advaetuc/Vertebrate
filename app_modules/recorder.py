"""Fall video: rolling recording, local compression, cache (no Qt).

The camera thread feeds every annotated frame. Frames are written (MJPEG, on a
writer thread, so detection never waits on the disk) into segments of
`interval` seconds under runtime/cache/recordings/ (Git-ignored):

- no fall confirmed during a segment -> the segment is deleted when it ends
  (it is kept for PREROLL_S more seconds, so a fall right at the start of the
  next segment still has a few seconds from before it);
- a fall confirmed during a segment -> recording does not stop at the
  interval: it goes on until the fall has ended (no confirmed person for
  FALL_END_GRACE_S, as the fall log) and the interval has passed, at most
  RECORD_MAX_S. Only the window from CLIP_BEFORE_S before the fall (its
  confirmation) to CLIP_AFTER_S after it is then compressed locally to an
  H.264 MP4 that fits Discord's upload limit (VIDEO_TARGET_BYTES) and handed
  to `on_clip`; the rest of the recording is deleted.

Compression uses OpenCV's video writer with the operating system's encoder
(AVFoundation on macOS, Media Foundation on Windows), so nothing is
downloaded and no extra package is needed. The size is met by lowering the
resolution and frame rate, and, as a last resort, by cutting the end.
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent
RECORDINGS_DIR = APP_DIR / "runtime" / "cache" / "recordings"  # Git-ignored
RECORD_INTERVAL_S = 30.0       # default length of a recording segment
RECORD_INTERVAL_RANGE = (10, 300)
RECORD_FPS = 10.0              # frames per second written (the camera runs at about 15)
RECORD_WIDTH = 640             # frames are scaled down to this width before writing
CLIP_BEFORE_S = 5.0            # the clip starts this long before the fall is confirmed...
CLIP_AFTER_S = 10.0            # ...and ends this long after it (the rest is not sent)
PREROLL_S = CLIP_BEFORE_S      # seconds of the previous segment kept for a fall early in the next
FALL_END_GRACE_S = 2.0         # a fall has ended after this long with nobody confirmed (= END_GRACE_S)
RECORD_MAX_S = 600.0           # a recording is cut after this long even if the fall goes on
WRITE_QUEUE = 64               # frames waiting for the writer; more are dropped, never waited for
MAX_REPEAT = 3                 # a slow camera frame fills at most this many video frames
DISCORD_FILE_LIMIT = 10 * 1024 * 1024  # Discord's upload limit without Nitro or boosts
VIDEO_TARGET_BYTES = 8_000_000         # the compressed clip stays under this (room to spare)
COMPRESS_STEPS = ((640, 10.0), (480, 8.0), (360, 6.0), (320, 5.0))  # width, fps, tried in order


def mp4_writer_candidates() -> list[tuple[int, str]]:
    """(capture API, FourCC) to try for an MP4 file, H.264 first."""
    found = []
    if sys.platform == "darwin" and hasattr(cv2, "CAP_AVFOUNDATION"):
        found.append((cv2.CAP_AVFOUNDATION, "avc1"))
    if sys.platform == "win32" and hasattr(cv2, "CAP_MSMF"):
        found += [(cv2.CAP_MSMF, "H264"), (cv2.CAP_MSMF, "avc1")]
    found += [(cv2.CAP_FFMPEG, "avc1"), (cv2.CAP_FFMPEG, "H264"), (cv2.CAP_FFMPEG, "mp4v")]
    return found


def _open_mp4(path: Path, size: tuple[int, int], fps: float):
    for api, fourcc in mp4_writer_candidates():
        path.unlink(missing_ok=True)
        writer = cv2.VideoWriter(str(path), api, cv2.VideoWriter.fourcc(*fourcc), fps, size)
        if writer.isOpened():
            return writer, fourcc
        writer.release()
    raise RuntimeError("no MP4 video encoder is available in this OpenCV build")


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def _source_frames(sources):
    """Frames of the sources in order. A source is (path, keep_last_s) or
    (path, keep_last_s, start_s, end_s): keep_last_s keeps only the last seconds
    of the file; start_s / end_s (seconds from its start) cut it; None = no limit."""
    for source in sources:
        path, keep_last_s = source[0], source[1]
        start_s, end_s = (source[2], source[3]) if len(source) > 2 else (None, None)
        capture = cv2.VideoCapture(str(path))
        try:
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            skip = max(0, total - int(round(keep_last_s * RECORD_FPS))) if keep_last_s is not None else 0
            if start_s is not None:
                skip = max(skip, int(round(start_s * RECORD_FPS)))
            stop = int(round(end_s * RECORD_FPS)) if end_s is not None else None
            index = 0
            while stop is None or index < stop:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                if index >= skip:
                    yield frame
                index += 1
        finally:
            capture.release()


def _encode(sources, out: Path, width: int, fps: float, max_frames: int | None = None) -> tuple[int, str, int]:
    """Write one MP4 at `width` and `fps`; returns (bytes, FourCC, frames written)."""
    writer: Any = None
    codec, written = "", 0
    size: tuple[int, int] | None = None
    step = RECORD_FPS / fps  # source frames per output frame
    next_pick = 0.0
    try:
        for index, frame in enumerate(_source_frames(sources)):
            if index + 1e-9 < next_pick:
                continue
            next_pick += step
            if size is None:
                h, w = frame.shape[:2]
                scale = min(1.0, width / w)
                size = (_even(w * scale), _even(h * scale))
                writer, codec = _open_mp4(out, size, fps)
            if frame.shape[1] != size[0] or frame.shape[0] != size[1]:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            writer.write(frame)
            written += 1
            if max_frames is not None and written >= max_frames:
                break
    finally:
        if writer is not None:
            writer.release()
    if not written or not out.is_file():
        raise RuntimeError("the recording held no readable frames")
    return out.stat().st_size, codec, written


def compress_clip(sources, out: Path, target_bytes: int = VIDEO_TARGET_BYTES) -> dict:
    """Compress MJPEG `sources` (see _source_frames) into one MP4
    at `out` no larger than `target_bytes`. Tries COMPRESS_STEPS in order, then
    cuts the end (the start of the fall matters most). Returns
    {"path", "bytes", "codec", "h264", "width", "fps", "seconds", "trimmed"}."""
    out = Path(out)
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    result: dict[str, Any] = {}
    for width, fps in COMPRESS_STEPS:
        size, codec, frames = _encode(sources, tmp, width, fps)
        result = {"width": width, "fps": fps, "frames": frames, "bytes": size, "codec": codec, "trimmed": False}
        if size <= target_bytes:
            break
    else:  # still too large at the smallest setting: keep the beginning only
        width, fps = COMPRESS_STEPS[-1]
        frames = int(result["frames"])
        for _ in range(4):
            frames = max(1, int(frames * target_bytes / max(int(result["bytes"]), 1) * 0.9))
            size, codec, frames = _encode(sources, tmp, width, fps, max_frames=frames)
            result = {"width": width, "fps": fps, "frames": frames, "bytes": size, "codec": codec, "trimmed": True}
            if size <= target_bytes:
                break
        else:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"could not compress the video under {target_bytes} bytes")
    os.replace(tmp, out)
    result.update(path=str(out), seconds=round(result["frames"] / result["fps"], 1),
                  h264=result["codec"] in ("avc1", "H264"))
    return result


def cache_size(directory: Path = RECORDINGS_DIR) -> int:
    """Bytes used by cached recordings and clips."""
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def clear_cache(directory: Path = RECORDINGS_DIR, keep=()) -> tuple[int, int]:
    """Delete cached recordings and clips except the paths in `keep` (being
    written, compressed or sent). Returns (files deleted, bytes freed)."""
    directory = Path(directory)
    keep = {str(Path(p).resolve()) for p in keep}
    files = freed = 0
    if not directory.is_dir():
        return 0, 0
    for path in sorted(directory.rglob("*"), reverse=True):
        if path.is_file() and str(path.resolve()) not in keep:
            try:
                size = path.stat().st_size
                path.unlink()
                files, freed = files + 1, freed + size
            except OSError:
                pass  # in use or already gone: try again next time
        elif path.is_dir():
            try:
                path.rmdir()  # only if empty
            except OSError:
                pass
    return files, freed


class _Segment:
    __slots__ = ("path", "start_t", "start_wall", "next_slot", "fall", "first_fall_wall", "first_fall_t",
                 "preroll", "writer", "size")

    def __init__(self, path: Path, start_t: float, start_wall: datetime):
        self.path, self.start_t, self.start_wall = path, start_t, start_wall
        self.next_slot = 0
        self.fall = False
        self.first_fall_wall: datetime | None = None
        self.first_fall_t: float | None = None  # monotonic time the fall was first confirmed
        self.preroll: _Segment | None = None  # the segment before, when the fall came early
        self.writer = None  # opened by the writer thread
        self.size: tuple[int, int] | None = None


class FallRecorder:
    """Rolling recording that keeps only the segments with a fall (see module).

    `feed()` is called by the camera thread for every frame and never blocks on
    the disk. `on_clip(info)` is called from a background thread with the
    compress_clip() result plus "started", "fall_at", "ended" (datetimes), or
    with {"error": text} when a kept recording could not be compressed."""

    def __init__(self, interval_s: float = RECORD_INTERVAL_S, on_clip=None,
                 directory: Path = RECORDINGS_DIR, target_bytes: int = VIDEO_TARGET_BYTES):
        self.interval = float(min(max(interval_s, RECORD_INTERVAL_RANGE[0]), RECORD_INTERVAL_RANGE[1]))
        self.on_clip = on_clip
        self.directory = Path(directory)
        self.target_bytes = target_bytes
        self.dropped = 0  # frames dropped because the writer fell behind
        self._segment: _Segment | None = None
        self._previous: _Segment | None = None  # last segment without a fall (pre-roll)
        self._last_alert_t: float | None = None
        self._jobs: queue.Queue = queue.Queue()
        self._busy: set[str] = set()  # files being written, compressed or awaiting compression
        self._lock = threading.Lock()
        self._writer_thread: threading.Thread | None = None
        self._compress_jobs: queue.Queue = queue.Queue()
        self._compressor: threading.Thread | None = None
        self._closed = False

    # -- camera thread ---------------------------------------------------------
    def feed(self, frame: np.ndarray, t: float, alert: bool, wall: datetime | None = None) -> None:
        """One annotated BGR frame at monotonic time `t`; `alert` = someone is
        confirmed fallen in this frame."""
        if self._closed or frame is None:
            return
        segment = self._segment
        if segment is None:
            segment = self._segment = self._start(t, wall)
        self._write(segment, frame, t)
        if alert:
            self._last_alert_t = t
            if not segment.fall:
                segment.fall = True
                segment.first_fall_wall = wall or datetime.now()
                segment.first_fall_t = t
                if self._previous is not None and t - segment.start_t < PREROLL_S:
                    segment.preroll, self._previous = self._previous, None
        fall_active = self._last_alert_t is not None and t - self._last_alert_t < FALL_END_GRACE_S
        age = t - segment.start_t
        if segment.fall:
            if (age >= self.interval and not fall_active) or age >= RECORD_MAX_S:
                self._end(segment, keep=True, wall=wall)
        elif age >= self.interval:
            self._end(segment, keep=False, wall=wall)
        elif self._previous is not None and age >= PREROLL_S:
            self._delete(self._previous)  # no fall early in this segment: pre-roll not needed
            self._previous = None

    def close(self, wait_s: float = 5.0) -> None:
        """Camera stopped: a recording with a fall is kept and compressed (in the
        background), one without is deleted. Waits up to `wait_s` for the writer."""
        if self._closed:
            return
        self._closed = True
        if self._segment is not None:
            self._end(self._segment, keep=self._segment.fall, wall=None, closing=True)
        if self._previous is not None:
            self._delete(self._previous)
            self._previous = None
        self._jobs.put(("stop", None, None))
        if self._writer_thread is not None:
            self._writer_thread.join(wait_s)

    def busy_paths(self) -> set[str]:
        """Files that must not be deleted now (for clear_cache)."""
        with self._lock:
            return set(self._busy)

    def _start(self, t: float, wall: datetime | None) -> _Segment:
        wall = wall or datetime.now()
        name = f"segment-{wall:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}.avi"
        segment = _Segment(self.directory / "segments" / name, t, wall)
        with self._lock:
            self._busy.add(str(segment.path.resolve()))
        if self._writer_thread is None:
            self._writer_thread = threading.Thread(target=self._writer, name="fall-video-writer", daemon=True)
            self._writer_thread.start()
        return segment

    def _write(self, segment: _Segment, frame: np.ndarray, t: float) -> None:
        slot = int((t - segment.start_t) * RECORD_FPS + 1e-6)
        if slot < segment.next_slot:
            return  # the camera is faster than RECORD_FPS: this frame is not needed
        repeat = min(slot - segment.next_slot + 1, MAX_REPEAT)
        segment.next_slot = slot + 1
        h, w = frame.shape[:2]
        if w > RECORD_WIDTH:
            frame = cv2.resize(frame, (RECORD_WIDTH, _even(h * RECORD_WIDTH / w)), interpolation=cv2.INTER_AREA)
        else:
            frame = frame.copy()  # the camera thread keeps drawing on its own buffer
        try:
            self._jobs.put_nowait(("frame", segment, (frame, repeat)))
        except queue.Full:
            self.dropped += 1

    def _end(self, segment: _Segment, keep: bool, wall: datetime | None, closing: bool = False) -> None:
        self._segment = None
        self._jobs.put(("release", segment, None))
        if keep:
            # Only CLIP_BEFORE_S before to CLIP_AFTER_S after the fall goes into the clip.
            offset = (segment.first_fall_t or segment.start_t) - segment.start_t  # fall, s into the segment
            fall_at = segment.first_fall_wall or segment.start_wall
            before = min(CLIP_BEFORE_S, offset + (PREROLL_S if segment.preroll else 0.0))
            info = {"started": fall_at - timedelta(seconds=before), "fall_at": segment.first_fall_wall,
                    "ended": min(wall or datetime.now(), fall_at + timedelta(seconds=CLIP_AFTER_S)),
                    "window": (max(0.0, offset - CLIP_BEFORE_S), offset + CLIP_AFTER_S,
                               max(0.0, CLIP_BEFORE_S - offset))}
            self._jobs.put(("compress", segment, info))
            if self._previous is not None:
                self._delete(self._previous)
                self._previous = None
        elif closing:
            self._delete(segment)
        else:
            if self._previous is not None:
                self._delete(self._previous)
            self._previous = segment  # kept briefly as pre-roll for the next segment

    def _delete(self, segment: _Segment) -> None:
        self._jobs.put(("delete", segment, None))

    # -- writer thread -----------------------------------------------------------
    def _writer(self) -> None:
        while True:
            kind, segment, payload = self._jobs.get()
            try:
                if kind == "stop":
                    return
                if kind == "frame":
                    frame, repeat = payload
                    if segment.writer is None:
                        segment.path.parent.mkdir(parents=True, exist_ok=True)
                        segment.size = (frame.shape[1], frame.shape[0])
                        segment.writer = cv2.VideoWriter(str(segment.path), cv2.CAP_OPENCV_MJPEG,
                                                         cv2.VideoWriter.fourcc(*"MJPG"), RECORD_FPS, segment.size)
                    if (frame.shape[1], frame.shape[0]) != segment.size:
                        frame = cv2.resize(frame, segment.size)
                    for _ in range(repeat):
                        segment.writer.write(frame)
                elif kind == "release":
                    if segment.writer is not None:
                        segment.writer.release()
                        segment.writer = None
                elif kind == "delete":
                    if segment.writer is not None:
                        segment.writer.release()
                        segment.writer = None
                    segment.path.unlink(missing_ok=True)
                    self._unbusy(segment.path)
                elif kind == "compress":
                    self._compress_jobs.put((segment, payload))
                    if self._compressor is None:
                        self._compressor = threading.Thread(target=self._compress_loop,
                                                            name="fall-video-compressor", daemon=True)
                        self._compressor.start()
            except Exception as exc:  # recording must never take detection down
                print(f"[video] {kind} failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    # -- compressor thread ---------------------------------------------------------
    def _compress_loop(self) -> None:
        while True:
            segment, info = self._compress_jobs.get()
            start_s, end_s, from_previous = info.pop("window")
            sources: list[tuple] = [(segment.path, None, start_s, end_s)]
            if segment.preroll is not None:  # the fall came early: the end of the segment before
                if from_previous > 0:
                    sources.insert(0, (segment.preroll.path, from_previous))
                else:
                    Path(segment.preroll.path).unlink(missing_ok=True)
            stamp = info["fall_at"] or info["started"]
            out = self.directory / "clips" / f"fall-{stamp:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}.mp4"
            with self._lock:
                self._busy.add(str(out.resolve()))
            started = time.monotonic()
            try:
                out.parent.mkdir(parents=True, exist_ok=True)
                result = compress_clip([src for src in sources if Path(src[0]).is_file()], out, self.target_bytes)
                result.update(info)
                for src in sources:  # the raw MJPEG (and the rest of the recording) is no longer needed
                    Path(src[0]).unlink(missing_ok=True)
                print(f"[video] clip {out.name}: {result['seconds']} s, {result['bytes'] / 1e6:.1f} MB, "
                      f"{result['codec']} {result['width']} px {result['fps']:g} fps"
                      f"{' (end cut to fit)' if result['trimmed'] else ''}, "
                      f"compressed in {time.monotonic() - started:.1f} s", file=sys.stderr, flush=True)
            except Exception as exc:
                result = {"error": f"{type(exc).__name__}: {exc}", **info}
                print(f"[video] compression failed: {result['error']}", file=sys.stderr, flush=True)
            finally:
                for src in sources:
                    self._unbusy(src[0])
                if segment.preroll is not None:
                    self._unbusy(segment.preroll.path)
            if self.on_clip is not None:
                try:
                    self.on_clip(result)
                finally:
                    self._unbusy(out)
            else:
                self._unbusy(out)

    def _unbusy(self, path) -> None:
        with self._lock:
            self._busy.discard(str(Path(path).resolve()))


class ClipMatcher:
    """Pairs end-of-fall notifications with the fall video (pure, injected clock).

    An alert that is urgent (it pings) is never held. A non-urgent one
    (Check / Recovered, sent when the fall ends) may wait up to `wait_s` for
    the video and then carries it. A video with nothing waiting is sent on its
    own. Items are opaque to this class."""

    def __init__(self):
        self._held: list[tuple[float, object]] = []  # (deadline, item)

    def hold(self, item, now: float, wait_s: float) -> None:
        self._held.append((now + wait_s, item))

    def clip_arrived(self) -> tuple[object | None, list]:
        """(the held item that gets the video or None, other held items to send now)."""
        if not self._held:
            return None, []
        first, rest = self._held[0][1], [item for _, item in self._held[1:]]
        self._held = []
        return first, rest

    def expired(self, now: float) -> list:
        """Held items whose wait is over (sent without video)."""
        due = [item for deadline, item in self._held if deadline <= now]
        self._held = [(deadline, item) for deadline, item in self._held if deadline > now]
        return due

    def pending(self) -> int:
        return len(self._held)
