"""Run the pose model once per video and cache its raw output for replay.

For every frame this saves what the live app receives from YOLO11n-pose: the
person boxes and their confidences, the 17 keypoints (x, y) and their
confidences, plus the frame time and size. tools/replay.py then replays the
cache as often as needed without running the model again.

Offline like the app: the Ultralytics offline flags are set before Ultralytics
is imported, weights come from local_weights() (yolo11n-pose.pt beside app.py
or in models/), and nothing is ever downloaded. No window is opened.

Usage (from the repository root):
    macOS    .venv/bin/python tools/extract_poses.py data/videos/urfd --skip-cam1
    Windows  .\\.venv\\Scripts\\python.exe tools\\extract_poses.py data\\videos\\urfd --skip-cam1

Caches go to runtime/cache/poses/ (Git-ignored), mirroring any sub-folders of a
given folder; an existing cache is kept unless --force is given. The model runs
on the CPU with Ultralytics' default confidence (0.25) and image size unless
--conf or --imgsz is given. That keeps more boxes than the app's DET_CONF_MIN
(0.45); tools/replay.py applies the app's gate (--det-conf), so one cache can
be replayed at any gate.

Cache layout (.npz, no pickled objects; D = detections in the whole clip):
    schema_version  1
    timestamps      (frames,) float64 seconds from the first frame
    frame_size      (2,) int32 width, height
    det_counts      (frames,) int32 detections in each frame (frame i owns the
                    next det_counts[i] rows of the arrays below)
    boxes           (D, 4) float32 x1, y1, x2, y2 pixels
    box_confs       (D,) float32
    keypoints_xy    (D, 17, 2) float32 pixels; 0, 0 = not detected (as YOLO reports it)
    keypoints_conf  (D, 17) float32; NaN when the model gave none
    meta            JSON text: clip, source, frames, fps, timestamp source,
                    weights, Ultralytics version, predict arguments
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
# Offline before anything can import Ultralytics (same values as app_modules/common.py).
os.environ["YOLO_OFFLINE"] = "true"
os.environ["ULTRALYTICS_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_CONFIG_DIR"] = str(REPO_DIR / "runtime" / "logs" / "standalone-yolo")
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app_modules.common import local_weights  # noqa: E402

CACHE_SCHEMA_VERSION = 1
DEFAULT_OUTPUT_DIR = REPO_DIR / "runtime" / "cache" / "poses"
VIDEO_SUFFIXES = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".wmv"}
CAM1 = re.compile(r"(?:^|[-_. ])cam1(?:$|[-_. ])", re.IGNORECASE)  # URFD overhead camera


def find_videos(inputs, skip_cam1: bool = False) -> list[tuple[Path, str]]:
    """(video path, clip name) for each input file, or each video in a folder
    (recursively). The clip name is the path inside the folder without suffix."""
    found = []
    for item in map(Path, inputs):
        if item.is_dir():
            videos = sorted(p for p in item.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES)
            found.extend((p, p.relative_to(item).with_suffix("").as_posix()) for p in videos)
        elif item.is_file():
            found.append((item, item.stem))
        else:
            raise FileNotFoundError(f"No video at {item}")
    if skip_cam1:
        found = [(p, clip) for p, clip in found if not CAM1.search(p.stem)]
    clips = [clip for _, clip in found]
    duplicates = sorted({clip for clip in clips if clips.count(clip) > 1})
    if duplicates:
        raise ValueError(f"Duplicate clip names: {', '.join(duplicates)}")
    return found


def load_model():
    """YOLO pose model from local weights only; fails before Ultralytics loads
    if the weights are missing (no download is ever attempted)."""
    weights = local_weights()
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS
    # Disable telemetry in this process without changing saved settings (as the app does).
    dict.__setitem__(SETTINGS, "sync", False)
    dict.__setitem__(SETTINGS, "hub", False)
    return YOLO(str(weights), task="pose"), weights, ultralytics.__version__


def extract(video: Path, model, predict_args: dict) -> dict:
    """Run the model on every frame of one video; return the cache arrays."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    timestamps, counts, boxes, box_confs, points, point_confs = [], [], [], [], [], []
    frame_size, source = None, "frame index / fps" if fps > 0 else "decoder position"
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            t = len(timestamps) / fps if fps > 0 else capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if timestamps and t <= timestamps[-1]:
                raise RuntimeError(f"{video}: frame times do not increase (frame {len(timestamps)})")
            size = (frame.shape[1], frame.shape[0])
            if frame_size is None:
                frame_size = size
            elif size != frame_size:
                raise RuntimeError(f"{video}: frame size changed from {frame_size} to {size}")
            result = model.predict(frame, device="cpu", verbose=False, **predict_args)[0]
            xyxy = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.empty((0, 4))
            conf = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.empty(0)
            n = len(xyxy)
            if result.keypoints is not None and n:
                xy = result.keypoints.xy.cpu().numpy()[:, :17, :2]
                kc = (result.keypoints.conf.cpu().numpy()[:, :17] if result.keypoints.conf is not None
                      else np.full((n, 17), np.nan))
            else:  # boxes without keypoints: every joint "not detected"
                xy, kc = np.zeros((n, 17, 2)), np.full((n, 17), np.nan)
            timestamps.append(t)
            counts.append(n)
            boxes.append(xyxy.reshape(n, 4))
            box_confs.append(conf.reshape(n))
            points.append(xy.reshape(n, 17, 2))
            point_confs.append(kc.reshape(n, 17))
    finally:
        capture.release()
    if not timestamps:
        raise RuntimeError(f"{video}: no frames could be read")
    return {
        "timestamps": np.asarray(timestamps, dtype=np.float64),
        "frame_size": np.asarray(frame_size, dtype=np.int32),
        "det_counts": np.asarray(counts, dtype=np.int32),
        "boxes": np.concatenate(boxes).astype(np.float32),
        "box_confs": np.concatenate(box_confs).astype(np.float32),
        "keypoints_xy": np.concatenate(points).astype(np.float32),
        "keypoints_conf": np.concatenate(point_confs).astype(np.float32),
        "fps": fps,
        "timestamp_source": source,
    }


def save_cache(path: Path, arrays: dict, meta: dict) -> None:
    """Write the cache atomically (a half-written cache never replaces a good one)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle, schema_version=np.int32(CACHE_SCHEMA_VERSION),
            meta=np.asarray(json.dumps(meta, sort_keys=True)),
            **{key: arrays[key] for key in ("timestamps", "frame_size", "det_counts", "boxes",
                                             "box_confs", "keypoints_xy", "keypoints_conf")})
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Cache YOLO11n-pose output for offline replay.")
    parser.add_argument("inputs", nargs="+", help="video files or folders of videos")
    parser.add_argument("-o", "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="where caches go")
    parser.add_argument("--skip-cam1", action="store_true", help="skip URFD overhead clips (*cam1*)")
    parser.add_argument("--force", action="store_true", help="re-extract clips that already have a cache")
    parser.add_argument("--conf", type=float, help="detection confidence (default: Ultralytics', as the app)")
    parser.add_argument("--imgsz", type=int, help="model image size (default: Ultralytics', as the app)")
    args = parser.parse_args(argv)

    videos = find_videos(args.inputs, args.skip_cam1)
    todo = [(v, c) for v, c in videos if args.force or not (args.output_dir / f"{c}.npz").is_file()]
    print(f"{len(videos)} video(s); {len(videos) - len(todo)} already cached; extracting {len(todo)}.",
          file=sys.stderr)
    if not todo:
        return 0
    model, weights, version = load_model()
    predict_args = {key: value for key, value in (("conf", args.conf), ("imgsz", args.imgsz)) if value is not None}
    weights_sha = sha256(weights)
    failures = 0
    for video, clip in todo:
        started = time.monotonic()
        try:
            arrays = extract(video, model, predict_args)
        except Exception as exc:  # one bad clip does not stop the batch
            failures += 1
            print(f"[extract] {clip}: FAILED {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            continue
        frames = len(arrays["timestamps"])
        meta = {"clip": clip, "source": video.name, "frames": frames, "fps": arrays["fps"],
                "timestamp_source": arrays["timestamp_source"], "weights": weights.name,
                "weights_sha256": weights_sha, "ultralytics_version": version,
                "predict_args": {"device": "cpu", **predict_args}}
        save_cache(args.output_dir / f"{clip}.npz", arrays, meta)
        seconds = time.monotonic() - started
        print(f"[extract] {clip}: {frames} frames, {int(arrays['det_counts'].sum())} detections, "
              f"{seconds:.1f} s ({1000 * seconds / frames:.0f} ms/frame)", file=sys.stderr, flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
