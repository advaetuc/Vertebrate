"""Replay cached poses through the app's own posture rules and tracker.

Reads the .npz pose caches written by tools/extract_poses.py, keeps frames at a
target rate using each clip's own timestamps, and feeds them through the same
seam as the live app (common.annotate() without the drawing):
posture_state() for every detection, then PersonTracker.update(). Nothing in
the app is changed or patched. Writes one CSV row per clip; the same caches
and options always give a byte-identical file.

Usage (from the repository root):
    macOS    .venv/bin/python tools/replay.py runtime/cache/poses
    Windows  .\\.venv\\Scripts\\python.exe tools\\replay.py runtime\\cache\\poses

Options: --fps (default 15; 0 keeps every frame), -o/--output (default
runtime/reports/replay.csv; "-" for the terminal), --labels (CSV or JSON with
clip, expected_label, expected_people), --expected-label and
--expected-people (defaults for clips without labels), --label-from-name
(URFD names: "fall-..." -> fall, "adl-..." -> adl), --det-conf (drop
detections below this box confidence before replay; default DET_CONF_MIN, as
the live app; 0 keeps every cached detection) and --quiet (hide the per-fall
[analysis] lines). Cached keypoint confidences go to the tracker, as live.

Columns (the person-fall columns describe the FIRST fall confirmed in the clip):
    clip, expected_label, expected_people  labels (blank when not given)
    confirmed           true when any person was confirmed fallen
    fall_type, descent_s, pattern          last report of that first fall
    v_hip_peak, view_quality               from that report (Phase 3; blank if unknown)
    initial_priority    priority when the fall type settled (type_final), the
                        moment today's first caregiver alert goes out
    max_priority        highest priority the fall reached, Recovered excluded
                        (as in the fall log)
    longest_still_s     longest stillness of that fall
    id_switches         persistent track IDs (seen >= MIN_TRACK_HITS frames)
                        beyond expected_people; blank without expected_people
    phantom_bystanders  IDs counted near a fallen person (ever_nearby, any fall)
                        that were seen on fewer than MIN_TRACK_HITS frames
    kp_conf_p10/p50     keypoint confidence percentiles over every replayed
                        detection (all 17 joints)
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

# common.py sets the offline Ultralytics flags; no window is created.
from app_modules.common import DET_CONF_MIN, posture_state  # noqa: E402
from app_modules.fallanalysis import highest_priority  # noqa: E402
from app_modules.tracking import PersonTracker  # noqa: E402

CACHE_SCHEMA_VERSION = 1
CACHE_KEYS = ("timestamps", "frame_size", "det_counts", "boxes", "box_confs", "keypoints_xy", "keypoints_conf")
CSV_COLUMNS = (
    "clip", "expected_label", "expected_people", "confirmed", "fall_type", "descent_s", "v_hip_peak",
    "view_quality", "pattern", "initial_priority", "max_priority", "longest_still_s", "id_switches",
    "phantom_bystanders", "kp_conf_p10", "kp_conf_p50",
)
DEFAULT_FPS = 15.0
DEFAULT_OUTPUT = REPO_DIR / "runtime" / "reports" / "replay.csv"  # runtime/ is Git-ignored
TIME_OFFSET_S = 1000.0  # clip time 0 becomes 1000 s, as in the tests, so no analysis time is 0
MIN_TRACK_HITS = 3      # a track seen on fewer frames is a transient detection
BIN_EPS = 1e-6          # tolerance when a timestamp falls exactly on a target frame boundary


# Cache ----------------------------------------------------------------------
def load_cache(path: Path) -> dict:
    """Read and check one pose cache. Arrays are loaded without pickle."""
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in CACHE_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"{path}: not a pose cache (missing {', '.join(missing)})")
        cache = {key: data[key] for key in CACHE_KEYS}
        version = int(data["schema_version"]) if "schema_version" in data.files else CACHE_SCHEMA_VERSION
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
    if version != CACHE_SCHEMA_VERSION:
        raise ValueError(f"{path}: cache schema {version}, expected {CACHE_SCHEMA_VERSION}")
    counts = cache["det_counts"].astype(np.int64)
    n_frames, n_det = len(cache["timestamps"]), int(counts.sum())
    if len(counts) != n_frames or len(cache["boxes"]) != n_det or len(cache["box_confs"]) != n_det \
            or len(cache["keypoints_xy"]) != n_det or len(cache["keypoints_conf"]) != n_det:
        raise ValueError(f"{path}: array lengths do not match")
    if n_frames > 1 and np.any(np.diff(cache["timestamps"]) <= 0):
        raise ValueError(f"{path}: timestamps must increase")
    cache["offsets"] = np.concatenate([[0], np.cumsum(counts)])
    cache["clip"] = str(meta.get("clip") or path.stem)
    return cache


def find_caches(inputs) -> list[Path]:
    paths = []
    for item in map(Path, inputs):
        if item.is_dir():
            paths.extend(sorted(item.rglob("*.npz")))
        elif item.is_file():
            paths.append(item)
        else:
            raise FileNotFoundError(f"No pose cache at {item}")
    return paths


# Resampling -------------------------------------------------------------------
def resample_indices(timestamps, fps: float | None) -> list[int]:
    """Indices of the frames kept at `fps`: the first frame in each 1/fps slot
    from the clip's first timestamp. A slower clip keeps every frame; fps <= 0
    (or None) keeps every frame. Kept frames keep their own timestamps."""
    times = np.asarray(timestamps, dtype=np.float64)
    if not fps or fps <= 0 or len(times) == 0:
        return list(range(len(times)))
    kept, last_slot = [], None
    for i, t in enumerate(times):
        slot = int(np.floor((t - times[0]) * fps + BIN_EPS))
        if last_slot is None or slot > last_slot:
            kept.append(i)
            last_slot = slot
    return kept


# Replay -----------------------------------------------------------------------
def replay_clip(cache: dict, fps: float | None = DEFAULT_FPS, expected_label: str = "",
                expected_people: int | None = None, det_conf: float | None = DET_CONF_MIN) -> dict:
    """Run one cached clip through posture_state() + PersonTracker.update() and
    return its CSV row as a dict of strings."""
    width, height = (int(v) for v in cache["frame_size"][:2])
    tracker = PersonTracker()  # fresh IDs, as for each camera session
    hits: dict[int, int] = {}
    falls: list[dict] = []     # one entry per post-fall watch, in the order they started
    confirmed = False
    confidences = []
    for i in resample_indices(cache["timestamps"], fps):
        a, b = int(cache["offsets"][i]), int(cache["offsets"][i + 1])
        boxes, box_conf = cache["boxes"][a:b], cache["box_confs"][a:b]
        keypoints, keypoint_conf = cache["keypoints_xy"][a:b], cache["keypoints_conf"][a:b]
        if det_conf:  # the live app's model.predict(conf=DET_CONF_MIN)
            keep = box_conf >= det_conf
            boxes, keypoints, keypoint_conf = boxes[keep], keypoints[keep], keypoint_conf[keep]
        joints_list = list(keypoints)
        states = [posture_state(box, joints, width, height) for box, joints in zip(boxes, joints_list)]
        tracks = tracker.update(boxes, [state == "fallen" for state in states], joints_list, states,
                                TIME_OFFSET_S + float(cache["timestamps"][i]), confs=list(keypoint_conf))
        for track in {id(t): t for t in tracks}.values():  # two boxes of one person count once
            hits[track.id] = hits.get(track.id, 0) + 1
        confirmed = confirmed or bool(tracker.confirmed_ids())
        values = keypoint_conf[np.isfinite(keypoint_conf)]
        if values.size:
            confidences.append(values.astype(np.float64).ravel())
        for track in tracker.tracks:
            watch = track.watch
            if watch is None:
                continue
            fall = next((f for f in falls if f["watch"] is watch), None)
            if fall is None:  # holding the watch keeps its identity unique
                fall = {"watch": watch, "settled": None, "last": None, "priorities": set(),
                        "longest_still_s": 0.0, "ever_nearby": set()}
                falls.append(fall)
            report = watch.report(watch.last_t)
            fall["last"] = report
            if fall["settled"] is None and report["type_final"]:
                fall["settled"] = report
            fall["priorities"].add(report["priority"])
            fall["longest_still_s"] = max(fall["longest_still_s"], report["longest_still_s"])
            fall["ever_nearby"].update(report["ever_nearby"])

    first = falls[0] if falls else None
    last = first["last"] if first else {}
    persistent = sum(1 for n in hits.values() if n >= MIN_TRACK_HITS)
    near_ids = set().union(*(f["ever_nearby"] for f in falls)) if falls else set()
    all_conf = np.concatenate(confidences) if confidences else np.empty(0)
    return {
        "clip": cache["clip"],
        "expected_label": expected_label or "",
        "expected_people": fmt(expected_people),
        "confirmed": fmt(confirmed),
        "fall_type": fmt(last.get("fall_type")),
        "descent_s": fmt(last.get("descent_s"), 2),
        "v_hip_peak": fmt(last.get("v_hip_peak"), 3),
        "view_quality": fmt(last.get("view_quality")),
        "pattern": fmt(last.get("pattern")),
        "initial_priority": fmt((first["settled"] or last).get("priority")) if first else "",
        "max_priority": fmt(highest_priority(first["priorities"] - {"recovered"})) if first else "",
        "longest_still_s": fmt(first["longest_still_s"], 1) if first else "",
        "id_switches": fmt(max(0, persistent - expected_people)) if expected_people is not None else "",
        "phantom_bystanders": fmt(sum(1 for pid in near_ids if hits.get(pid, 0) < MIN_TRACK_HITS)),
        "kp_conf_p10": fmt(float(np.percentile(all_conf, 10)), 3) if all_conf.size else "",
        "kp_conf_p50": fmt(float(np.percentile(all_conf, 50)), 3) if all_conf.size else "",
    }


def fmt(value, digits: int | None = None) -> str:
    """Fixed, platform-independent text for a CSV cell ("" for unknown)."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits if digits is not None else 3}f}"
    return str(value)


# Labels -----------------------------------------------------------------------
def load_labels(path: Path | None) -> dict[str, dict]:
    """{clip: {"expected_label": str, "expected_people": int | None}} from a CSV
    with a `clip` column, or JSON ({clip: {...}} or [{"clip": ..., ...}])."""
    if path is None:
        return {}
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = [{"clip": clip, **values} for clip, values in data.items()] if isinstance(data, dict) else data
    else:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    labels = {}
    for row in rows:
        clip = str(row.get("clip", "")).strip()
        if not clip:
            raise ValueError(f"{path}: every label needs a clip name")
        people = str(row.get("expected_people", "") or "").strip()
        labels[clip] = {"expected_label": str(row.get("expected_label", "") or "").strip(),
                        "expected_people": int(people) if people else None}
    return labels


def label_from_name(clip: str) -> str:
    name = Path(clip).name.lower()
    return "fall" if name.startswith("fall") else "adl" if name.startswith("adl") else ""


# Command line -------------------------------------------------------------------
def replay_all(paths, fps=DEFAULT_FPS, labels=None, default_label="", default_people=None,
               from_name=False, det_conf=DET_CONF_MIN, quiet=False) -> list[dict]:
    caches = [load_cache(path) for path in paths]
    clips = [cache["clip"] for cache in caches]
    duplicates = sorted({clip for clip in clips if clips.count(clip) > 1})
    if duplicates:
        raise ValueError(f"Duplicate clip names: {', '.join(duplicates)}")
    labels = labels or {}
    rows = []
    for cache in sorted(caches, key=lambda c: c["clip"]):
        given = labels.get(cache["clip"], {})
        label = given.get("expected_label") or default_label or (label_from_name(cache["clip"]) if from_name else "")
        people = given.get("expected_people", None)
        people = default_people if people is None else people
        sink = contextlib.redirect_stderr(io.StringIO()) if quiet else contextlib.nullcontext()
        with sink:  # the tracker prints one [analysis] line per fall
            rows.append(replay_clip(cache, fps, label, people, det_conf))
    return rows


def write_csv(rows, handle) -> None:
    writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Replay cached poses through the fall pipeline.")
    parser.add_argument("inputs", nargs="+", help=".npz pose caches or folders of them")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS, help="target frame rate (0 = every frame)")
    parser.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT), help='CSV path, or "-" for the terminal')
    parser.add_argument("--labels", type=Path, help="CSV or JSON with clip, expected_label, expected_people")
    parser.add_argument("--expected-label", default="", help="label for clips without one")
    parser.add_argument("--expected-people", type=int, help="people in view for clips without a count")
    parser.add_argument("--label-from-name", action="store_true", help='"fall-..." -> fall, "adl-..." -> adl')
    parser.add_argument("--det-conf", type=float, default=DET_CONF_MIN,
                        help=f"drop detections below this box confidence (default {DET_CONF_MIN}; 0 keeps all)")
    parser.add_argument("--quiet", action="store_true", help="hide the per-fall [analysis] lines")
    args = parser.parse_args(argv)
    rows = replay_all(find_caches(args.inputs), args.fps, load_labels(args.labels), args.expected_label,
                      args.expected_people, args.label_from_name, args.det_conf, args.quiet)
    if args.output == "-":
        write_csv(rows, sys.stdout)
    else:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            write_csv(rows, handle)
        print(f"Wrote {len(rows)} clip(s) to {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
