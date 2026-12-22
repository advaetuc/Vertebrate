"""Offline evaluation of demo-identity matching thresholds on consented clips.

Extracts one face descriptor per sampled frame of each clip (OpenCV YuNet +
SFace from models/; never downloaded), caches them, replays each clip through
the app's own IdentityMatcher at every (MATCH_MIN, MATCH_MARGIN) pair, and
CHOOSES thresholds on the `tune` split only. The held-out `test` split is only
reported, so its result is an honest check of the chosen thresholds.

Offline like the app: the Ultralytics offline flags are set (no Ultralytics is
used), the face models come from models/, and nothing is ever downloaded or
uploaded. Descriptors are cached under runtime/cache/identity/ (Git-ignored).

Usage (from the repository root):
    macOS    .venv/bin/python tools/identity_eval.py --manifest clips.csv
    Windows  .\\.venv\\Scripts\\python.exe tools\\identity_eval.py --manifest clips.csv

Manifest: CSV with a header row, or a JSON list of objects, with
    path       clip file (relative paths are relative to the manifest)
    split      tune or test
    expected   the enrolled person's display name, or Unknown for someone
               who is not enrolled
Each clip should show ONE person; the largest face that passes the live
quality gate in each sampled frame is used.

Profiles: --profiles runtime/identity/profiles.json (default: the app's
enabled profiles), or --enrol-dir DIR with one sub-folder of photos per
person (folder name = display name).

A clip has a WRONG name if the matcher ever showed a name other than the
expected one (any name for Unknown). It is NAMED if it ended with the expected
name. MATCH_MIN is never below OPENCV_SFACE_FLOOR (0.363) or the highest score
a non-enrolled person reached on `tune`, and a candidate must give no wrong
names on `tune`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
os.environ["YOLO_OFFLINE"] = "true"
os.environ["ULTRALYTICS_OFFLINE"] = "1"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_CONFIG_DIR"] = str(REPO_DIR / "runtime" / "logs" / "standalone-yolo")
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from contextlib import contextmanager  # noqa: E402

import numpy as np  # noqa: E402

CACHE_DIR = REPO_DIR / "runtime" / "cache" / "identity"
CACHE_SCHEMA = 1
MIN_GRID = [round(0.363 + 0.01 * i, 3) for i in range(0, 45)]   # 0.363 .. 0.803
MARGIN_GRID = [round(0.02 * i, 2) for i in range(0, 11)]        # 0.00 .. 0.20


def _identity():
    from app_modules import identity  # imported lazily: --help needs no Qt
    return identity


# -- cache -------------------------------------------------------------------

def save_cache(path: Path, times, descriptors, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, schema_version=np.int32(CACHE_SCHEMA), times=np.asarray(times, np.float64),
                        descriptors=np.asarray(descriptors, np.float32).reshape(-1, 128),
                        meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def load_cache(path: Path):
    with np.load(path, allow_pickle=False) as data:
        if int(data["schema_version"]) != CACHE_SCHEMA:
            raise ValueError("old cache")
        return data["times"].copy(), data["descriptors"].copy(), json.loads(str(data["meta"]))


def cache_path(clip: Path, every: int) -> Path:
    stat = clip.stat()
    key = f"{clip.resolve()}|{stat.st_size}|{int(stat.st_mtime)}|{every}|{_identity().MODEL_ID}"
    return CACHE_DIR / f"{clip.stem}-{hashlib.sha1(key.encode()).hexdigest()[:12]}.npz"


def extract(clip: Path, models, every: int):
    """(times, descriptors) of the largest usable face in every `every`-th frame."""
    import cv2
    identity = _identity()
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {clip}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 15.0
    times, rows, index = [], [], 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % every == 0:
                faces = sorted(models.detect(frame), key=lambda f: -float(f[2] * f[3]))
                for face in faces[:1]:
                    if identity.face_quality(frame, face)[0]:
                        times.append(index / fps)
                        rows.append(models.embed(frame, face))
            index += 1
    finally:
        capture.release()
    return np.array(times, np.float64), np.array(rows, np.float32).reshape(-1, 128)


# -- evaluation (pure: works on descriptors, testable without models) ---------

@contextmanager
def thresholds(match_min: float, margin: float):
    identity = _identity()
    old = identity.MATCH_MIN, identity.MATCH_MARGIN
    identity.MATCH_MIN, identity.MATCH_MARGIN = match_min, margin
    try:
        yield
    finally:
        identity.MATCH_MIN, identity.MATCH_MARGIN = old


def replay(clip: dict, profiles: tuple) -> tuple[bool, str | None]:
    """(wrong name ever shown, final name) for one clip at the current thresholds."""
    identity = _identity()
    names = {pid: label for pid, label, _e in profiles}
    matcher = identity.IdentityMatcher()
    matcher.set_profiles(profiles)
    wrong, final = False, None
    for t, descriptor in zip(clip["times"], clip["descriptors"]):
        matcher.observe(1, float(t), descriptor)
        final = names.get(matcher.labels([1], float(t))[1])
        if final is not None and final != clip["expected"]:
            wrong = True
    return wrong, final


def highest_nonenrolled(clips, profiles) -> float:
    identity = _identity()
    scores = [identity.similarities(d, profiles)[0][0] for c in clips if c["expected"] == "Unknown"
              for d in c["descriptors"]]
    return float(max(scores)) if scores else -1.0


def evaluate(clips, profiles, match_min: float, margin: float) -> dict:
    with thresholds(match_min, margin):
        outcomes = [(c, *replay(c, profiles)) for c in clips]
    enrolled = [o for o in outcomes if o[0]["expected"] != "Unknown"]
    return {"clips": len(outcomes),
            "wrong_names": sum(1 for _c, wrong, _f in outcomes if wrong),
            "named": sum(1 for c, _w, final in enrolled if final == c["expected"]),
            "enrolled_clips": len(enrolled),
            "unknown": sum(1 for _c, _w, final in outcomes if final is None),
            "highest_nonenrolled": round(highest_nonenrolled(clips, profiles), 4)}


def choose(tune, profiles):
    """The (match_min, margin) chosen on `tune` alone, or None if none is safe."""
    floor = max(_identity().OPENCV_SFACE_FLOOR, highest_nonenrolled(tune, profiles))
    best = None
    for match_min in MIN_GRID:
        if match_min <= floor:
            continue
        for margin in MARGIN_GRID:
            result = evaluate(tune, profiles, match_min, margin)
            if result["wrong_names"]:
                continue
            key = (result["named"], match_min, margin)
            if best is None or key > best[0]:
                best = (key, {"match_min": match_min, "match_margin": margin})
    return None if best is None else best[1]


def run_sweep(clips, profiles) -> dict:
    tune = [c for c in clips if c["split"] == "tune"]
    test = [c for c in clips if c["split"] == "test"]
    chosen = choose(tune, profiles)  # never sees `test`
    report = {"chosen": chosen, "tune_clips": len(tune), "test_clips": len(test)}
    if chosen is not None:
        report["tune"] = evaluate(tune, profiles, chosen["match_min"], chosen["match_margin"])
        report["test"] = evaluate(test, profiles, chosen["match_min"], chosen["match_margin"])
    return report


# -- inputs --------------------------------------------------------------------

def read_manifest(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    rows = json.loads(text) if path.suffix.lower() == ".json" else list(csv.DictReader(text.splitlines()))
    out = []
    for row in rows:
        split = str(row["split"]).strip().lower()
        if split not in ("tune", "test"):
            raise ValueError(f"split must be tune or test, not {row['split']!r}")
        clip = Path(row["path"])
        out.append({"path": str(clip if clip.is_absolute() else path.parent / clip), "split": split,
                    "expected": str(row["expected"]).strip() or "Unknown"})
    return out


def load_profiles(args, models_factory) -> tuple:
    identity = _identity()
    if args.enrol_dir:
        models = models_factory()
        profiles = []
        for folder in sorted(p for p in Path(args.enrol_dir).iterdir() if p.is_dir()):
            rows = [d for d, _r in (identity.enrolment_descriptor(models, identity.read_image(f))
                                    for f in sorted(folder.iterdir()) if f.is_file()) if d is not None]
            if rows:
                profiles.append((folder.name, folder.name, np.array(rows, np.float32)))
        return tuple(profiles)
    return identity.ProfileStore(Path(args.profiles).parent).snapshot()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate demo-identity thresholds offline (tune/test split).")
    parser.add_argument("--manifest", required=True, type=Path, help="CSV or JSON: path, split (tune/test), expected")
    parser.add_argument("--profiles", default=str(REPO_DIR / "runtime" / "identity" / "profiles.json"),
                        help="profiles.json to evaluate (default: the app's)")
    parser.add_argument("--enrol-dir", help="folder with one sub-folder of photos per person, instead of --profiles")
    parser.add_argument("--every", type=int, default=5, help="use every N-th frame (default 5)")
    parser.add_argument("--force", action="store_true", help="re-extract even when a cache exists")
    parser.add_argument("--out", type=Path, help="also write the report as JSON here")
    args = parser.parse_args(argv)

    identity = _identity()
    models_factory = identity.FaceModels
    profiles = load_profiles(args, models_factory)
    if not profiles:
        print("No enabled profiles to evaluate.", file=sys.stderr)
        return 2
    models = None
    clips = []
    for row in read_manifest(args.manifest):
        clip_file = Path(row["path"])
        cache = cache_path(clip_file, args.every)
        if cache.is_file() and not args.force:
            times, descriptors, _meta = load_cache(cache)
        else:
            models = models or models_factory()
            times, descriptors = extract(clip_file, models, args.every)
            save_cache(cache, times, descriptors, {"clip": str(clip_file), "every": args.every,
                                                   "model_id": identity.MODEL_ID})
        clips.append({**row, "times": times, "descriptors": descriptors})
        print(f"{row['split']:4}  {row['expected']:<12} {len(descriptors):4} faces  {clip_file.name}")

    report = run_sweep(clips, profiles)
    print()
    if report["chosen"] is None:
        print("No threshold pair gives zero wrong names on tune. Do not run the demo with automatic naming.")
    else:
        c = report["chosen"]
        print(f"Chosen on tune only: MATCH_MIN = {c['match_min']:.3f}, MATCH_MARGIN = {c['match_margin']:.2f}")
        for split in ("tune", "test"):
            r = report[split]
            print(f"{split:4}: {r['clips']} clips · wrong names {r['wrong_names']} · named {r['named']} of "
                  f"{r['enrolled_clips']} · ended Unknown {r['unknown']} · highest non-enrolled score "
                  f"{r['highest_nonenrolled']:.3f}")
        print("A wrong name on test means the thresholds are not safe yet: add tune clips and run again.")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
