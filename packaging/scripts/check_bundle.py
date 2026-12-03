"""Check an unpacked Vertebrate bundle for required files, leaks, and size."""
import argparse
import math
import os
import re
import stat
import sys
from pathlib import Path

from verify_weights import MANIFEST_PATH, WEIGHTS_NAME, WEIGHTS_PATH

REQUIRED = (WEIGHTS_PATH, MANIFEST_PATH, Path("LICENSE"), Path("THIRD_PARTY_NOTICES.md"))
FORBIDDEN_DIRS = {"tools", "tests", "docs", "output", "claude outputs", ".archive", "runtime"}
FORBIDDEN_NAMES = {"cleanup-legacy.ps1", "discord_webhook.txt", ".env"}
CUDA_LIBRARY = re.compile(r"(?:cudnn|cublas|cudart|cusparse|nvrtc).*\.(?:dll|dylib|so(?:\..*)?|a|lib)$")
RESOURCE_DIRS = {
    "windows": (Path("_internal"),),
    "macos": (Path("Contents/Frameworks"), Path("Contents/Resources")),
}


def forbidden_reason(relative: Path, is_dir: bool) -> str | None:
    parts = tuple(part.casefold() for part in relative.parts)
    name = parts[-1]
    if name in FORBIDDEN_NAMES or name.startswith(".env."):
        return "forbidden file"
    if is_dir and (name in FORBIDDEN_DIRS or parts[-2:] == ("data", "videos")):
        return "forbidden directory"
    if name.endswith(".pt") and name != WEIGHTS_NAME:
        return "extra model weights"
    if CUDA_LIBRARY.search(name):
        return "CUDA library"
    if name.endswith(".lib") or (name.endswith(".h") and "torch" in parts[:-1]):
        return "build-only Windows library or torch header"
    return None


def check_bundle(root: Path, max_mb: float, platform: str | None) -> tuple[int, list[str]]:
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    problems = []
    size = 0

    def record_error(error):
        problems.append(f"Could not scan bundle: {error}")

    for folder, directories, files in os.walk(root, onerror=record_error):
        for name in sorted(directories + files):
            path = Path(folder) / name
            relative = path.relative_to(root)
            mode = path.lstat()
            if stat.S_ISLNK(mode.st_mode):
                try:
                    target = path.resolve(strict=True)
                    if not target.is_relative_to(root):
                        problems.append(f"{relative}: symlink points outside the bundle")
                except (OSError, RuntimeError) as exc:
                    problems.append(f"{relative}: invalid symlink ({exc})")
            elif stat.S_ISREG(mode.st_mode):
                size += mode.st_size
            reason = forbidden_reason(relative, name in directories)
            if reason:
                problems.append(f"{relative}: {reason}")

    layouts = RESOURCE_DIRS[platform] if platform else (*RESOURCE_DIRS["windows"], *RESOURCE_DIRS["macos"])
    candidates = (root, *(root / layout for layout in layouts))
    missing_by_root = [(candidate, [path for path in REQUIRED if not (candidate / path).is_file()])
                       for candidate in candidates]
    candidate, missing = min(missing_by_root, key=lambda item: len(item[1]))
    problems.extend(f"Required file missing: {candidate / path}" for path in missing)
    if size > max_mb * 1_000_000:
        problems.append(f"Unpacked size {size / 1_000_000:.6f} MB exceeds the {max_mb:g} MB limit")
    return size, problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--max-mb", type=float, required=True, help="Maximum unpacked size in decimal MB")
    parser.add_argument("--platform", choices=tuple(RESOURCE_DIRS), help="Restrict resource layout to this platform")
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_mb) or args.max_mb <= 0:
        parser.error("--max-mb must be a finite, positive number")
    try:
        size, problems = check_bundle(args.bundle_dir, args.max_mb, args.platform)
    except (OSError, RuntimeError) as exc:
        print(f"Bundle check failed: {exc}", file=sys.stderr)
        return 1
    if problems:
        for problem in problems:
            print(f"Bundle check failed: {problem}", file=sys.stderr)
        return 1
    print(f"Bundle verified: {size / 1_000_000:.3f} MB unpacked (limit {args.max_mb:g} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
