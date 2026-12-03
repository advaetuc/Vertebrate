"""Verify the local pose weights against the repository manifest."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

WEIGHTS_NAME = "yolo11n-pose.pt"
WEIGHTS_PATH = Path("models") / WEIGHTS_NAME
MANIFEST_PATH = Path("models") / "manifest.json"


def verify_weights(weights: Path, manifest: Path) -> str:
    """Return the verified SHA-256, raising on a missing or mismatched file."""
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))["models"]
        entry, = (item for item in entries if item["name"] == WEIGHTS_NAME)
        expected_size = entry["size_bytes"]
        expected_hash = entry["sha256"].lower()
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid weights manifest {manifest}: {exc}") from exc

    if not weights.is_file():
        raise FileNotFoundError(f"Weights file missing: {weights}")
    with weights.open("rb") as handle:
        size = handle.seek(0, 2)
        if size != expected_size:
            raise ValueError(f"Size mismatch for {weights}: expected {expected_size} bytes, got {size}")
        handle.seek(0)
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected_hash:
        raise ValueError(f"SHA-256 mismatch for {weights}: expected {expected_hash}, got {digest}")
    return digest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, help="Override the local weights path")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    candidates = (root / WEIGHTS_NAME, root / WEIGHTS_PATH)
    weights = args.weights or next((path for path in candidates if path.is_file()), candidates[-1])
    try:
        if args.weights is None and not weights.is_file():
            raise FileNotFoundError(f"Weights file missing: looked in {candidates[0]} and {candidates[1]}")
        digest = verify_weights(weights, root / MANIFEST_PATH)
    except (OSError, ValueError) as exc:
        print(f"Weight verification failed: {exc}", file=sys.stderr)
        return 1
    print(f"Verified {weights} (SHA-256 {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
