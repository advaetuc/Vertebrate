"""Export local YOLO11n pose weights to OpenVINO IR without network access."""

import argparse
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imgsz", type=int, default=416, help="Square input size (default: 416)")
    parser.add_argument("--fp32", action="store_true", help="Export FP32 instead of FP16")
    args = parser.parse_args(argv)
    if args.imgsz <= 0 or args.imgsz % 32:
        parser.error("--imgsz must be a positive multiple of 32")

    sys.path.insert(0, str(ROOT))
    # common sets the offline and no-autoinstall flags before YOLO is imported.
    from app_modules.common import OPENVINO_DIR_NAME, local_weights

    weights = local_weights()
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    try:
        import openvino
    except (ImportError, OSError) as exc:
        parser.exit(1, f"OpenVINO is unavailable ({exc}). Prepare packaging/windows/requirements-intel-openvino.txt before exporting.\n")

    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    dict.__setitem__(SETTINGS, "sync", False)
    dict.__setitem__(SETTINGS, "hub", False)
    output = ROOT / "models" / OPENVINO_DIR_NAME
    # Ultralytics writes next to the input weights. Stage the export so it
    # always publishes under models/ and a failed conversion leaves the prior IR.
    with TemporaryDirectory() as staging:
        staged_weights = Path(staging) / weights.name
        shutil.copyfile(weights, staged_weights)
        model = YOLO(str(staged_weights), task="pose")
        exported = model.export(format="openvino", imgsz=args.imgsz, half=not args.fp32, device="cpu")
        shutil.copytree(exported, output, dirs_exist_ok=True)
    print(f"Exported OpenVINO model to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
