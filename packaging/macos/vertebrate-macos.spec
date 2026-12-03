# -*- mode: python ; coding: utf-8 -*-
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

TRIM_EXCLUDES = [
    "matplotlib",
    "polars",
    # Exclude Python bindings only. PyInstaller still collects linked Qt libraries.
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.Qt3DCore",
    "PySide6.QtQuick",
    "PySide6.QtQml",
    "PySide6.QtDesigner",
]

root = Path(SPECPATH).resolve().parents[1]
build_smoke = os.environ.get("VERTEBRATE_BUILD_SMOKE") == "1"
identity = os.environ.get("VERTEBRATE_SIGN_ID") or None
entitlements = str(root / "packaging/macos/entitlements.plist")
icon = str(root / "packaging/assets/vertebrate.icns")

scripts = [str(root / "app.py")]
if build_smoke:
    scripts.append(str(root / "packaging/scripts/frozen_smoke.py"))

analysis = Analysis(
    scripts,
    pathex=[str(root), str(root / "packaging/scripts")],
    datas=[
        (str(root / "models/yolo11n-pose.pt"), "models"),
        (str(root / "models/manifest.json"), "models"),
        (str(root / "LICENSE"), "."),
        (str(root / "THIRD_PARTY_NOTICES.md"), "."),
        (str(root / "packaging/build/licenses"), "licenses"),
    ] + copy_metadata("torchvision"),
    # The upstream hook collects Ultralytics' YAML. YOLO is a lazy import.
    hiddenimports=collect_submodules("app_modules") + ["ultralytics", "certifi", "ultralytics.models"],
    excludes=["tkinter", "IPython", "pytest", "torch.fx.passes.tests"] + TRIM_EXCLUDES,
    # Keep the PyTorch package importable without a loose runtime/ directory.
    module_collection_mode={"torch._inductor.runtime": "pyz"},
)
pyz = PYZ(analysis.pure)


def executable(entry, name, *, console):
    # Preserve shared runtime hooks while selecting a single entry point.
    entries = [item for item in analysis.scripts
               if item[0] not in {"app", "frozen_smoke"} or item[0] == entry]
    return EXE(
        pyz,
        entries,
        [],
        name=name,
        exclude_binaries=True,
        console=console,
        target_arch="arm64",
        codesign_identity=identity,
        entitlements_file=entitlements,
    )


executables = [executable("app", "Vertebrate", console=False)]
if build_smoke:
    executables.append(executable("frozen_smoke", "vertebrate-smoke", console=True))

collection = COLLECT(*executables, analysis.binaries, analysis.datas, name="Vertebrate")
bundle = BUNDLE(
    collection,
    name="Vertebrate.app",
    icon=icon,
    bundle_identifier="com.advaetuc.vertebrate",
    info_plist={
        "CFBundleShortVersionString": "0.1.0",
        "LSMinimumSystemVersion": "13.0",
        "LSBackgroundOnly": False,
        "NSHighResolutionCapable": True,
        "NSCameraUsageDescription": "Vertebrate uses the camera to monitor for falls.",
        "NSLocationWhenInUseUsageDescription": "Vertebrate records the device location with fall events.",
        "NSLocationUsageDescription": "Vertebrate records the device location with fall events.",
    },
)
