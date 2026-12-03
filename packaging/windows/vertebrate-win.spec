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
icon = str(root / "packaging/assets/vertebrate.ico")

analysis_options = {
    "pathex": [str(root), str(root / "packaging/scripts")],
    "datas": [
        (str(root / "models/yolo11n-pose.pt"), "models"),
        (str(root / "models/manifest.json"), "models"),
        (str(root / "LICENSE"), "."),
        (str(root / "THIRD_PARTY_NOTICES.md"), "."),
        (str(root / "packaging/build/licenses"), "licenses"),
    ] + copy_metadata("torchvision"),
    # The upstream hook collects Ultralytics' YAML. YOLO is a lazy import.
    "hiddenimports": collect_submodules("app_modules") + ["ultralytics", "certifi", "ultralytics.models"],
    "excludes": ["tkinter", "IPython", "pytest", "torch.fx.passes.tests"] + TRIM_EXCLUDES,
    "module_collection_mode": {"torch._inductor.runtime": "pyz"},
}

app = Analysis([str(root / "app.py")], **analysis_options)
analyses = [app]
if build_smoke:
    smoke = Analysis([str(root / "packaging/scripts/frozen_smoke.py")], **analysis_options)
    MERGE((app, "app", "Vertebrate/Vertebrate"),
          (smoke, "frozen_smoke", "Vertebrate/vertebrate-smoke"))
    analyses.append(smoke)

executables = [
    EXE(
        PYZ(app.pure),
        app.scripts,
        [],
        name="Vertebrate",
        icon=icon,
        exclude_binaries=True,
        contents_directory="_internal",
        console=bool(os.environ.get("VERTEBRATE_CONSOLE")),
    )
]
if build_smoke:
    executables.append(EXE(
        PYZ(smoke.pure),
        smoke.scripts,
        [],
        name="vertebrate-smoke",
        exclude_binaries=True,
        contents_directory="_internal",
        console=True,
    ))

# Collect the union under one _internal. Both onedir bootloaders read it
# directly, so their archives omit MERGE's extraction references.
COLLECT(*executables,
        *(entries for analysis in analyses for entries in (analysis.binaries, analysis.datas)),
        name="Vertebrate")
