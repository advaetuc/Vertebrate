# VERTEBRATE App Package Blueprint (v2 — Locked Decisions)

**Updated:** 3 Dec 2026 · **Baseline:** `advaetuc/Vertebrate` `main` at `38b849d`  
**Status:** Audited against `38b849d` and approved for phased implementation.

### Locked Decisions (D1–D12)
| # | Decision | Locked Choice |
|---|---|---|
| D1 | AGPL path (Ultralytics 8.3.203 + weights) | Internal/demo builds now; publish full corresponding source + AGPL-3.0 notices before any public binary release |
| D2 | macOS architecture & OS floor | Apple Silicon (`arm64`) only, macOS 13+ |
| D3 | macOS build PyTorch pins | Pin `torch==2.8.0` and `torchvision==0.23.0` in `packaging/macos/requirements-build-macos.txt` (isolated `.venv-build`) |
| D4 | macOS bundle identifier | `com.advaetuc.vertebrate` |
| D5 | Windows signing | Unsigned for internal/demo builds first; Authenticode before wider pilot |
| D6 | Prerequisite code changes | `app_modules/paths.py` + 7 path updates + reworded cleared-log UI text approved |
| D7 | Writable data roots | `%LOCALAPPDATA%\Vertebrate` (Windows), `~/Library/Application Support/Vertebrate` (macOS), `<repo>/runtime` (dev), `VERTEBRATE_DATA_DIR` override |
| D8 | Windowed build stderr logging | Redirect `stdout`/`stderr` to `DATA_DIR/logs/vertebrate.log` when `sys.stderr is None` so `[analysis]`/`[video]`/`[caregivers]` lines survive |
| D9 | Excluded folders | Never bundle `tools/`, `tests/`, `docs/`, `data/videos/`, `output/`, `Claude outputs/`, `.archive/`, `cleanup-legacy.ps1`, `runtime/`, or `discord_webhook.txt` |
| D10 | Packaged fall-video default | Default `video/enabled` to `False` when frozen (`is_frozen()`) until user opts in (dev runs keep existing default) |
| D11 | Model weights | Bundle `models/yolo11n-pose.pt` (6.3 MB) + `models/manifest.json` in resource root; verify SHA-256 at build time; fail locally if missing |
| D12 | Distribution artifacts | PyInstaller 6.22.3 (`pyinstaller-hooks-contrib 2026.10`) **onedir**: Windows ZIP first (Inno Setup optional later), macOS `.app` via `ditto` ZIP (DMG optional later) |

---

## 1. Architecture & Path Split (`app_modules/paths.py`)

```text
Read-only resource root   sys._MEIPASS when frozen; repository root in dev
  models/yolo11n-pose.pt
  models/manifest.json
  LICENSE
  THIRD_PARTY_NOTICES.md
  licenses/

Writable data root (DATA_DIR)
  Windows   %LOCALAPPDATA%\Vertebrate
  macOS     ~/Library/Application Support/Vertebrate
  dev       <repo>/runtime          (unchanged, Git-ignored)
  override  VERTEBRATE_DATA_DIR     (tests, portable USB use)
    logs/falls/<device>.csv
    logs/falls/cleared/
    logs/performance/<device>.csv
    logs/standalone-yolo/           (YOLO_CONFIG_DIR)
    logs/vertebrate.log             (windowed builds when sys.stderr is None)
    sounds/alarm.wav
    cache/recordings/segments/
    cache/recordings/clips/
    config/discord_webhook.txt      (optional user-created file)
```

### Exact 7 Path Updates (Verified at `38b849d`)
1. `app_modules/common.py:26` — `APP_DIR = resource_root()`, `DATA_DIR = data_root()`
2. `app_modules/common.py:60` — `YOLO_CONFIG_DIR = DATA_DIR / "logs" / "standalone-yolo"` (set before `import cv2` / `ultralytics`)
3. `app_modules/common.py:119` — `FALL_LOG_DIR = DATA_DIR / "logs" / "falls"`
4. `app_modules/common.py:136` — `ALARM_SOUND = DATA_DIR / "sounds" / "alarm.wav"`
5. `app_modules/fallanalysis.py:23` — `PERFORMANCE_LOG_DIR = DATA_DIR / "logs" / "performance"`
6. `app_modules/caregivers.py:27` — `FIXED_WEBHOOK_FILE = DATA_DIR / "config" / "discord_webhook.txt"`
7. `app_modules/recorder.py:38-39` — drop local `APP_DIR`; use `RECORDINGS_DIR = data_root() / "cache" / "recordings"` via `.paths` (keeps `recorder.py` Qt-free)
- Also update `app_modules/falllogdialog.py:415` (`"runtime/logs/falls/cleared/"` → cleared-logs backup folder wording) and `app_modules/mainwindow.py:457` (respect `not is_frozen()` default for `video/enabled` per D10).

---

## 2. Target Packaging Layout & Size Budgets

```text
packaging/
├─ README.md
├─ assets/
│  ├─ vertebrate.ico
│  └─ vertebrate.icns
├─ scripts/
│  ├─ verify_weights.py           SHA-256 + size check against models/manifest.json
│  ├─ collect_licenses.py         dist-info license files -> packaging/build/licenses
│  ├─ check_bundle.py             forbidden paths, size cap, CUDA / .lib scan
│  └─ frozen_smoke.py             offline no-camera self-test inside the bundle
├─ windows/
│  ├─ vertebrate-win.spec
│  ├─ requirements-build-win.txt
│  ├─ build-win.ps1
│  └─ vertebrate.iss              (optional later)
├─ macos/
│  ├─ vertebrate-macos.spec
│  ├─ requirements-build-macos.txt
│  ├─ entitlements.plist
│  └─ build-macos.sh
└─ validation/
   └─ release-checklist.md
```

- **Size budgets (unpacked / zipped):**
  - Windows x64: target `<= 800 MB` unpacked (`<= 350 MB` ZIP); investigate above `1,000 MB`.
  - macOS arm64: target `<= 700 MB` unpacked (`<= 320 MB` ZIP); investigate above `900 MB`.
  - Trim candidates (only after `frozen_smoke.py` passes): `matplotlib`, `polars`, and optional Qt FFmpeg plugin (only if `QSoundEffect` siren still plays cleanly).
- **macOS `Info.plist` & entitlements:** `NSCameraUsageDescription`, `NSLocationWhenInUseUsageDescription`, `NSLocationUsageDescription`, `LSMinimumSystemVersion = 13.0`, `NSHighResolutionCapable = True`; entitlements `com.apple.security.device.camera`, `com.apple.security.personal-information.location`, `com.apple.security.cs.disable-library-validation`.

---

## 3. Phased Execution Plan

| Phase | Scope | Exit Criteria |
|---|---|---|
| **Pack-1** | Run 162-test macOS baseline; add `app_modules/paths.py`, `tests/test_paths.py` (failing-first), 7 path updates, windowed stderr redirection (`app.py`), frozen video default (`D10`), and sync `CONTEXT.md`/`HANDOFF.md`/`README.md`. | New path tests fail before and pass after; full `unittest` suite green on real PySide6; dev runs still write only under `<repo>/runtime/`. |
| **Pack-2** | Add `packaging/scripts/` (`verify_weights.py`, `collect_licenses.py`, `check_bundle.py`, `frozen_smoke.py`), `packaging/README.md`, and icon generator/assets (`vertebrate.icns`, `vertebrate.ico`). | All scripts unit-tested; `frozen_smoke.py` exits 0 from source (verifying offline predict, H.264 `compress_clip()`, `certifi`, and offscreen Qt). |
| **Pack-3** | Add macOS arm64 PyInstaller spec + `requirements-build-macos.txt` + `entitlements.plist` + `build-macos.sh`; run unsigned console & windowed builds + `check_bundle.py` + `frozen_smoke`. | `Vertebrate.app` passes `check_bundle.py`, `lipo -archs` (`arm64` only), `plutil`, and `frozen_smoke` exit 0. |
| **Pack-4** | Add Windows x64 PyInstaller spec + `requirements-build-win.txt` + `build-win.ps1`; run console & windowed builds + `check_bundle.py` + `frozen_smoke`. | `dist/windows/Vertebrate` passes `check_bundle.py` (no CUDA/forbidden files), `frozen_smoke` exit 0, and stays under size budget. |
| **Pack-5** | Size trimming (measured one exclude at a time), clean-machine 14-row smoke matrix (camera, location, H.264 Discord playback, read-only install, shutdown), signing/notarization, and `SHA256SUMS.txt`. | All 14 smoke rows pass on clean/quarantined artifacts; `packaging/validation/` report saved. |
