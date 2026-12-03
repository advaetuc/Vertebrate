# Vertebrate packaging

Run the Pack-2 tools from the repository root with the active project or build
environment. The commands below use the macOS development interpreter. On
Windows, use `.venv\Scripts\python.exe` or the corresponding build interpreter.

## Locked decisions

| Decision | Requirement |
|---|---|
| D1 | Internal/demo builds first. Publish full corresponding source and AGPL-3.0 notices for Ultralytics 8.3.203 and its weights before any public binary release. |
| D2 | macOS 13+ on Apple Silicon (`arm64`). |
| D3 | Pin `torch==2.8.0` and `torchvision==0.23.0` in the macOS build requirements for the isolated `.venv-build`. |
| D4 | macOS bundle identifier `com.advaetuc.vertebrate`. |
| D5 | Unsigned Windows internal/demo builds. Authenticode before a wider pilot. |
| D6 | Pack-1 splits resource and writable data paths and updates the cleared-log wording. |
| D7 | Development writes to `<repo>/runtime`. Frozen Windows uses `%LOCALAPPDATA%\Vertebrate`. Frozen macOS uses `~/Library/Application Support/Vertebrate`. `VERTEBRATE_DATA_DIR` overrides all three. |
| D8 | Frozen launches without stderr append stdout and stderr to `logs/vertebrate.log` under the data root. |
| D9 | Exclude `tools/`, `tests/`, `docs/`, `data/videos/`, `output/`, `Claude outputs/`, `.archive/`, `cleanup-legacy.ps1`, `runtime/`, and `discord_webhook.txt`. |
| D10 | Fall video defaults off in frozen builds until the user opts in. It defaults on in development. |
| D11 | Include `models/yolo11n-pose.pt` and `models/manifest.json` in the resource root. Verify size and SHA-256 before building. Missing weights fail locally. |
| D12 | Use PyInstaller 6.22.3 and pyinstaller-hooks-contrib 2026.10 in onedir mode. Ship a Windows ZIP and a macOS `.app` zipped with `ditto`. Inno Setup and DMG are optional later. |

## Tools

```sh
.venv/bin/python packaging/scripts/verify_weights.py
.venv/bin/python packaging/scripts/verify_weights.py --weights /path/to/yolo11n-pose.pt
.venv/bin/python packaging/scripts/collect_licenses.py --out packaging/build/licenses
.venv/bin/python packaging/scripts/make_icons.py
.venv/bin/python packaging/scripts/frozen_smoke.py --allow-unfrozen
```

- **Verify weights** checks the repository root and `models/` in that order by
  default. `--weights` selects a specific file.
- **Collect licenses** uses the installed distributions in its interpreter.
  Use a fresh staging directory for each build. The default output is
  `packaging/build/licenses`, with package versions, license metadata and
  copied file paths in `INDEX.txt`.
- **Make icons** uses Pillow to generate `assets/vertebrate.ico` (16–256 px)
  and `assets/vertebrate.icns` (up to 1024 px). Use `--out` for another folder.
- **Smoke test** checks weights, offline CPU inference, missing weights, MJPEG
  and H.264, certifi, offscreen Qt and the writable data folders. It uses a
  temporary data root and no camera. The default requires a frozen executable.
  Run that executable from a console to see its report. `--online` adds a live
  HTTPS request to `https://example.com/` for the TLS check only.

Once Pack-3 or Pack-4 has produced a bundle, check the **unpacked** directory.
Supply the entire `.app` or Windows onedir folder so the scan covers every
entry. The validator uses decimal MB and checks the required files in a single
resource root. It recognizes the flat layout, Windows `_internal/`, and macOS
`Contents/Frameworks/` or `Contents/Resources/`. The scan also rejects
environment files, extra weights, CUDA libraries, static `.lib` files, and
torch headers.

```sh
.venv/bin/python packaging/scripts/check_bundle.py dist/macos/Vertebrate.app --platform macos --max-mb 700
.venv/bin/python packaging/scripts/check_bundle.py dist/windows/Vertebrate --platform windows --max-mb 800
```

ZIP targets are 320 MB for macOS and 350 MB for Windows.

## macOS arm64 build

```sh
packaging/macos/build-macos.sh
```

Run on Apple Silicon with Python 3.12 and the Xcode Command Line Tools. The
script uses `.venv-build`, resolves wheels for macOS 13, and produces
`dist/macos/Vertebrate.app` and `dist/Vertebrate-macos-arm64-0.1.0.zip`. It
shares the app's frameworks with the console smoke executable, then removes
that executable before archiving. The internal build uses Apple's ad-hoc
signature. Set `VERTEBRATE_SIGN_ID` to a Developer ID identity for a signed
build.

## Windows x64 build

```powershell
.\packaging\windows\build-win.ps1
```

Run on Windows x64 with the Python 3.12 launcher. The script uses
`.venv-build` and produces `dist\Vertebrate-win-x64-0.1.0.zip` and its SHA-256
checksum file. Set `VERTEBRATE_CONSOLE=1` for a diagnostic console build.
Both release ZIPs include `README-FIRST.txt` beside the app.

## Workflow

1. **Pack-1** verifies the source baseline, splits resources from writable
   data, captures windowed logs, and makes packaged recording opt-in.
2. **Pack-2** verifies weights, stages licenses, adds bundle guards, runs the
   source smoke test and generates both icons.
3. **Pack-3** builds unsigned macOS arm64 console and windowed variants. Run
   the bundle guard and frozen smoke test, and check architecture and plist.
   Set the 13.0 minimum OS and configure camera and location usage strings and
   entitlements per the blueprint.
4. **Pack-4** builds Windows x64 console and windowed variants. Run the same
   bundle and smoke checks before creating the ZIP.
5. **Pack-5** trims size with repeated smoke tests, validates the clean-machine
   checklist, signs or notarizes the release artifacts, and records
   `SHA256SUMS.txt`.
