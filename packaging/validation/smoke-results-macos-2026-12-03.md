# macOS packaging smoke results — 3 Dec 2026

Vertebrate 0.1.0 on the arm64 build host, macOS 27.2.1 (26B131).
Sizes use decimal MB. The unpacked size counts regular files and skips symlink aliases.

## Measured size

| Build | App (MB) | ZIP (MB) | Frozen smoke |
|---|---:|---:|---|
| Before trimming | 832.377 | 284.062 | 8/8 in Pack-3 |
| Exclude Matplotlib and Polars | 663.458 | 227.688 | 8/8 |
| Add optional Qt Python binding exclusions | 663.458 | 227.687 | 8/8 |

The largest initial directories were `Contents/Frameworks/torch` (249.023 MB),
`_polars_runtime_32` (148.890 MB), `PySide6` (94.312 MB), `cv2` (91.639 MB),
and `scipy` (62.466 MB). The two largest files were `libtorch_cpu.dylib`
(212.051 MB) and `_polars_runtime.abi3.so` (148.890 MB).
Matplotlib data accounted for 9.648 MB of the untrimmed app. The Qt
exclusion group left unpacked size unchanged. The Qt virtual keyboard plugin
still links the native QtQuick and QtQml libraries.

Final ZIP SHA-256 from `dist/SHA256SUMS.txt`:

```text
97309f773e72f7b47e2909b0d63d5e94c34186d7ff9a28a3c47f51a2d81a055b  Vertebrate-macos-arm64-0.1.0.zip
```

## Automated results

| Check | Result |
|---|---|
| `env -u VERTEBRATE_SIGN_ID PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 packaging/macos/build-macos.sh` | Exit 0 for both trim groups. Final archives are within the 700 MB unpacked and 320 MB ZIP limits. |
| `lipo -archs` on the extracted `Vertebrate` executable | `arm64` only. |
| `plutil -p` on the extracted `Info.plist` | Version `0.1.0`, bundle ID `com.advaetuc.vertebrate`, minimum OS `13.0`, and all three camera and location usage keys present. |
| `vertebrate-smoke` inside the bundle before archiving | Exit 0, 8/8. Verified weights, offline imports, CPU YOLO prediction with zero network attempts, missing-weight handling, H.264 `avc1`, certifi, offscreen Qt including `QSoundEffect` construction, and writable data folders. |
| `check_bundle.py --max-mb 700 --platform macos` on the extracted app | Exit 0. Coverage includes forbidden contents and required resources. |
| `codesign --verify --deep --strict` on the extracted app | Exit 0. Ad-hoc signature intact. The ZIP contains `README-FIRST.txt` and the app contains no smoke executable. |
| `shasum -a 256 -c SHA256SUMS.txt` from `dist/` | ZIP matched. |
| `git diff --check` and `.venv/bin/python -m compileall -q app.py app_modules tests tools packaging/scripts` | Passed. |
| `.venv/bin/python -m unittest discover -s tests -v` | 186 passed, 0 failed. |

AVFoundation emitted a warning during encoding. The resulting `avc1` clip
was 3,899 bytes and all 30 frames decoded.

## Pending validation

All 14 manual rows in the [release checklist](release-checklist.md) are pending
on clean machines, including GUI use, real camera and location permissions,
audible alarm playback, and Discord delivery. Windows x64 build and frozen
smoke are pending. Developer ID signing, notarization and Windows Authenticode
remain distribution gates.
