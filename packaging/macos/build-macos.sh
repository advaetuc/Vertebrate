#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
    echo "Run this build with native arm64 macOS tools." >&2
    exit 1
fi

build_python=.venv-build/bin/python
if [[ ! -x "$build_python" ]]; then
    if command -v python3.12 >/dev/null; then
        python312=$(command -v python3.12)
    elif command -v uv >/dev/null; then
        python312=$(uv --no-cache python find --system 3.12)
    else
        echo "Python 3.12 is required to create .venv-build." >&2
        exit 1
    fi
    "$python312" -m venv .venv-build
fi
"$build_python" -c 'import platform, sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and platform.machine() == "arm64" else "The build environment requires arm64 Python 3.12.")'

build_dir=packaging/build
macos_dir=packaging/macos
dist_dir=dist/macos
app="$dist_dir/Vertebrate.app"
main="$app/Contents/MacOS/Vertebrate"
smoke="$app/Contents/MacOS/vertebrate-smoke"
plist="$app/Contents/Info.plist"
zip=dist/Vertebrate-macos-arm64-0.1.0.zip
wheels="$build_dir/macos-wheels"

# Resolve wheels for the deployment floor even when the build host is newer.
"$build_python" -m pip download --only-binary=:all: --platform macosx_13_0_arm64 \
    --find-links "$wheels" --dest "$wheels" --no-cache-dir -r "$macos_dir/requirements-build-macos.txt"
"$build_python" -m pip install --no-index --find-links "$wheels" --force-reinstall \
    -r "$macos_dir/requirements-build-macos.txt"
"$build_python" -m pip check
"$build_python" packaging/scripts/verify_weights.py --weights models/yolo11n-pose.pt
rm -rf "$build_dir/licenses"
"$build_python" packaging/scripts/collect_licenses.py --out "$build_dir/licenses"
PYINSTALLER_CONFIG_DIR="$PWD/$build_dir/pyinstaller-cache" \
    MPLCONFIGDIR="$PWD/$build_dir/matplotlib" \
    VERTEBRATE_BUILD_SMOKE=1 "$build_python" -m PyInstaller --noconfirm --clean \
    --workpath "$build_dir/macos" --distpath "$dist_dir" "$macos_dir/vertebrate-macos.spec"

"$build_python" packaging/scripts/check_bundle.py "$app" --max-mb 900 --platform macos
archs=$(lipo -archs "$main")
echo "lipo -archs $main: $archs"
[[ "$archs" == arm64 ]]
plutil -p "$plist"
for key in NSCameraUsageDescription NSLocationWhenInUseUsageDescription NSLocationUsageDescription; do
    [[ -n "$(plutil -extract "$key" raw -expect string -o - "$plist")" ]]
done

"$smoke"
rm "$smoke"
# Removing a nested executable invalidates the signature on the enclosing app.
# Apple Silicon requires an ad-hoc signature even for the internal build.
sign_args=(--force --sign "${VERTEBRATE_SIGN_ID:--}" --entitlements "$macos_dir/entitlements.plist")
if [[ -n "${VERTEBRATE_SIGN_ID:-}" ]]; then
    sign_args+=(--options runtime --timestamp)
fi
codesign "${sign_args[@]}" "$app"
codesign --verify --deep --strict "$app"
"$build_python" packaging/scripts/check_bundle.py "$app" --max-mb 700 --platform macos

zip_work=$(mktemp -d dist/.vertebrate-zip.XXXXXX)
trap 'rm -rf "$zip_work"' EXIT
ditto -c -k --keepParent "$app" "$zip_work/Vertebrate.zip"
zip -q -j "$zip_work/Vertebrate.zip" packaging/README-FIRST.txt
if (( $(stat -f %z "$zip_work/Vertebrate.zip") > 320000000 )); then
    echo "Release ZIP exceeds the 320 MB limit." >&2
    exit 1
fi
mv -f "$zip_work/Vertebrate.zip" "$zip"
"$build_python" packaging/scripts/update_checksums.py dist
"$build_python" -c 'import sys; from pathlib import Path; path = Path(sys.argv[1]); print(f"ZIP size: {path.stat().st_size / 1e6:.3f} MB")' "$zip"
