"""Run an offline, camera-free smoke test of the Vertebrate bundle."""
import argparse
import os
import socket
import ssl
import sys
import tempfile
import urllib.request
from pathlib import Path
from unittest.mock import patch

from verify_weights import MANIFEST_PATH, WEIGHTS_PATH, verify_weights


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def check_prediction(common, weights: Path, manifest: Path) -> None:
    import numpy as np

    local = common.local_weights()
    if local != weights:
        verify_weights(local, manifest)
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    dict.__setitem__(SETTINGS, "sync", False)
    dict.__setitem__(SETTINGS, "hub", False)
    model = YOLO(str(local), task="pose")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = model.predict(frame, device="cpu", conf=common.DET_CONF_MIN, verbose=False, save=False)
    require(len(result) == 1 and result[0].orig_shape == (480, 640), "YOLO did not return the expected frame result")


def check_missing_weights(common, empty_root: Path) -> None:
    empty_root.mkdir()
    with patch.object(common, "APP_DIR", empty_root):
        try:
            common.local_weights()
        except FileNotFoundError:
            return
    raise RuntimeError("local_weights() accepted an empty resource root")


def decoded_frames(path: Path) -> int:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        require(capture.isOpened(), f"Could not read {path.name}")
        frames = 0
        while capture.grab():
            ok, _ = capture.retrieve()
            require(ok, f"Could not decode frame {frames + 1} of {path.name}")
            frames += 1
        return frames
    finally:
        capture.release()


def check_video(root: Path) -> None:
    import cv2
    import numpy as np

    from app_modules.recorder import RECORD_FPS, compress_clip

    count = int(3 * RECORD_FPS)
    size = (640, 480)
    segment = root / "sample.avi"
    writer = cv2.VideoWriter(str(segment), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), RECORD_FPS, size)
    try:
        require(writer.isOpened(), "Could not open the MJPEG writer")
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        for index in range(count):
            frame.fill(index * 8)
            writer.write(frame)
    finally:
        writer.release()

    frames = decoded_frames(segment)
    require(frames == count, f"MJPEG round-trip decoded {frames} of {count} frames")

    clip = root / "sample.mp4"
    result = compress_clip([(segment, None)], clip)
    print(f"Video encoder: {result['codec']} ({result['bytes']:,} bytes)", flush=True)
    require(result["h264"] is True, f"H.264 encoding required, got {result['codec']}")
    require(0 < clip.stat().st_size == result["bytes"] <= 8_000_000, "MP4 size failed the 8,000,000-byte check")
    frames = decoded_frames(clip)
    require(frames == result["frames"], f"H.264 round-trip decoded {frames} of {result['frames']} frames")


def check_tls(online: bool) -> None:
    import certifi

    bundle = Path(certifi.where())
    require(bundle.is_file(), f"certifi CA bundle missing: {bundle}")
    context = ssl.create_default_context(cafile=str(bundle))
    if online:
        request = urllib.request.Request("https://example.com/", method="HEAD")
        with urllib.request.urlopen(request, context=context, timeout=10):
            pass


def check_qt(root: Path) -> None:
    from PySide6 import QtSerialPort
    from PySide6.QtCore import QSettings
    from PySide6.QtMultimedia import QSoundEffect
    from PySide6.QtPositioning import QGeoPositionInfoSource
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication(["vertebrate-smoke"])
    require(application.platformName() == "offscreen", f"Qt platform is {application.platformName()}, expected offscreen")
    ini = str(root / "smoke.ini")
    settings = QSettings(ini, QSettings.Format.IniFormat)
    settings.setValue("smoke/marker", "vertebrate")
    settings.sync()
    require(settings.status() == QSettings.Status.NoError, "QSettings could not write the smoke marker")
    del settings
    settings = QSettings(ini, QSettings.Format.IniFormat)
    require(settings.value("smoke/marker") == "vertebrate", "QSettings did not read back the smoke marker")

    sound = QSoundEffect()
    require(callable(sound.play), "QSoundEffect is unavailable")
    sources = QGeoPositionInfoSource.availableSources()
    require(bool(sources), "Qt Positioning reported no sources")
    require(hasattr(QtSerialPort, "QSerialPort"), "QtSerialPort.QSerialPort is unavailable")
    print(f"Qt Positioning sources: {', '.join(sources)}", flush=True)
    del sound


def check_writable_folders(root: Path) -> None:
    from app_modules.paths import data_root

    require(data_root() == root, "data_root() ignored VERTEBRATE_DATA_DIR")
    for relative in ("logs", "logs/falls", "logs/falls/cleared", "logs/performance", "logs/standalone-yolo",
                     "sounds", "cache/recordings/segments", "cache/recordings/clips", "config"):
        folder = root / relative
        folder.mkdir(parents=True, exist_ok=True)
        marker = folder / "smoke-write.txt"
        marker.write_text("vertebrate", encoding="utf-8")
        require(marker.read_text(encoding="utf-8") == "vertebrate", f"Data folder write failed: {folder}")
        marker.unlink()


def run_smoke(root: Path, online: bool) -> None:
    from app_modules.paths import resource_root

    weights = resource_root() / WEIGHTS_PATH
    manifest = resource_root() / MANIFEST_PATH
    verify_weights(weights, manifest)
    print("1/8 Verified bundled weights", flush=True)

    expected = {
        "YOLO_OFFLINE": "true",
        "ULTRALYTICS_OFFLINE": "1",
        "YOLO_AUTOINSTALL": "false",
        "YOLO_CONFIG_DIR": str(root / "logs" / "standalone-yolo"),
    }
    blocked = RuntimeError("Unexpected network attempt during offline smoke test")
    with (patch.object(socket.socket, "connect", side_effect=blocked) as connect,
          patch.object(socket.socket, "connect_ex", side_effect=blocked) as connect_ex,
          patch.object(socket, "getaddrinfo", side_effect=blocked) as resolve):
        require("ultralytics" not in sys.modules, "Ultralytics was imported before offline setup")
        for name in expected:
            os.environ.pop(name, None)
        from app_modules import common

        require("ultralytics" not in sys.modules, "common imported Ultralytics before the smoke check")
        for name, value in expected.items():
            require(os.environ.get(name) == value, f"Incorrect {name} after importing common")
        print("2/8 Verified offline environment and import order", flush=True)
        check_prediction(common, weights, manifest)
        require(not (connect.called or connect_ex.called or resolve.called), "Inference attempted a network connection")
        print("3/8 CPU YOLO prediction passed with zero network attempts", flush=True)
        check_missing_weights(common, root / "empty-resource-root")
        require(not (connect.called or connect_ex.called or resolve.called), "Missing weights triggered a network attempt")
        print("4/8 Missing weights failed locally", flush=True)

    check_video(root)
    print("5/8 MJPEG to H.264 round-trip passed", flush=True)
    check_tls(online)
    print(f"6/8 certifi TLS context loaded ({'live HTTPS passed' if online else 'offline'})", flush=True)
    check_qt(root)
    print("7/8 Offscreen Qt checks passed", flush=True)
    check_writable_folders(root)
    print("8/8 Writable data folders passed", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-unfrozen", action="store_true", help="Allow a source-tree smoke test")
    parser.add_argument("--online", action="store_true", help="Also make a certificate-validated HTTPS request")
    args = parser.parse_args(argv)
    if not getattr(sys, "frozen", False):
        if not args.allow_unfrozen:
            parser.error("a frozen executable is required (use --allow-unfrozen for a source-tree run)")
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        with tempfile.TemporaryDirectory(prefix="vertebrate-smoke-") as directory:
            root = Path(directory).resolve()
            with patch.dict(os.environ, VERTEBRATE_DATA_DIR=str(root), QT_QPA_PLATFORM="offscreen"):
                run_smoke(root, args.online)
    except Exception as exc:
        print(f"Smoke test failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
