"""CLI checks for the packaging guards and reproducible icon generator."""
import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "packaging" / "scripts"
WEIGHTS = ROOT / "models" / "yolo11n-pose.pt"


class WindowsPackagingConfigTest(unittest.TestCase):
    def test_windows_spec_compiles(self):
        spec = ROOT / "packaging" / "windows" / "vertebrate-win.spec"
        compile(spec.read_text(encoding="utf-8"), str(spec), "exec")

    def test_windows_build_pins_match_macos(self):
        windows = ROOT / "packaging" / "windows" / "requirements-build-win.txt"
        macos = ROOT / "packaging" / "macos" / "requirements-build-macos.txt"
        win_lines = windows.read_text(encoding="utf-8").splitlines()
        mac_lines = macos.read_text(encoding="utf-8").splitlines()
        self.assertIn("-r ../../requirements.txt", win_lines)
        for package in ("certifi", "pyinstaller", "pyinstaller-hooks-contrib"):
            with self.subTest(package=package):
                prefix = f"{package}=="
                windows_pin, = (line for line in win_lines if line.startswith(prefix))
                macos_pin, = (line for line in mac_lines if line.startswith(prefix))
                self.assertGreater(len(windows_pin), len(prefix))
                self.assertEqual(windows_pin, macos_pin)

    def test_readme_first_covers_boundaries_data_and_recording(self):
        guide = (ROOT / "packaging" / "README-FIRST.txt").read_text(encoding="utf-8").casefold()
        for notice in ("local vision prototype", "not a medical device", "emergency dispatch service",
                       r"%localappdata%\vertebrate", "~/library/application support/vertebrate",
                       "removing the app keeps the fall log", "default to off", "record and send fall video"):
            with self.subTest(notice=notice):
                self.assertIn(notice, guide)


class ScriptTestCase(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def run_script(self, script, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPTS / script), *map(str, args)],
            cwd=self.workspace,
            capture_output=True,
            text=True,
            timeout=60,
        )


class PackagingScriptTest(ScriptTestCase):
    def test_update_checksums_refreshes_replaced_zip_and_keeps_other_platform(self):
        mac = self.workspace / "Vertebrate-macos-arm64-0.1.0.zip"
        win = self.workspace / "Vertebrate-win-x64-0.1.0.zip"
        mac.write_bytes(b"old macOS archive")
        win.write_bytes(b"Windows archive")
        (self.workspace / "unrelated.zip").touch()
        result = self.run_script("update_checksums.py", self.workspace)
        self.assertEqual(result.returncode, 0, result.stderr)

        mac.write_bytes(b"new macOS archive")
        result = self.run_script("update_checksums.py", self.workspace)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in (mac, win)]
        self.assertEqual((self.workspace / "SHA256SUMS.txt").read_text().splitlines(), expected)

    @unittest.skipUnless(WEIGHTS.is_file(), "Local model weights are needed for this check")
    def test_verify_real_weights_at_default_path(self):
        result = self.run_script("verify_weights.py")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("SHA-256", result.stdout)
        self.assertIn("yolo11n-pose.pt", result.stdout)

    @unittest.skipUnless(WEIGHTS.is_file(), "Local model weights are needed for corruption checks")
    def test_verify_rejects_truncation_and_same_size_corruption(self):
        broken = self.workspace / "test-weights.pt"
        shutil.copyfile(WEIGHTS, broken)
        with broken.open("r+b") as file:
            first = file.read(1)
            file.seek(0)
            file.write(bytes([first[0] ^ 1]))
        result = self.run_script("verify_weights.py", "--weights", broken)
        self.assertEqual(result.returncode, 1)
        self.assertIn("SHA-256 mismatch", result.stderr)

        with broken.open("r+b") as file:
            file.truncate(1)
        result = self.run_script("verify_weights.py", "--weights", broken)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Size mismatch", result.stderr)

    def test_verify_rejects_missing_weights(self):
        result = self.run_script("verify_weights.py", "--weights", self.workspace / "missing.pt")
        self.assertEqual(result.returncode, 1)
        self.assertIn("Weights file missing", result.stderr)

    def test_collect_installed_licenses(self):
        out = self.workspace / "licenses"
        result = self.run_script("collect_licenses.py", "--out", out)
        self.assertEqual(result.returncode, 0, result.stderr)
        index = (out / "INDEX.txt").read_text(encoding="utf-8")
        self.assertIn("Package | Version | License metadata | Files", index)
        notices = [path for path in out.rglob("*")
                   if path.is_file() and path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE"))
                   and path.name != "LICENSE.metadata.txt"]
        self.assertTrue(notices, "Expected at least one copied installed license")
        self.assertTrue(any(path.relative_to(out).as_posix() in index and path.stat().st_size > 0 for path in notices))

    def test_smoke_requires_frozen_by_default(self):
        result = self.run_script("frozen_smoke.py")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--allow-unfrozen", result.stderr)

    def test_icon_generator_writes_both_formats(self):
        from PIL import Image

        out = self.workspace / "icons"
        result = self.run_script("make_icons.py", "--out", out)
        self.assertEqual(result.returncode, 0, result.stderr)
        with Image.open(out / "vertebrate.ico") as icon:
            self.assertEqual(icon.format, "ICO")
            sizes = icon.info["sizes"]
            self.assertTrue({(16, 16), (32, 32), (48, 48), (128, 128), (256, 256)} <= sizes)
        with Image.open(out / "vertebrate.icns") as icon:
            self.assertEqual(icon.format, "ICNS")
            self.assertEqual(icon.size, (1024, 1024))
            self.assertEqual(icon.convert("RGBA").getpixel((0, 0))[3], 0)


class BundleCheckTest(ScriptTestCase):
    def setUp(self):
        super().setUp()
        self.bundle = self.workspace / "Vertebrate"
        self.resources = self.bundle / "_internal"
        (self.resources / "models").mkdir(parents=True)
        for name in ("models/yolo11n-pose.pt", "models/manifest.json", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            (self.resources / name).write_text("test fixture", encoding="utf-8")

    def check_bundle(self, max_mb=1, platform="windows"):
        return self.run_script("check_bundle.py", self.bundle, "--max-mb", max_mb, "--platform", platform)

    def test_valid_windows_bundle(self):
        result = self.check_bundle()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Bundle verified", result.stdout)

    def test_valid_macos_bundle(self):
        mac_resources = self.bundle / "Contents" / "Frameworks"
        mac_resources.parent.mkdir()
        self.resources.rename(mac_resources)
        result = self.check_bundle(platform="macos")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_each_forbidden_directory(self):
        for leak in ("tools", "tests", "docs", "data/videos", "output", "Claude outputs", ".archive", "runtime"):
            with self.subTest(leak=leak):
                path = self.resources / leak
                path.mkdir(parents=True)
                try:
                    result = self.check_bundle()
                    self.assertEqual(result.returncode, 1)
                    self.assertIn("forbidden directory", result.stderr)
                    self.assertIn(path.name, result.stderr)
                finally:
                    path.rmdir()

    def test_rejects_each_forbidden_file(self):
        for leak in ("discord_webhook.txt", ".env", "cleanup-legacy.ps1", "extra.pt",
                     "cudnn64_9.dll", "libcublas.so.12", "cudart.dll", "cusparse.dll", "nvrtc.dylib",
                     "torch_cpu.lib", "torch/include/torch/extension.h"):
            with self.subTest(leak=leak):
                path = self.resources / leak
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                try:
                    result = self.check_bundle()
                    self.assertEqual(result.returncode, 1)
                    self.assertIn(path.name, result.stderr)
                finally:
                    path.unlink()

    def test_rejects_missing_required_file(self):
        (self.resources / "models" / "manifest.json").unlink()
        result = self.check_bundle()
        self.assertEqual(result.returncode, 1)
        self.assertIn("manifest.json", result.stderr)

    def test_rejects_size_overrun(self):
        (self.resources / "oversized.bin").write_bytes(b"0" * 1000)
        result = self.check_bundle(max_mb=0.001)
        self.assertEqual(result.returncode, 1)
        self.assertIn("exceeds the 0.001 MB limit", result.stderr)
