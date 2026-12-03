"""CLI checks for the packaging guards and reproducible icon generator."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "packaging" / "scripts"
WEIGHTS = ROOT / "models" / "yolo11n-pose.pt"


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
