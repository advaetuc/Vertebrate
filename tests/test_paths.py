"""Runtime path selection, offline configuration, and import boundaries."""
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parent.parent


class PathSelectionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.bundle = self.root / "bundle"
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("VERTEBRATE_DATA_DIR", None)
        self.enterContext(patch.object(sys, "_MEIPASS", str(self.bundle), create=True))

    def test_development_roots(self):
        from app_modules import paths

        with patch.object(sys, "frozen", False, create=True):
            self.assertFalse(paths.is_frozen())
            self.assertEqual(paths.resource_root(), REPO_ROOT)
            self.assertEqual(paths.data_root(), REPO_ROOT / "runtime")

    def test_frozen_windows_roots(self):
        from app_modules import paths

        local_app_data = self.root / "AppData" / "Local"
        with (patch.object(sys, "frozen", True, create=True),
              patch.object(sys, "platform", "win32"),
              patch.dict(os.environ, LOCALAPPDATA=str(local_app_data))):
            self.assertTrue(paths.is_frozen())
            self.assertEqual(paths.resource_root(), self.bundle)
            self.assertEqual(paths.data_root(), local_app_data / "Vertebrate")

    def test_frozen_macos_roots(self):
        from app_modules import paths

        home = self.root / "home"
        with (patch.object(sys, "frozen", True, create=True),
              patch.object(sys, "platform", "darwin"),
              patch.object(Path, "home", return_value=home)):
            self.assertTrue(paths.is_frozen())
            self.assertEqual(paths.resource_root(), self.bundle)
            self.assertEqual(paths.data_root(), home / "Library" / "Application Support" / "Vertebrate")

    def test_override_takes_precedence_in_development_and_frozen_modes(self):
        from app_modules import paths

        override = self.root / "override with spaces"
        with patch.dict(os.environ, VERTEBRATE_DATA_DIR=str(override)):
            for frozen, platform in ((False, "darwin"), (True, "win32"), (True, "darwin")):
                with (self.subTest(frozen=frozen, platform=platform),
                      patch.object(sys, "frozen", frozen, create=True),
                      patch.object(sys, "platform", platform)):
                    self.assertIs(paths.is_frozen(), frozen)
                    self.assertEqual(paths.resource_root(), self.bundle if frozen else REPO_ROOT)
                    self.assertEqual(paths.data_root(), override)


class PathIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def run_import_check(self, script):
        result = subprocess.run(
            [sys.executable, "-c", dedent(script)],
            cwd=REPO_ROOT,
            env={**os.environ, "VERTEBRATE_DATA_DIR": str(self.root)},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_common_configures_offline_environment_without_importing_ultralytics(self):
        self.run_import_check("""
            import os
            import sys
            from pathlib import Path

            expected = {
                "YOLO_OFFLINE": "true",
                "ULTRALYTICS_OFFLINE": "1",
                "YOLO_AUTOINSTALL": "false",
                "YOLO_CONFIG_DIR": str(Path(os.environ["VERTEBRATE_DATA_DIR"]) / "logs" / "standalone-yolo"),
            }
            for name in expected:
                os.environ.pop(name, None)
            import app_modules.common

            assert "ultralytics" not in sys.modules
            actual = {name: os.environ.get(name) for name in expected}
            assert actual == expected, actual
        """)

    def test_writable_paths_follow_data_dir(self):
        self.run_import_check("""
            import os
            from pathlib import Path
            from app_modules import common, fallanalysis, caregivers, recorder

            root = Path(os.environ["VERTEBRATE_DATA_DIR"])
            paths = {
                "DATA_DIR": (getattr(common, "DATA_DIR", None), root),
                "FALL_LOG_DIR": (common.FALL_LOG_DIR, root / "logs" / "falls"),
                "ALARM_SOUND": (common.ALARM_SOUND, root / "sounds" / "alarm.wav"),
                "PERFORMANCE_LOG_DIR": (fallanalysis.PERFORMANCE_LOG_DIR, root / "logs" / "performance"),
                "FIXED_WEBHOOK_FILE": (caregivers.FIXED_WEBHOOK_FILE, root / "config" / "discord_webhook.txt"),
                "RECORDINGS_DIR": (recorder.RECORDINGS_DIR, root / "cache" / "recordings"),
            }
            mismatches = {name: actual for name, (actual, expected) in paths.items() if actual != expected}
            assert not mismatches, mismatches
        """)

    def test_recorder_import_stays_qt_free(self):
        self.run_import_check("""
            import sys
            import app_modules.recorder

            assert "PySide6" not in sys.modules
        """)

    def test_missing_weights_fail_without_network_access(self):
        from app_modules import common

        with (patch.object(common, "APP_DIR", self.root),
              patch.object(socket.socket, "connect", side_effect=AssertionError("Unexpected outbound connection"))
              as connect):
            with self.assertRaises(FileNotFoundError):
                common.local_weights()
            connect.assert_not_called()
