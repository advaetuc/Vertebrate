"""Standalone webcam pose demo entry point.

Run with the project's Python environment: python app.py
"""
import sys

from app_modules.paths import data_root, is_frozen


def main():
    if is_frozen() and sys.stderr is None:
        log_dir = data_root() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = (log_dir / "vertebrate.log").open("a", buffering=1, encoding="utf-8")

    from PySide6.QtWidgets import QApplication
    from app_modules.common import apply_dark_theme
    from app_modules.mainwindow import MainWindow

    application = QApplication(sys.argv)
    application.setApplicationName("Vertebrate")
    apply_dark_theme(application)
    window = MainWindow()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
