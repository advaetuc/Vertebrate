"""Locate application resources and writable runtime data."""
import os
import sys
from pathlib import Path


def is_frozen() -> bool:
    """Return whether the application is running from a frozen bundle."""
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Return the bundle directory or the repository root in development."""
    if is_frozen():
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def data_root() -> Path:
    """Return the directory for writable application files."""
    override = os.environ.get("VERTEBRATE_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if not is_frozen():
        return resource_root() / "runtime"
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path.home() / ".local" / "share"
    return base / "Vertebrate"
