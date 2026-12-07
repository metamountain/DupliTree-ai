"""Platform helpers: opening paths with the system and the per-user
data / log locations.

Windows keeps its historical locations exactly (``%LOCALAPPDATA%\\Duplitree``
for the log tree, ``os.startfile`` for opening a file or folder); macOS
moves to the per-user Library locations (``~/Library/Application
Support/Duplitree`` for settings, ``~/Library/Logs/Duplitree`` for the
log) and opens paths through the ``open`` command.  Everything else
(Linux) falls back to the existing XDG-ish locations.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

__all__ = [
    "app_data_dir",
    "file_manager_name",
    "log_dir",
    "open_folder",
    "open_path",
    "reveal_path",
]


def _home() -> Path:
    return Path.home()


def app_data_dir() -> Path:
    """The app's per-user data directory (settings, theme, prompt templates).

    ``%LOCALAPPDATA%\\Duplitree`` on Windows (``LOCALAPPDATA`` unset:
    ``~/.local/state/Duplitree``, the pre-helper fallback),
    ``~/Library/Application Support/Duplitree`` on macOS,
    ``~/.local/state/Duplitree`` elsewhere.
    """
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or _home() / ".local" / "state")
    elif sys.platform == "darwin":
        base = _home() / "Library" / "Application Support"
    else:
        base = _home() / ".local" / "state"
    return base / "Duplitree"


def log_dir() -> Path:
    """The directory holding ``duplitree.log``.

    ``%LOCALAPPDATA%\\Duplitree\\logs`` on Windows (``LOCALAPPDATA`` unset:
    ``~/.local/state/Duplitree/logs``), ``~/Library/Logs/Duplitree`` on
    macOS, ``~/.local/state/Duplitree/logs`` elsewhere.
    """
    if sys.platform == "darwin":
        return _home() / "Library" / "Logs" / "Duplitree"
    return app_data_dir() / "logs"


def open_path(path: str) -> None:
    """Open a file or folder with the system's default handler.

    ``os.startfile`` on Windows, the ``open`` command on macOS and
    ``xdg-open`` elsewhere; a missing handler or a rejected path raises,
    the caller turns that into a toast.
    """
    if os.name == "nt":
        os.startfile(path)
        return
    if sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def open_folder(path: str) -> None:
    """Open a folder in the file manager (the context-menu "open in ..."
    item): ``explorer`` on Windows (exactly as before), ``open`` on
    macOS, ``xdg-open`` elsewhere.  (``os.startfile`` on Windows would
    work too, but the historical command is kept byte-identical.)
    """
    if os.name == "nt":
        subprocess.Popen(["explorer", path])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


def reveal_path(path: str) -> None:
    """Reveal a file or folder in the file manager (selecting a file).

    ``explorer /select`` on Windows, ``open -R`` on macOS, the parent
    folder through ``xdg-open`` elsewhere.
    """
    if os.name == "nt":
        subprocess.Popen(f'explorer /select,"{path}"')
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", path])
    else:
        parent = os.path.dirname(path) or os.sep
        subprocess.Popen(["xdg-open", parent])


def file_manager_name() -> str:
    """The file manager's display name for menu labels."""
    if os.name == "nt":
        return "Explorer"
    if sys.platform == "darwin":
        return "Finder"
    return "the file manager"
