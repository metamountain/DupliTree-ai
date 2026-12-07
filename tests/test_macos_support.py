"""macOS support tests (task 42), run on the Windows build machine.

The darwin branches cannot be exercised for real here, so the tests
monkeypatch ``sys.platform`` / ``os.name`` and assert the branch the
code takes at call time.  The code under test must read both at call
time (never cache them at import time) for these tests to be meaningful.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

import duplitree.everything as everything
import duplitree.platform as platform
from duplitree import snapshot
from duplitree.execute import verify
from duplitree.ui import gpu, intro, theme
from duplitree.ui.cloud_loader import Cloud, Dot

MB = 1 << 20


def _darwin(monkeypatch) -> None:
    """Pretend the process runs on macOS."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "name", "posix")


def _linux(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "name", "posix")


def _win32(monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "name", "nt")


class _PopenSpy:
    """Records the calls ``subprocess.Popen`` would make."""

    def __init__(self) -> None:
        self.calls: list = []

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        return None


# --------------------------------------------------------------------------- #
# duplitree.platform                                                          #
# --------------------------------------------------------------------------- #


def test_open_path_dispatch(monkeypatch):
    spy = _PopenSpy()
    monkeypatch.setattr(subprocess, "Popen", spy)

    _darwin(monkeypatch)
    platform.open_path("/a b.txt")
    assert spy.calls == [(["open", "/a b.txt"],)]

    spy.calls.clear()
    _linux(monkeypatch)
    platform.open_path("/a b.txt")
    assert spy.calls == [(["xdg-open", "/a b.txt"],)]

    calls = []
    monkeypatch.setattr(os, "startfile", lambda p: calls.append(p))
    _win32(monkeypatch)
    platform.open_path("C:\\a b.txt")
    assert calls == ["C:\\a b.txt"], "Windows keeps os.startfile"


def test_open_folder_dispatch(monkeypatch):
    spy = _PopenSpy()
    monkeypatch.setattr(subprocess, "Popen", spy)

    _win32(monkeypatch)
    platform.open_folder("C:\\data")
    assert spy.calls == [(["explorer", "C:\\data"],)], \
        "the menu item keeps the historical explorer command on Windows"

    spy.calls.clear()
    _darwin(monkeypatch)
    platform.open_folder("/Volumes/Backup")
    assert spy.calls == [(["open", "/Volumes/Backup"],)]


def test_reveal_path_dispatch(monkeypatch):
    spy = _PopenSpy()
    monkeypatch.setattr(subprocess, "Popen", spy)

    _win32(monkeypatch)
    platform.reveal_path('C:\\data\\x.bin')
    assert spy.calls == [('explorer /select,"C:\\data\\x.bin"',)]

    spy.calls.clear()
    _darwin(monkeypatch)
    platform.reveal_path("/Volumes/Backup/x.bin")
    assert spy.calls == [(["open", "-R", "/Volumes/Backup/x.bin"],)]

    spy.calls.clear()
    _linux(monkeypatch)
    platform.reveal_path("/home/u/x.bin")
    assert spy.calls == [(["xdg-open", "/home/u"],)]


def test_file_manager_name(monkeypatch):
    _darwin(monkeypatch)
    assert platform.file_manager_name() == "Finder"
    _linux(monkeypatch)
    assert platform.file_manager_name() == "the file manager"
    _win32(monkeypatch)
    assert platform.file_manager_name() == "Explorer"


def test_app_data_dir_and_log_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(platform, "_home", lambda: tmp_path)

    _darwin(monkeypatch)
    assert platform.app_data_dir() == tmp_path / "Library" / "Application Support" / "Duplitree"
    assert platform.log_dir() == tmp_path / "Library" / "Logs" / "Duplitree"

    local = tmp_path / "local"
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    _win32(monkeypatch)
    assert platform.app_data_dir() == local / "Duplitree"
    assert platform.log_dir() == local / "Duplitree" / "logs"

    monkeypatch.delenv("LOCALAPPDATA")
    _win32(monkeypatch)
    assert platform.app_data_dir() == tmp_path / ".local" / "state" / "Duplitree"
    assert platform.log_dir() == tmp_path / ".local" / "state" / "Duplitree" / "logs"


def test_theme_default_path_darwin(monkeypatch, tmp_path):
    monkeypatch.setattr(platform, "_home", lambda: tmp_path)
    _darwin(monkeypatch)
    assert theme.default_path() == (
        tmp_path / "Library" / "Application Support" / "Duplitree" / "theme.json")


# --------------------------------------------------------------------------- #
# scanner: platform gates and the skip rules                                 #
# --------------------------------------------------------------------------- #


def test_select_scanner_is_windows_only(monkeypatch, caplog):
    import logging
    caplog.set_level(logging.INFO, logger="duplitree.everything")
    monkeypatch.setattr(everything, "find_es", lambda: "es.exe")
    _darwin(monkeypatch)
    scanner, reason = everything.select_scanner()
    assert scanner == "filesystem"
    assert "Windows-only" in reason
    assert "Scanner selection: filesystem" in caplog.text

    _win32(monkeypatch)
    monkeypatch.setattr(everything, "find_es", lambda: None)
    scanner, reason = everything.select_scanner()
    assert scanner == "filesystem"
    assert "not found" in reason, "the Windows selection path is untouched"


def test_snapshot_skip_dir_names():
    for name in ("$recycle.bin", "duplikill-bin", "@eadir",
                 ".synologyworkingdirectory"):
        assert snapshot._skip_dir_name(name)
    assert not snapshot._skip_dir_name("System"), \
        "names outside the skip set are scanned"


def test_is_junction_no_op_off_windows(monkeypatch):
    class Fake:
        pass    # no is_junction attribute, like os.DirEntry off Windows

    class JunctionEntry:
        """Stands in for a Windows DirEntry: the predicate must hand its
        is_junction() result through unchanged."""

        def __init__(self, value: bool):
            self._value = value

        def is_junction(self) -> bool:
            return self._value

    # On a real Windows host the branch delegates to the entry's own
    # is_junction(): both outcomes must come straight through (an always-False
    # stub would fail the True case).
    if os.name == "nt":
        assert snapshot._is_junction(JunctionEntry(True)) is True
        assert snapshot._is_junction(JunctionEntry(False)) is False
        assert verify._is_junction(JunctionEntry(True)) is True
        assert verify._is_junction(JunctionEntry(False)) is False

    _darwin(monkeypatch)
    assert snapshot._is_junction(Fake()) is False
    assert verify._is_junction(Fake()) is False


def test_volume_root_macos(monkeypatch):
    _darwin(monkeypatch)
    assert snapshot._volume_root("/") == "/"
    assert snapshot._volume_root("/Volumes/Backup") == "/Volumes/Backup"
    assert snapshot._volume_root("/Volumes/Backup/") == "/Volumes/Backup"
    assert snapshot._volume_root("/Volumes/Backup/x") is None
    assert snapshot._volume_root("/Volumes") is None
    assert snapshot._volume_root("/Users") is None, \
        "a path on the data volume is not a volume root"

    _win32(monkeypatch)
    assert snapshot._volume_root("/") is None, "posix roots are not Windows volume roots"
    assert snapshot._volume_root("d:/") == "d:\\"


def test_verify_empty_directory_off_windows(monkeypatch, tmp_path):
    _darwin(monkeypatch)
    assert verify._empty_directory(str(tmp_path)), \
        "an empty directory stays empty off Windows"

    (tmp_path / "x.bin").write_bytes(b"x")
    assert not verify._empty_directory(str(tmp_path))

    # A symlink anywhere in the subtree makes it not empty, on every platform
    # (the is_symlink check is never gated; only is_junction is Windows-only).
    nested = tmp_path / "nest"
    nested.mkdir()
    try:
        os.symlink(str(nested), str(nested / "link"))
    except OSError:
        pytest.skip("OS refused to create the link")
    assert not verify._empty_directory(str(nested))


# --------------------------------------------------------------------------- #
# OpenGL: the darwin 4.1 core context and the shader version swap            #
# --------------------------------------------------------------------------- #


class _FakeFormat:
    def __init__(self, version: tuple) -> None:
        self._version = version

    def version(self) -> tuple:
        return self._version


class _FakeContext:
    def __init__(self, version: tuple) -> None:
        self._format = _FakeFormat(version)

    def format(self) -> _FakeFormat:
        return self._format


def test_shader_sources_by_platform(monkeypatch):
    _win32(monkeypatch)
    vert, frag = gpu.shader_sources(_FakeContext((3, 3)))
    assert "#version 330\n" in vert and "#version 330\n" in frag
    assert "#version 410" not in vert

    _darwin(monkeypatch)
    vert, frag = gpu.shader_sources(_FakeContext((4, 1)))
    assert "#version 410\n" in vert and "#version 410\n" in frag
    assert "#version 330" not in vert and "#version 330" not in frag

    _win32(monkeypatch)
    vert, frag = gpu.shader_sources(_FakeContext((3, 2)))
    assert "#version 130\n" in vert and "#version 130\n" in frag, \
        "the software-OpenGL 3.0 fallback is kept"


# --------------------------------------------------------------------------- #
# start screen: the macOS volume list                                         #
# --------------------------------------------------------------------------- #


class _FakeVolume:
    def __init__(self, root: str, name: str = "") -> None:
        self._root = root
        self._name = name

    def isValid(self):
        return True

    def isReady(self):
        return True

    def bytesTotal(self):
        return 10**9

    def bytesAvailable(self):
        return 5 * 10**8

    def rootPath(self):
        return self._root

    def displayName(self):
        return self._name

    def name(self):
        return self._name


def test_list_drives_filters_the_apfs_container(monkeypatch):
    volumes = [
        _FakeVolume("/", "Macintosh HD"),
        _FakeVolume("/System/Volumes/Data"),
        _FakeVolume("/System/Volumes/Preboot"),
        _FakeVolume("/System/Volumes/VM"),
        _FakeVolume("/Volumes"),
        _FakeVolume("/Volumes/Backup", "Backup"),
    ]

    class FakeStorageInfo:
        @staticmethod
        def mountedVolumes():
            return volumes

    monkeypatch.setattr(intro, "QStorageInfo", FakeStorageInfo)

    _darwin(monkeypatch)
    roots = {d.root for d in intro.list_drives()}
    assert roots == {"/", "/Volumes/Backup"}, \
        "only the root and the attached volumes become tiles on macOS"

    _win32(monkeypatch)
    roots = {d.root for d in intro.list_drives()}
    assert roots == {v._root for v in volumes}, \
        "off darwin every mounted volume is offered"


# --------------------------------------------------------------------------- #
# the context menu opens through the platform helpers                         #
# --------------------------------------------------------------------------- #


def test_context_menu_manager_items(qapp, monkeypatch):
    """The manager items label themselves with the platform's file manager
    name and hand the path to the platform helpers: on this (Windows)
    test machine that is "… in Explorer" and the historical explorer
    commands."""
    from tests.test_ui_nav_polish import _menu_view, _open_menu

    calls = []
    monkeypatch.setattr(platform, "reveal_path", lambda p: calls.append(("reveal", p)))
    monkeypatch.setattr(platform, "open_folder", lambda p: calls.append(("open", p)))

    c = Cloud(None, "files", "", 0, 0, 0, "loose")
    d = Dot("shared.bin", "a/shared.bin", 5 * MB, 0)
    c.dots = [d]
    view = _menu_view(qapp, "dot", c)
    menu = _open_menu(view, monkeypatch)
    labels = [a.text() for a in menu.actions()]
    manager = platform.file_manager_name()
    assert f"show in {manager}" in labels
    next(a for a in menu.actions() if a.text() == f"show in {manager}").trigger()
    assert calls == [("reveal", view._abs(d))]

    calls.clear()
    f = Cloud(7, "a", "a", 10 * MB, 2, 0, "dir")
    menu = _open_menu(_menu_view(qapp, "cloud", f), monkeypatch)
    labels = [a.text() for a in menu.actions()]
    assert f"open in {manager}" in labels
    next(a for a in menu.actions() if a.text() == f"open in {manager}").trigger()
    # the cloud's path, resolved against the view's root ("" in the bare view)
    assert calls == [("open", os.path.join(view.root_dir, f.path.replace("/", os.sep)))]


def test_context_menu_labels_follow_the_platform(qapp, monkeypatch):
    """With the process pretending to run on macOS the same menu reads
    "show in Finder" / "open in Finder"."""
    from tests.test_ui_nav_polish import _menu_view, _open_menu

    monkeypatch.setattr(platform, "reveal_path", lambda p: None)
    monkeypatch.setattr(platform, "open_folder", lambda p: None)
    _darwin(monkeypatch)

    c = Cloud(None, "files", "", 0, 0, 0, "loose")
    d = Dot("shared.bin", "a/shared.bin", 5 * MB, 0)
    c.dots = [d]
    labels = [a.text() for a in
              _open_menu(_menu_view(qapp, "dot", c), monkeypatch).actions()]
    assert "show in Finder" in labels

    f = Cloud(7, "a", "a", 10 * MB, 2, 0, "dir")
    labels = [a.text() for a in
              _open_menu(_menu_view(qapp, "cloud", f), monkeypatch).actions()]
    assert "open in Finder" in labels
