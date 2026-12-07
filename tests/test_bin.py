"""Tests for the Duplitree bin rename (task 49): the migration of the
pre-rename ``.duplitree-quarantine`` folder, the undo of pre-rename
journals (old kind and old folder name), and the bin view's Restore
action.

All disk work happens under ``tmp_path``: the migration's
``volume_root`` is redirected to a fake volume, so an automated run never
touches a real drive.

Task 58 adds the Recycle Bin call construction (``IFileOperation``,
every COM object mocked so the real Recycle Bin is never touched), the
volume enumeration of ``all_volumes``, the already-migrated journal
lookup, and the bin view's Empty-bin / reload behaviour.  Task 58b adds
the migration's skip-a-clashing-run rule (no recursive merge), the
exact-component ``remap_bin_path``, the non-mutating bin listing and
dry-run undo, and the Recycle Bin preflight (paths the Recycle Bin cannot
take are refused before the shell call, because the shell would delete
them permanently).
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import shutil
import time

import pytest

from duplitree.execute import execute, restore_item, undo
from duplitree.execute.binview import bin_roots, list_bin_items
from duplitree.execute.migration import (all_volumes, migrate_bin_parent,
                                         migrate_volume, remap_bin_path,
                                         volume_root)
from duplitree.plan import Operation, Plan


@pytest.fixture()
def volume(tmp_path, monkeypatch):
    """``tmp_path`` as a fake volume root: every path on the drive it
    lives on reports the fake root as its volume, so a migration of
    "the volume" renames folders under ``tmp_path`` only."""
    real_root = volume_root
    drive = os.path.splitdrive(str(tmp_path))[0].lower()

    def fake_root(path: str) -> str:
        if os.path.splitdrive(os.path.abspath(path))[0].lower() == drive:
            return str(tmp_path)
        return real_root(path)

    monkeypatch.setattr("duplitree.execute.migration.volume_root", fake_root)
    return str(tmp_path)


def binned_file(volume: str, content: bytes) -> tuple[str, str, str]:
    """One real executor run that bins ``a.txt`` of a scan on the fake
    volume.  Returns (scan root, original path, journal path)."""
    root = os.path.join(volume, "scan")
    os.makedirs(root, exist_ok=True)
    src = os.path.join(root, "a.txt")
    with open(src, "wb") as fh:
        fh.write(content)
    bin_root = os.path.join(volume, ".duplitree-bin")
    plan = Plan()
    plan.add(Operation("remove", "a.txt", stage="manual", source="user",
                       status="accepted"))
    result = execute(root, plan, bin_root=bin_root, dry_run=False)
    assert result.done and not result.skipped, result.skipped
    return root, src, result.journal_path


def to_old_spelling(bin_root: str, journal: str) -> str:
    """Turn a fresh run into its pre-rename state: the bin folder carries
    the old name and the journal spells the old kind and the old folder
    name.  Returns the journal's old location."""
    old_root = bin_root[: -len(".duplitree-bin")] + ".duplitree-quarantine"
    os.rename(bin_root, old_root)
    old_journal = os.path.join(old_root, os.path.basename(os.path.dirname(journal)),
                               "journal.jsonl")
    lines = []
    with open(old_journal, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("kind") == "bin":
                record["kind"] = "quarantine"
            for key in ("src", "dst"):
                if isinstance(record.get(key), str):
                    record[key] = record[key].replace(".duplitree-bin",
                                                      ".duplitree-quarantine")
            lines.append(json.dumps(record))
    with open(old_journal, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return old_journal


# --------------------------------------------------------------------------- #
# the migration of the pre-rename folder                                       #
# --------------------------------------------------------------------------- #


def test_migrate_renames_the_old_bin_folder(volume):
    """With no new folder on the volume the old one is renamed as a whole."""
    old_run = os.path.join(volume, ".duplitree-quarantine", "run1")
    os.makedirs(old_run)
    with open(os.path.join(old_run, "a.txt"), "wb") as fh:
        fh.write(b"old")

    actions = migrate_volume(volume)

    assert not os.path.exists(os.path.join(volume, ".duplitree-quarantine"))
    new = os.path.join(volume, ".duplitree-bin", "run1", "a.txt")
    assert open(new, "rb").read() == b"old"
    assert any("renamed" in action for action in actions)

    # a second run on the same volume is a no-op
    assert migrate_volume(volume) == []


def test_migrate_keeps_a_clashing_run_in_the_old_folder(volume):
    """When both folders exist on the volume, a run whose name is already
    taken in the new folder is never merged into it (a same-named run may
    belong to a different journal): the run stays intact in the old
    folder, journal and payload together, and the old folder is kept with
    it.  A run whose name is free in the new folder moves over as a
    whole, and the actions are reported."""
    old_clash = os.path.join(volume, ".duplitree-quarantine", "run1")
    new_clash = os.path.join(volume, ".duplitree-bin", "run1")
    old_move = os.path.join(volume, ".duplitree-quarantine", "run2")
    os.makedirs(old_clash)
    os.makedirs(new_clash)
    os.makedirs(old_move)
    with open(os.path.join(old_clash, "a.txt"), "wb") as fh:
        fh.write(b"old")
    with open(os.path.join(new_clash, "a.txt"), "wb") as fh:
        fh.write(b"new")
    with open(os.path.join(old_move, "b.txt"), "wb") as fh:
        fh.write(b"bee")

    actions = migrate_volume(volume)

    # the clashing run: neither folder was touched or merged
    assert open(os.path.join(old_clash, "a.txt"), "rb").read() == b"old", \
        "the clashing run was kept intact in the old folder"
    assert open(os.path.join(new_clash, "a.txt"), "rb").read() == b"new", \
        "the new folder's run was not merged into"
    assert os.path.isdir(os.path.join(volume, ".duplitree-quarantine")), \
        "the old folder is kept with the run that could not be moved"
    # the non-clashing run moved over as a whole
    assert not os.path.exists(old_move)
    moved = os.path.join(volume, ".duplitree-bin", "run2")
    assert open(os.path.join(moved, "b.txt"), "rb").read() == b"bee"
    assert any("kept the run" in action for action in actions)
    assert any("kept with the runs" in action for action in actions)


# --------------------------------------------------------------------------- #
# old journals still undo                                                      #
# --------------------------------------------------------------------------- #


def test_an_old_spelling_journal_still_undoes(volume):
    """A journal written before the rename (the step kind spelled
    "quarantine", the destinations under the old folder name) still loads
    and undoes: undo migrates the volume first, remaps the recorded
    locations to the new name, and restores the item byte for byte."""
    _root, src, journal = binned_file(volume, b"the bytes that must come back")
    bin_root = os.path.join(volume, ".duplitree-bin")
    old_journal = to_old_spelling(bin_root, journal)
    assert not os.path.exists(src)

    result = undo(old_journal)

    assert not result.skipped, result.skipped
    assert result.done, "the old-spelling step was reversed"
    assert open(src, "rb").read() == b"the bytes that must come back"
    assert os.path.isdir(bin_root), "the migration renamed the folder back"
    assert not os.path.exists(os.path.join(volume, ".duplitree-quarantine"))
    assert not os.path.exists(os.path.join(
        bin_root, os.path.basename(os.path.dirname(old_journal)), "a.txt")), \
        "the item left the bin"


def test_restore_item_reads_an_old_spelling_journal(volume):
    """The bin view's restore path accepts a pre-rename journal, too."""
    _root, src, journal = binned_file(volume, b"restored through the item view")
    bin_root = os.path.join(volume, ".duplitree-bin")
    old_journal = to_old_spelling(bin_root, journal)

    result = restore_item(old_journal, src)

    assert not result.skipped, result.skipped
    assert result.done
    assert open(src, "rb").read() == b"restored through the item view"


def test_undo_and_restore_refuse_a_run_folder_that_became_a_redirect(
        volume, monkeypatch):
    """If the run folder becomes a link or junction after the journal was
    written, both it and its payloads resolve into one external tree, so
    the check that the binned item still sits in its run folder passes
    there: undo and restore_item must refuse before they read the journal
    or reverse a step, and the item stays in the bin.  Here the run
    folder is the redirect and the bin folder is not, so the guard's
    first check (the run folder itself) is the one that fires; the
    redirected bin folder is covered by
    :func:`test_undo_and_restore_refuse_a_bin_root_that_became_a_redirect`."""
    # import the module, not the package attribute of the same name
    # (execute.undo is shadowed by the `undo` function it re-exports)
    undo_module = importlib.import_module("duplitree.execute.undo")

    _root, src, journal = binned_file(volume, b"the item stays in the bin")
    assert not os.path.exists(src)
    run_dir = os.path.dirname(os.path.abspath(journal))
    monkeypatch.setattr(
        undo_module, "_is_redirect",
        lambda path: os.path.normcase(os.path.normpath(path))
        == os.path.normcase(os.path.normpath(run_dir)))

    result = undo(journal)
    assert result.done == []
    assert any("redirect" in reason for _op, reason in result.skipped)

    result = restore_item(journal, src)
    assert result.done == []
    assert any("redirect" in reason for _op, reason in result.skipped)

    assert not os.path.exists(src), \
        "the reversal never ran: the item was not moved out of the bin"
    assert os.path.isdir(os.path.join(volume, ".duplitree-bin"))


def test_undo_and_restore_refuse_a_bin_root_that_became_a_redirect(
        volume, monkeypatch):
    """The redirect guard checks the bin folder as well as the run folder
    (a junction on the bin root re-roots every run folder under it): with
    the bin folder redirected and the run folder plain, undo and
    restore_item must refuse through the guard's second check, and the
    item stays in the bin."""
    undo_module = importlib.import_module("duplitree.execute.undo")

    _root, src, journal = binned_file(volume, b"the item stays in the bin")
    assert not os.path.exists(src)
    bin_root = os.path.dirname(os.path.dirname(os.path.abspath(journal)))
    monkeypatch.setattr(
        undo_module, "_is_redirect",
        lambda path: os.path.normcase(os.path.normpath(path))
        == os.path.normcase(os.path.normpath(bin_root)))

    result = undo(journal)
    assert result.done == []
    assert any("redirect" in reason for _op, reason in result.skipped)

    result = restore_item(journal, src)
    assert result.done == []
    assert any("redirect" in reason for _op, reason in result.skipped)

    assert not os.path.exists(src), \
        "the reversal never ran: the item was not moved out of the bin"


@pytest.mark.skipif(os.name != "nt",
                    reason="UNC path forms are Windows-only")
def test_under_abs_matches_extended_unc_forms():
    """An extended-length UNC path (``\\\\?\\UNC\\server\\share``) is folded
    back to the plain ``\\\\server\\share`` before the containment test, so
    a path the scanner reports with the ``\\\\?\\`` prefix still counts as
    under the UNC folder the user scanned (and vice versa),
    case-insensitively; another share or host is never matched."""
    from duplitree.ui.cloud_dupes import _under_abs

    folder = "\\\\server\\share"
    # the extended-length prefix on the path, the plain form on the folder
    assert _under_abs("\\\\?\\UNC\\server\\share\\a.txt", folder)
    # the extended-length prefix on both sides
    assert _under_abs("\\\\?\\UNC\\server\\share\\a.txt",
                      "\\\\?\\UNC\\server\\share")
    # the comparison is case-insensitive, the extended prefix's UNC too
    assert _under_abs("\\\\?\\UNC\\SERVER\\SHARE\\a.txt", folder)
    assert _under_abs("\\\\?\\uNc\\server\\share\\a.txt", folder)
    assert _under_abs("\\\\?\\unc\\SERVER\\share\\a.txt", folder)
    # the plain form still matches, and the folder itself equals
    assert _under_abs("\\\\server\\share\\a.txt", folder)
    assert _under_abs("\\\\?\\UNC\\server\\share", folder)
    # another share on the same host, or another host, is not under it
    assert not _under_abs("\\\\server\\other\\a.txt", folder)
    assert not _under_abs("\\\\other\\share\\a.txt", folder)


# --------------------------------------------------------------------------- #
# the bin view                                                                 #
# --------------------------------------------------------------------------- #


def test_the_bin_view_restore_brings_the_bytes_back(volume, qapp):
    """The bin view lists a binned item (original path, size) and its
    Restore action brings the item back through the executor's undo path,
    byte for byte, and the bin no longer lists it."""
    from duplitree.ui.bin_dialog import BinDialog

    _root, src, _journal = binned_file(volume, b"restored byte for byte")
    bin_root = os.path.join(volume, ".duplitree-bin")
    items = list_bin_items(bin_root)
    assert len(items) == 1
    item = items[0]
    assert os.path.normcase(item.original) == os.path.normcase(src)
    assert item.size == 22

    dialog = BinDialog(bin_root=bin_root, items=[item])
    try:
        note, _roots = dialog._restore([item])
    finally:
        dialog.close()

    assert "restored 1 of 1" in note
    assert open(src, "rb").read() == b"restored byte for byte"
    assert list_bin_items(bin_root) == [], "the item left the bin"


def test_the_bin_view_lists_items_of_a_missing_bin(volume, qapp):
    """Without a bin folder the view is empty, and restoring nothing is a
    no-op with a matching note."""
    from duplitree.ui.bin_dialog import BinDialog

    bin_root = os.path.join(volume, ".duplitree-bin")
    assert list_bin_items(bin_root) == []

    dialog = BinDialog(bin_root=bin_root, items=[])
    try:
        note, roots = dialog._restore([])
    finally:
        dialog.close()

    assert note == "restored 0 of 0 item(s)"
    assert roots == set()


# --------------------------------------------------------------------------- #
# OS trash: IFileOperation flags and preflight (task 58b, C1)                 #
# --------------------------------------------------------------------------- #


@pytest.fixture()
def fake_com(monkeypatch):
    """The Recycle Bin call with every COM object mocked: no Recycle Bin,
    no COM apartment - only the flags and the items that really travel
    through the IFileOperation interface are recorded.  The
    ``SHQueryRecycleBinW`` state query answers "empty, available" by
    default; a test that needs another state patches its own fake."""
    import ctypes
    import pythoncom
    import win32com.shell.shell as winshell

    calls = {"flags": None, "items": [], "performed": 0, "aborted": False,
             "sinks": [], "unsunk": []}

    class FakeFileOp:
        def SetOperationFlags(self, flags):
            calls["flags"] = flags

        def DeleteItem(self, item, state):
            calls["items"].append(item)

        def Advise(self, sink):
            # the veto sink: recorded so a test can prove it was installed
            calls["sinks"].append(sink)
            return 1

        def Unadvise(self, cookie):
            calls["unsunk"].append(cookie)

        def PerformOperations(self):
            calls["performed"] += 1
            return None

        def GetAnyOperationsAborted(self):
            return calls["aborted"]

    class FakeDesktop:
        def ParseDisplayName(self, bind_ctx, url, path):
            return 0, f"pidl:{os.path.abspath(path)}", None

    monkeypatch.setattr(pythoncom, "CoInitialize", lambda: None)
    monkeypatch.setattr(pythoncom, "CoUninitialize", lambda: None)
    monkeypatch.setattr(
        pythoncom, "CoCreateInstance",
        lambda *args, **kwargs: FakeFileOp())
    monkeypatch.setattr(winshell, "SHGetDesktopFolder", FakeDesktop)
    monkeypatch.setattr(winshell, "SHCreateShellItem",
                        lambda a, b, pidl: f"item:{pidl}")

    def fake_query_recycle_bin(drive, state):
        # S_OK and an empty, available bin
        target = getattr(state, "_obj", None) or state
        target.i64NumItems = 0
        return 0

    monkeypatch.setattr(ctypes.windll.shell32, "SHQueryRecycleBinW",
                        fake_query_recycle_bin)
    return calls


@pytest.mark.skipif(os.name != "nt", reason="IFileOperation is Windows-only")
def test_trash_windows_requests_a_recycle_only_delete(fake_com, tmp_path):
    """The Recycle Bin call is built through IFileOperation with the
    recycle-only flags (FOFX_RECYCLEONDELETE plus FOF_ALLOWUNDO,
    FOF_SILENT, FOF_NOCONFIRMATION, FOF_NOERRORUI and FOFX_EARLYFAILURE)
    and one DeleteItem per path: with those flags the shell can never
    fall back to a permanent delete."""
    from duplitree import trash

    target = tmp_path / "victim.txt"
    target.write_bytes(b"binned through the Recycle Bin")
    trash.send_to_trash([str(target)])

    assert fake_com["flags"] == trash._recycle_flags()
    assert fake_com["flags"] & 0x00080000, "FOFX_RECYCLEONDELETE must be set"
    assert fake_com["flags"] & 0x00100000, "FOFX_EARLYFAILURE must be set"
    assert fake_com["flags"] & 0x00000040, "FOF_ALLOWUNDO must be set"
    assert fake_com["flags"] & 0x00000004, "FOF_SILENT must be set"
    assert fake_com["flags"] & 0x00000010, "FOF_NOCONFIRMATION must be set"
    assert fake_com["flags"] & 0x00000400, "FOF_NOERRORUI must be set"
    assert fake_com["items"] == [
        f"item:pidl:{os.path.abspath(str(target))}"], \
        "the path is handed to the operation through its PIDL"
    assert fake_com["performed"] == 1
    assert fake_com["sinks"], \
        "the progress sink is installed to veto a permanent delete"
    assert fake_com["unsunk"], "the sink is unsunk once the call is over"


@pytest.mark.skipif(os.name != "nt", reason="IFileOperation is Windows-only")
def test_trash_windows_reports_a_refused_path(monkeypatch, tmp_path):
    """A refusal of IFileOperation (PerformOperations raises, like a
    locked file) is reported through TrashError naming the path; the call
    is mocked, so the real Recycle Bin is never touched and the path
    stays where it is."""
    import ctypes
    import pythoncom
    import win32com.shell.shell as winshell

    from duplitree import trash

    class FakeFileOp:
        def SetOperationFlags(self, flags):
            pass

        def DeleteItem(self, item, state):
            pass

        def Advise(self, sink):
            return 1

        def Unadvise(self, cookie):
            pass

        def PerformOperations(self):
            raise OSError("the Recycle Bin said no")

    class FakeDesktop:
        def ParseDisplayName(self, bind_ctx, url, path):
            return 0, "pidl", None

    monkeypatch.setattr(pythoncom, "CoInitialize", lambda: None)
    monkeypatch.setattr(pythoncom, "CoUninitialize", lambda: None)
    monkeypatch.setattr(pythoncom, "CoCreateInstance",
                        lambda *args, **kwargs: FakeFileOp())
    monkeypatch.setattr(winshell, "SHGetDesktopFolder", FakeDesktop)
    monkeypatch.setattr(winshell, "SHCreateShellItem",
                        lambda a, b, pidl: "item")
    monkeypatch.setattr(ctypes.windll.shell32, "SHQueryRecycleBinW",
                        lambda drive, state: 0)

    target = tmp_path / "stuck.txt"
    target.write_bytes(b"the Recycle Bin refuses me")
    with pytest.raises(trash.TrashError) as excinfo:
        trash.send_to_trash([str(target)])
    assert target.name in str(excinfo.value)
    assert target.exists(), "a refusal never deletes the item"


@pytest.mark.skipif(os.name != "nt",
                    reason="the Recycle Bin preflight is Windows-only")
def test_trash_windows_preflight_refuses_what_the_recycle_bin_cannot_take(
        fake_com, monkeypatch, tmp_path):
    """Probed on a real Recycle Bin: paths at and above MAX_PATH are
    deleted permanently there despite FOFX_RECYCLEONDELETE, and so are
    paths on volume kinds without a Recycle Bin.  Both are refused before
    the shell call, which must not even be attempted."""
    import ctypes

    from duplitree import trash

    # a path at and above the Recycle Bin's MAX_PATH bookkeeping limit
    long_path = os.path.join(str(tmp_path / "victim"), "x" * 250)
    with pytest.raises(trash.TrashError, match="too long"):
        trash.send_to_trash([long_path])

    # a volume kind that has no Recycle Bin (4 = a remote share)
    monkeypatch.setattr(ctypes.windll.kernel32, "GetDriveTypeW",
                        lambda drive: 4)
    short = str(tmp_path / "on_a_share.txt")
    (tmp_path / "on_a_share.txt").write_bytes(b"b")
    with pytest.raises(trash.TrashError, match="no Recycle Bin"):
        trash.send_to_trash([short])

    assert fake_com["flags"] is None, "the shell call was never attempted"
    assert fake_com["performed"] == 0


@pytest.mark.skipif(os.name != "nt", reason="IFileOperation is Windows-only")
def test_trash_windows_reports_an_aborted_operation(fake_com, tmp_path):
    """PerformOperations can report success while the shell aborted one
    of the items (it could not recycle it): the veto is read back through
    GetAnyOperationsAborted and raised as TrashError, so the app never
    claims an item is in the Recycle Bin when the shell refused it."""
    from duplitree import trash

    target = tmp_path / "stuck_in_the_bin.txt"
    target.write_bytes(b"the shell could not recycle me")
    fake_com["aborted"] = True
    with pytest.raises(trash.TrashError, match="aborted"):
        trash.send_to_trash([str(target)])
    assert fake_com["performed"] == 1
    assert target.exists(), "an aborted operation never deletes the item"


@pytest.mark.skipif(os.name != "nt",
                    reason="the Recycle Bin preflight is Windows-only")
def test_trash_windows_preflight_counts_utf16_code_units(fake_com, tmp_path):
    """The Recycle Bin's MAX_PATH bookkeeping limit is counted in UTF-16
    code units, as Windows counts them: a supplementary character (an
    emoji) is one Python character but two code units, so a path below
    the limit in characters can still reach it in code units - it is
    refused in the preflight, like the pure-character case."""
    from duplitree import trash

    prefix = os.path.abspath(os.path.join(str(tmp_path), "victim"))
    base = len(prefix) + len(os.sep)
    if base + 59 >= 259:
        pytest.skip("the tmp_path prefix is too long to build the case")
    plain = 259 - base - 59
    path = os.path.join(prefix, "x" * plain + "\U0001F600" * 59)
    absolute = os.path.abspath(path)
    assert len(absolute) < 260, "the path fits in the character count"
    assert len(absolute.encode("utf-16-le")) // 2 >= 260, \
        "but not in the UTF-16 code units the shell counts"
    with pytest.raises(trash.TrashError, match="too long"):
        trash.send_to_trash([path])
    assert fake_com["flags"] is None, "the shell call was never attempted"
    assert fake_com["performed"] == 0


@pytest.mark.skipif(os.name != "nt",
                    reason="the Recycle Bin preflight is Windows-only")
def test_trash_windows_preflight_checks_the_bin_state_per_volume(
        fake_com, monkeypatch, tmp_path):
    """The preflight asks ``SHQueryRecycleBinW`` for the volume's bin
    once per volume root before the shell call.  The query's result is
    the HRESULT: a successful query (zero) only leaves the item count in
    ``i64NumItems`` - a count, not a state code - so a healthy, non-empty
    bin passes and the shell call goes ahead; a non-zero result (the
    volume's bin is unavailable) is refused and the Recycle Bin is never
    called."""
    import ctypes

    from duplitree import trash

    (tmp_path / "a.txt").write_bytes(b"b")
    (tmp_path / "b.txt").write_bytes(b"b")

    queries: list[str] = []

    class BinState:
        hr = 0           # S_OK
        num_items = 0    # the bin's item count

    def fake_query(drive, state):
        queries.append(drive)
        target = getattr(state, "_obj", None) or state
        target.i64NumItems = BinState.num_items
        return BinState.hr

    monkeypatch.setattr(ctypes.windll.shell32, "SHQueryRecycleBinW",
                        fake_query)

    # a healthy bin that already holds items: the count is not a state
    # code, so the preflight passes; one query per volume root and the
    # shell call goes ahead
    BinState.num_items = 42
    trash.send_to_trash([str(tmp_path / "a.txt"), str(tmp_path / "b.txt")])
    assert len(queries) == 1, "one query per volume root"
    assert fake_com["flags"] == trash._recycle_flags()
    assert fake_com["performed"] == 1

    # a failed query (non-zero HRESULT) refuses: the bin is unavailable
    BinState.hr = -2147024883  # E_FAIL
    with pytest.raises(trash.TrashError, match="unavailable"):
        trash.send_to_trash([str(tmp_path / "a.txt")])

    assert fake_com["performed"] == 1, \
        "a refusing preflight never starts the shell call"
    assert (tmp_path / "a.txt").exists()


@pytest.mark.skipif(os.name != "nt",
                    reason="the IFileOperation sink is Windows-only")
def test_recycle_sink_answers_the_com_gateway_and_vetoes_a_permanent_delete(
        tmp_path):
    """The veto sink, wrapped through the real ``win32com.server``
    gateway, answers all 16 ``IFileOperationProgressSink`` methods:
    rename, move, copy and new-item operations drive the item callbacks
    through the shell's own vtable (the path production takes), the
    timer/rename and the allowed-delete calls go through the dispatch
    gateway of the same wrapped sink, and a delete the Recycle Bin
    cannot take is vetoed with ``E_ABORT`` - not ``E_FAIL`` (the shell
    would then just skip the item) and not silence (the shell would
    delete permanently).  Everything happens under ``tmp_path``: the
    vetoed delete changes nothing."""
    import pywintypes
    import pythoncom
    import win32com.server.util as comutil
    import win32com.shell.shell as winshell

    from duplitree import trash

    E_ABORT = -2147467260
    E_FAIL = -2147467259
    TSF_DELETE_RECYCLE_IF_POSSIBLE = 0x0080
    FOFX_DELETE_PERMANENTLY = 0x00040000
    SILENT_FLAGS = 0x00000004 | 0x00000010 | 0x00000400

    def item_for(path: str):
        desktop = winshell.SHGetDesktopFolder()
        _flags, pidl, _state = desktop.ParseDisplayName(None, None, path)
        return winshell.SHCreateShellItem(None, None, pidl)

    pythoncom.CoInitialize()
    try:
        sink = comutil.wrap(trash._RecycleSink())

        def run_op(build, flags=SILENT_FLAGS):
            fop = pythoncom.CoCreateInstance(
                winshell.CLSID_FileOperation, None, 1,
                pywintypes.IID(str(winshell.IID_IFileOperation)))
            fop.SetOperationFlags(flags)
            cookie = fop.Advise(sink)
            try:
                build(fop)
                fop.PerformOperations()
                assert not fop.GetAnyOperationsAborted(), \
                    "the allowed operation was aborted"
            finally:
                fop.Unadvise(cookie)

        src = tmp_path / "src"
        dst = tmp_path / "dst"
        src.mkdir()
        dst.mkdir()
        (src / "one.txt").write_bytes(b"move me")
        (src / "two.txt").write_bytes(b"copy me")

        # one item per operation: the shell drives the sink's vtable
        # for each of them (StartOperations, UpdateProgress, ResetTimer,
        # the pre/post item callbacks and FinishOperations)
        run_op(lambda fop: fop.MoveItem(
            item_for(str(src / "one.txt")), item_for(str(src)),
            "renamed.txt"))                              # a rename
        run_op(lambda fop: fop.MoveItem(
            item_for(str(src / "renamed.txt")),
            item_for(str(dst)), None))                   # a move
        run_op(lambda fop: fop.CopyItem(
            item_for(str(src / "two.txt")), item_for(str(dst)),
            "copy.txt"))                                 # a copy
        run_op(lambda fop: fop.NewItem(
            item_for(str(dst)), 0, "new.txt"))           # a new file
        assert (dst / "renamed.txt").exists()
        assert (dst / "copy.txt").exists()
        assert (dst / "new.txt").exists()

        # the calls a plain operation never fires (the timers, the
        # rename callbacks, the allowed delete) go through the dispatch
        # gateway of the same wrapped sink
        for name, args in (
            ("StartOperations", ()),
            ("UpdateProgress", (1, 0)),
            ("ResetTimer", ()),
            ("PauseTimer", ()),
            ("ResumeTimer", ()),
            ("PreRenameItem", (0, None, "renamed.txt")),
            ("PostRenameItem", (0, None, "renamed.txt", 0, None)),
            ("PreDeleteItem", (TSF_DELETE_RECYCLE_IF_POSSIBLE, None)),
            ("PostDeleteItem",
             (TSF_DELETE_RECYCLE_IF_POSSIBLE, None, 0, None)),
            ("FinishOperations", (0,)),
        ):
            dispid = sink.GetIDsOfNames(name)
            sink.Invoke(dispid, 0, 1, len(args), *args)
        # every method of the interface resolves through the gateway
        for name in trash._RecycleSink._public_methods_:
            sink.GetIDsOfNames(name)

        # a permanent delete the sink must veto: the flags reach
        # PreDeleteItem without TSF_DELETE_RECYCLE_IF_POSSIBLE, so the
        # operation aborts and the item stays where it is
        victim = tmp_path / "victim.txt"
        victim.write_bytes(b"keep me")
        fop = pythoncom.CoCreateInstance(
            winshell.CLSID_FileOperation, None, 1,
            pywintypes.IID(str(winshell.IID_IFileOperation)))
        fop.SetOperationFlags(SILENT_FLAGS | FOFX_DELETE_PERMANENTLY)
        cookie = fop.Advise(sink)
        try:
            fop.DeleteItem(item_for(str(victim)), None)
            with pytest.raises(pywintypes.com_error) as excinfo:
                fop.PerformOperations()
            assert excinfo.value.hresult == E_ABORT, \
                "a veto is E_ABORT, so the shell aborts the operation"
            assert excinfo.value.hresult != E_FAIL, \
                "E_FAIL would let the shell skip the item and go on"
        finally:
            fop.Unadvise(cookie)
        assert victim.exists(), "the vetoed delete never touches the item"
    finally:
        pythoncom.CoUninitialize()


def test_trash_fallback_uses_send2trash(monkeypatch, tmp_path):
    """On a platform without a native trash bridge, the item is handed to
    send2trash.send2trash (there is no send2trash.delete)."""
    import sys
    import types

    from duplitree import trash

    calls = []
    fake = types.SimpleNamespace(send2trash=lambda paths: calls.extend(paths))
    monkeypatch.setitem(sys.modules, "send2trash", fake)
    monkeypatch.setattr(trash.os, "name", "posix")
    monkeypatch.setattr(trash.sys, "platform", "linux")

    target = tmp_path / "gone_to_the_trash.txt"
    target.write_bytes(b"still restorable in the trash")
    trash.send_to_trash([str(target)])

    assert calls == [str(target)]


def test_trash_fallback_wraps_a_refusal(monkeypatch, tmp_path):
    """A send2trash refusal (an OSError) is reported through TrashError
    naming the path, so the caller reports the one path that did not
    reach the trash instead of crashing the worker."""
    import sys
    import types

    from duplitree import trash

    def fake_send2trash(paths):
        raise OSError("the trash refused the file")

    monkeypatch.setitem(sys.modules, "send2trash",
                        types.SimpleNamespace(send2trash=fake_send2trash))
    monkeypatch.setattr(trash.os, "name", "posix")
    monkeypatch.setattr(trash.sys, "platform", "linux")

    target = tmp_path / "refused.txt"
    target.write_bytes(b"b")
    with pytest.raises(trash.TrashError) as excinfo:
        trash.send_to_trash([str(target)])
    assert target.name in str(excinfo.value)
    assert target.exists(), "a refusal never deletes the item"


# --------------------------------------------------------------------------- #
# volume enumeration (task 58, C2 / M1)                                        #
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(os.name != "nt", reason="drive APIs are Windows-only")
def test_all_volumes_lists_every_fixed_drive(monkeypatch):
    """GetLogicalDriveStringsW is handed the character count (not the byte
    size of the buffer), a too-small buffer is grown and re-queried, and
    the NUL-separated result is read in full (buffer[:n] - never
    buffer.value, which stops at the first drive)."""
    import ctypes

    from duplitree.execute import migration

    def fake_drive_strings(count, buffer):
        text = "C:\\\0D:\\\0E:\\\0\0"
        if count == 260:
            return 261  # the buffer is "too small": force the grow-and-retry
        data = text.encode("utf-16-le")
        if len(data) > count * 2:
            return 0
        ctypes.memmove(buffer, data, len(data))
        return len(text)

    monkeypatch.setattr(ctypes.windll.kernel32, "GetLogicalDriveStringsW",
                        fake_drive_strings)
    # C: and D: are fixed disks, E: is something else (never migrated)
    monkeypatch.setattr(ctypes.windll.kernel32, "GetDriveTypeW",
                        lambda drive: 3 if drive in ("C:\\", "D:\\") else 5)

    assert migration.all_volumes() == ["C:\\", "D:\\"]


def test_volume_root_of_a_forward_slash_unc_path():
    """A UNC share spelled with forward slashes still resolves to its
    share, and the backslash spelling keeps working."""
    assert volume_root("//server/share/sub/file") == "\\\\server\\share"
    assert volume_root("\\\\server\\share\\sub") == "\\\\server\\share"
    assert volume_root("//server") == "//server"  # not a share: left as is


def test_migrate_volume_logs_each_action_once_without_a_log(volume, caplog):
    """With no log callback the module logger is the only sink: one action
    is logged once (log=None used to send it twice)."""
    os.makedirs(os.path.join(volume, ".duplitree-quarantine", "run1"))
    with caplog.at_level(logging.INFO, logger="duplitree.execute.migration"):
        actions = migrate_volume(volume)
    logged = [r.getMessage() for r in caplog.records
              if r.getMessage().startswith("bin migration:")]
    assert len(actions) == 1
    assert logged == ["bin migration: " + actions[0]]


# --------------------------------------------------------------------------- #
# bin roots and already-migrated journals (task 58, I7)                        #
# --------------------------------------------------------------------------- #


def test_bin_roots_keeps_a_named_bin_folder(tmp_path):
    """A path that already is a bin folder (the in-tree bin of a
    non-volume-root scan) is listed as is; it is not stripped to the
    volume's bin, and a plain path still resolves to that one."""
    nested = tmp_path / "scan" / ".duplitree-bin"
    nested.mkdir(parents=True)

    roots = bin_roots(str(nested))

    assert roots == [str(nested)]
    other = bin_roots(str(tmp_path / "scan"))
    assert len(other) == 1
    assert os.path.basename(other[0]) == ".duplitree-bin"


def test_undo_and_restore_work_after_the_volume_was_already_migrated(volume):
    """A journal path in the old spelling must still be accepted when the
    volume was already migrated (e.g. at start-up): the remap to the new
    spelling happens before the existence check, so neither the old path
    (gone) nor the missing old folder blocks the undo or the item
    restore.  The volume migration itself is the real (no-op on an
    already migrated volume) code path."""
    _root, src_a, journal_a = binned_file(volume, b"one")
    old_journal_a = to_old_spelling(os.path.join(volume, ".duplitree-bin"),
                                    journal_a)
    # the start-up migration already ran: the folder is back under the new
    # name and the old-spelling path no longer exists
    os.rename(os.path.join(volume, ".duplitree-quarantine"),
              os.path.join(volume, ".duplitree-bin"))
    assert not os.path.exists(old_journal_a)

    result = undo(old_journal_a)
    assert not result.skipped, result.skipped
    assert result.done
    assert open(src_a, "rb").read() == b"one"

    _root_b, src_b, journal_b = binned_file(volume, b"two")
    old_journal_b = to_old_spelling(os.path.join(volume, ".duplitree-bin"),
                                    journal_b)
    os.rename(os.path.join(volume, ".duplitree-quarantine"),
              os.path.join(volume, ".duplitree-bin"))
    assert not os.path.exists(old_journal_b)

    result = restore_item(old_journal_b, src_b)
    assert not result.skipped, result.skipped
    assert result.done
    assert open(src_b, "rb").read() == b"two"


# --------------------------------------------------------------------------- #
# the bin view: emptying and the background reload (task 58, I4 / I5)         #
# --------------------------------------------------------------------------- #


def make_bin_item(volume: str, run_id: str, name: str,
                  original: str, size: int):
    """One binned item the dialog can list and empty: a run folder whose
    journal names the item (so the background reload reports it again)
    plus the item itself (no executor run is needed for the dialog-level
    behaviour)."""
    from duplitree.execute.binview import BinItem

    run_dir = os.path.join(volume, ".duplitree-bin", run_id)
    os.makedirs(run_dir, exist_ok=True)
    item_path = os.path.join(run_dir, name)
    with open(item_path, "wb") as fh:
        fh.write(b"x" * size)
    record = {"record": "step", "op_id": f"{run_id}-op", "kind": "bin",
              "phase": "before", "src": original, "dst": item_path}
    with open(os.path.join(run_dir, "journal.jsonl"), "w",
              encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return BinItem(original=original, path=item_path,
                   journal=os.path.join(run_dir, "journal.jsonl"),
                   size=size, mtime=time.time())


def pump_dialog(dialog, qapp) -> None:
    """Spin the event loop until the dialog's worker threads (the action,
    then the reload they trigger) have all delivered and stopped."""
    deadline = time.time() + 10.0
    while time.time() < deadline:
        qapp.processEvents()
        if dialog._thread is None and not dialog._busy:
            return
        time.sleep(0.01)
    raise AssertionError("the dialog's worker threads never finished")


def test_emptying_the_last_item_clears_the_table(volume, qapp, monkeypatch):
    """Emptying the bin moves the run folders to the (mocked) OS trash and
    the background reload clears the table to zero rows - the old
    `if items:` guard kept stale rows after the bin ran empty."""
    from PySide6.QtWidgets import QMessageBox

    from duplitree import trash
    from duplitree.ui.bin_dialog import BinDialog

    item = make_bin_item(volume, "run1", "a.txt", "scan/a.txt", 10)
    bin_root = os.path.join(volume, ".duplitree-bin")

    def fake_trash(paths):
        # the OS trash effect, simulated: the folders leave the volume
        for path in paths:
            shutil.rmtree(path)

    monkeypatch.setattr(trash, "send_to_trash", fake_trash)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)

    dialog = BinDialog(bin_root=bin_root, items=[item])
    try:
        assert dialog._table.rowCount() == 1
        dialog._empty_selected()
        pump_dialog(dialog, qapp)
    finally:
        dialog.close()

    assert dialog._table.rowCount() == 0, "no stale rows survive the reload"
    assert dialog._items == []
    assert "moved 1 run folder" in dialog._status.text(), \
        "the action note stays visible after the reload"
    assert not os.path.exists(os.path.join(bin_root, "run1"))


def test_empty_selected_confirms_exactly_what_goes_to_trash(volume, qapp,
                                                            monkeypatch):
    """With one of two run folders selected, the confirmation names that
    one item and the size of the whole run folder the trash receives
    (the item's bytes plus the journal - the trash moves the folder, not
    just the listed items), and the trash receives exactly that run
    folder - never the whole volume's bin (the old code confirmed 1 item
    and trashed every run folder of the volume)."""
    from PySide6.QtWidgets import QMessageBox

    from duplitree import trash
    from duplitree.ui.bin_dialog import BinDialog

    a = make_bin_item(volume, "run1", "a.txt", "scan/a.txt", 100)
    b = make_bin_item(volume, "run2", "b.txt", "scan/b.txt", 200)
    bin_root = os.path.join(volume, ".duplitree-bin")
    sent = []
    asked = []

    def fake_trash(paths):
        sent.extend(paths)
        # the OS trash effect, simulated: the folders leave the volume
        for path in paths:
            shutil.rmtree(path)

    monkeypatch.setattr(trash, "send_to_trash", fake_trash)

    def question(parent, title, text, buttons=QMessageBox.Yes | QMessageBox.No):
        asked.append(text)
        return QMessageBox.Yes

    monkeypatch.setattr(QMessageBox, "question", question)

    # the trash receives the whole run folder: measure it before the
    # action empties it
    run1 = os.path.join(bin_root, "run1")
    expected = 100 + os.path.getsize(os.path.join(run1, "journal.jsonl"))

    dialog = BinDialog(bin_root=bin_root, items=[a, b])
    try:
        dialog._table.selectRow(0)
        dialog._empty_selected()
        pump_dialog(dialog, qapp)
    finally:
        dialog.close()

    assert len(asked) == 1
    assert "1 item" in asked[0] and f"{expected} B" in asked[0], \
        "the confirmed size is the walk of the run folder that is trashed"
    assert len(sent) == 1 and os.path.basename(sent[0]) == "run1"
    assert dialog._table.rowCount() == 1, "the other run folder is untouched"
    assert [i.path for i in dialog._items] == [b.path]
    assert os.path.isdir(os.path.join(bin_root, "run2"))


# --------------------------------------------------------------------------- #
# the remap of old paths (task 58b, I5)                                        #
# --------------------------------------------------------------------------- #


def test_remap_rewrites_only_the_folder_component(volume):
    """remap_bin_path rewrites only a whole path component equal to the
    old bin folder name: a file whose *name* merely contains the old
    name is never touched, and the component spelling is swapped only
    while the item no longer sits at the old one."""
    run = os.path.join(volume, ".duplitree-bin", "run1")
    os.makedirs(run)
    with open(os.path.join(run, "a.txt"), "wb") as fh:
        fh.write(b"the binned file")

    old_file = os.path.join(volume, ".duplitree-quarantine", "run1", "a.txt")
    new_file = os.path.join(volume, ".duplitree-bin", "run1", "a.txt")
    assert remap_bin_path(old_file) == new_file, \
        "the component spelling remaps once the item sits under the new name"

    # a file name that contains the old name as a substring is left alone
    decoy = os.path.join(run, ".duplitree-quarantine.txt")
    with open(decoy, "wb") as fh:
        fh.write(b"just a file name")
    assert remap_bin_path(decoy) == decoy, \
        "a substring inside a file name is not the old bin folder"

    # while the item still sits at the old spelling (the volume was not
    # migrated yet) that spelling is kept
    old_only = os.path.join(volume, ".duplitree-quarantine", "run2")
    os.makedirs(old_only)
    with open(os.path.join(old_only, "a.txt"), "wb") as fh:
        fh.write(b"still in the old folder")
    old_path = os.path.join(old_only, "a.txt")
    assert remap_bin_path(old_path) == old_path, \
        "an unmigrated item keeps its old spelling"


# --------------------------------------------------------------------------- #
# the remap gating of the undo (task 58c, I5/C4)                              #
# --------------------------------------------------------------------------- #


def _rec(op_id, kind, src, dst, phase, status):
    """One synthetic journal record in the format of duplitree.execute."""
    return {"record": "step", "op_id": op_id, "kind": kind, "src": src,
            "dst": dst, "phase": phase, "status": status}


def _write_journal(run_dir: str, records) -> str:
    """One synthetic run journal; the run folder is created if missing."""
    os.makedirs(run_dir, exist_ok=True)
    journal = os.path.join(run_dir, "journal.jsonl")
    with open(journal, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record) + "\n")
    return journal


def test_undo_never_remaps_the_destination_of_a_non_bin_step(volume):
    """The read-time remap of pre-rename spellings applies to the
    destination of a bin step only: a move whose destination contains
    the old bin folder name is never remapped - remapping it would move
    back an unrelated file that merely sits at the new spelling of the
    recorded path, while the binned payload of the same journal still
    remaps and restores as before."""
    bin_root = os.path.join(volume, ".duplitree-bin")
    run_dir = os.path.join(bin_root, "run1")
    os.makedirs(os.path.join(volume, "scan"))
    os.makedirs(os.path.join(volume, "scan2"))
    os.makedirs(os.path.join(bin_root, "data"))
    os.makedirs(run_dir)
    # the migrated volume: the binned payload sits under the new spelling,
    # the old spelling is gone; an unrelated file sits at the new spelling
    # of the move's recorded destination
    with open(os.path.join(run_dir, "a.txt"), "wb") as fh:
        fh.write(b"the binned payload")
    decoy = os.path.join(bin_root, "data", "moved.txt")
    with open(decoy, "wb") as fh:
        fh.write(b"an unrelated file at the new spelling")
    journal = _write_journal(run_dir, [
        _rec("op1", "bin", os.path.join(volume, "scan", "a.txt"),
             os.path.join(volume, ".duplitree-quarantine", "run1", "a.txt"),
             "before", "running"),
        _rec("op2", "move", os.path.join(volume, "scan2", "old.txt"),
             os.path.join(volume, ".duplitree-quarantine", "data",
                          "moved.txt"),
             "before", "running"),
    ])

    result = undo(journal)

    assert "op1" in result.done, \
        f"the binned payload of the migrated run restores: {result.skipped}"
    assert open(os.path.join(volume, "scan", "a.txt"), "rb").read() \
        == b"the binned payload"
    assert any(op == "op2" for op, _reason in result.skipped), \
        "the move is reported skipped, not reversed"
    assert open(decoy, "rb").read() \
        == b"an unrelated file at the new spelling", \
        "the move's destination is never remapped to the new spelling"
    assert not os.path.exists(os.path.join(volume, "scan2", "old.txt")), \
        "nothing is moved back for the unremapped move"


def test_undo_of_a_kept_run_never_remaps_into_the_colliding_bin(volume):
    """When the migration kept a run in the pre-rename folder (its name
    is taken in the new folder), the run never moved: undoing its journal
    must not remap the payload to the new spelling, where its namesake in
    the colliding new folder is a different item - the step is skipped,
    and the new folder's payload stays where it is."""
    bin_root = os.path.join(volume, ".duplitree-bin")
    old_root = os.path.join(volume, ".duplitree-quarantine")
    new_run = os.path.join(bin_root, "run1")
    kept_run = os.path.join(old_root, "run1")
    os.makedirs(os.path.join(volume, "scan"))
    os.makedirs(new_run)
    os.makedirs(kept_run)
    # the new folder's same-named run: a different payload
    with open(os.path.join(new_run, "a.txt"), "wb") as fh:
        fh.write(b"the new folder's payload")
    # the kept run: its payload is gone (restored once, or lost), the
    # journal still spells the old folder name
    journal = _write_journal(kept_run, [
        _rec("op1", "quarantine", os.path.join(volume, "scan", "a.txt"),
             os.path.join(old_root, "run1", "a.txt"),
             "before", "running"),
    ])

    result = undo(journal)

    assert any(op == "op1" for op, _reason in result.skipped), \
        f"the lost payload of the kept run is skipped, not remapped: " \
        f"{result.done}"
    assert open(os.path.join(new_run, "a.txt"), "rb").read() \
        == b"the new folder's payload", \
        "the colliding namesake in the new folder is never moved"
    assert not os.path.exists(os.path.join(volume, "scan", "a.txt")), \
        "nothing is restored from a payload that is no longer in the run"


def test_containment_of_a_volume_root_scan_accepts_its_children():
    """A scan root that is a volume root (``C:\\`` on Windows, ``/`` on
    POSIX) stays a prefix of its direct children: the containment test
    appends a separator only to roots that lack one, so a volume-root
    scan accepts everything below it (and still nothing beside it)."""
    from duplitree.ui.cloud_dupes import _under_abs

    root = "C:\\" if os.name == "nt" else os.sep
    child = os.path.join(root, "folder")
    assert _under_abs(child, root), "a volume root accepts its children"
    assert _under_abs(os.path.join(child, "deep.txt"), root)
    assert _under_abs(root, root), "the root contains itself"
    sibling = os.path.join(root, "other")
    assert not _under_abs(sibling, child), "a sibling folder is outside"
    assert not _under_abs(child + "x", child), \
        "a name that only shares a folder's prefix is outside"
    if os.name == "nt":
        assert _under_abs("c:\\FOLDER\\x.txt", "C:\\"), \
            "the comparison is case-insensitive on Windows"
        assert not _under_abs("D:\\folder", "C:\\"), \
            "another drive's tree is outside"


# --------------------------------------------------------------------------- #
# the migration beside the actual bin (task 58b, I4)                          #
# --------------------------------------------------------------------------- #


def test_migrate_bin_parent_renames_the_sibling_of_a_subfolder_bin(volume):
    """A legacy bin folder beside a subfolder scan's bin (not at the
    volume root) is migrated beside it: the old sibling of the scan
    folder is renamed to the bin's new name in the same place.  A path
    that is not inside any bin folder falls back to the volume root."""
    scan = os.path.join(volume, "scan")
    os.makedirs(scan)
    bin_root = os.path.join(scan, ".duplitree-bin")
    old_run = os.path.join(scan, ".duplitree-quarantine", "run1")
    os.makedirs(old_run)
    with open(os.path.join(old_run, "a.txt"), "wb") as fh:
        fh.write(b"old")

    actions = migrate_bin_parent(os.path.join(bin_root, "runX",
                                              "journal.jsonl"))

    moved = os.path.join(bin_root, "run1", "a.txt")
    assert open(moved, "rb").read() == b"old", \
        "the run moved into the subfolder's own bin"
    assert not os.path.exists(os.path.join(scan, ".duplitree-quarantine"))
    assert any("renamed" in action for action in actions)

    # a path outside any bin folder falls back to the volume root
    old2 = os.path.join(volume, ".duplitree-quarantine", "run9")
    os.makedirs(old2)
    migrate_bin_parent(os.path.join(volume, "plain.txt"))
    assert os.path.isdir(os.path.join(volume, ".duplitree-bin", "run9"))


# --------------------------------------------------------------------------- #
# read-only journal reads (task 58b, I7)                                       #
# --------------------------------------------------------------------------- #


def test_list_bin_items_and_dry_undo_leave_a_truncated_journal_untouched(
        volume):
    """The bin listing and the dry-run undo are read-only: a truncated
    journal tail (the last line missing its newline) is reported and
    read but never repaired - only a mutating read (a real undo or an
    item restore) re-terminates the tail so a later writer can continue
    it."""
    _root, src, journal = binned_file(volume, b"the tail without its newline")
    with open(journal, "rb") as fh:
        whole = fh.read()
    assert whole.endswith(b"\n")
    truncated = whole[:-1]
    with open(journal, "wb") as fh:
        fh.write(truncated)

    items = list_bin_items(os.path.join(volume, ".duplitree-bin"))
    assert len(items) == 1
    assert open(journal, "rb").read() == truncated, \
        "the listing never repairs the tail"

    result = undo(journal, dry_run=True)
    assert result.done, "a dry run reports what a real undo would reverse"
    assert open(journal, "rb").read() == truncated, \
        "a dry run never repairs the tail"

    result = restore_item(journal, src)
    assert result.done, result.skipped
    assert open(journal, "rb").read() == whole, \
        "a mutating read repairs the tail"
    assert open(src, "rb").read() == b"the tail without its newline"


# --------------------------------------------------------------------------- #
# the bin view: emptying by the journal's run (task 58b, C3 / I2)              #
# --------------------------------------------------------------------------- #


def test_emptying_counts_all_items_of_the_journal_run(volume, qapp,
                                                      monkeypatch):
    """Empty groups by the run folder that holds the item's *journal* -
    not by the item's own location: with only a nested payload
    (``run1/sub/b.txt``) selected, the confirmation still counts every
    item whose journal sits in that run, and the trash receives exactly
    that one run folder."""
    from PySide6.QtWidgets import QMessageBox

    from duplitree import trash
    from duplitree.execute.binview import BinItem
    from duplitree.ui.bin_dialog import BinDialog

    run_dir = os.path.join(volume, ".duplitree-bin", "run1")
    os.makedirs(os.path.join(run_dir, "sub"), exist_ok=True)
    flat = os.path.join(run_dir, "a.txt")
    nested = os.path.join(run_dir, "sub", "b.txt")
    with open(flat, "wb") as fh:
        fh.write(b"x" * 100)
    with open(nested, "wb") as fh:
        fh.write(b"x" * 40)
    journal = os.path.join(run_dir, "journal.jsonl")
    with open(journal, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"record": "step", "op_id": "run1-op",
                             "kind": "bin", "phase": "before",
                             "src": "scan/a.txt", "dst": flat}) + "\n")
        fh.write(json.dumps({"record": "step", "op_id": "run1-op",
                             "kind": "bin", "phase": "before",
                             "src": "scan/sub/b.txt", "dst": nested}) + "\n")
    items = [
        BinItem(original="scan/a.txt", path=flat, journal=journal,
                size=100, mtime=time.time()),
        BinItem(original="scan/sub/b.txt", path=nested, journal=journal,
                size=40, mtime=time.time()),
    ]
    bin_root = os.path.join(volume, ".duplitree-bin")
    sent = []
    asked = []

    def fake_trash(paths):
        sent.extend(paths)
        for path in paths:
            shutil.rmtree(path)

    def question(parent, title, text, buttons=QMessageBox.Yes | QMessageBox.No):
        asked.append(text)
        return QMessageBox.Yes

    monkeypatch.setattr(trash, "send_to_trash", fake_trash)
    monkeypatch.setattr(QMessageBox, "question", question)

    # the trash receives the whole run folder: measure it before the
    # action empties it
    expected = 140 + os.path.getsize(journal)

    dialog = BinDialog(bin_root=bin_root, items=items)
    try:
        dialog._table.selectRow(1)      # only the nested payload is picked
        dialog._empty_selected()
        pump_dialog(dialog, qapp)
    finally:
        dialog.close()

    assert len(asked) == 1
    assert "2 items" in asked[0] and f"{expected} B" in asked[0], \
        ("the confirmation counts every item of the run (plus the journal "
         "of the run folder the trash receives)")
    assert len(sent) == 1 and os.path.basename(sent[0]) == "run1"
    assert dialog._table.rowCount() == 0


def test_empty_refuses_an_item_whose_journal_is_outside_the_shown_bins(
        volume, qapp, monkeypatch):
    """An item whose journal sits outside the bin folders the dialog
    shows is never emptyable: its run folder is not one of the shown
    bins, so no trash run starts and the item is not touched."""
    from PySide6.QtWidgets import QMessageBox

    from duplitree import trash
    from duplitree.execute.binview import BinItem
    from duplitree.ui.bin_dialog import BinDialog

    outside = os.path.join(volume, "elsewhere", "run2")
    os.makedirs(outside)
    item_path = os.path.join(outside, "c.txt")
    with open(item_path, "wb") as fh:
        fh.write(b"x" * 10)
    journal = os.path.join(outside, "journal.jsonl")
    with open(journal, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"record": "step", "op_id": "run2-op",
                             "kind": "bin", "phase": "before",
                             "src": "scan/c.txt", "dst": item_path}) + "\n")
    item = BinItem(original="scan/c.txt", path=item_path, journal=journal,
                   size=10, mtime=time.time())
    bin_root = os.path.join(volume, ".duplitree-bin")
    sent = []
    monkeypatch.setattr(trash, "send_to_trash",
                        lambda paths: sent.extend(paths))
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a: QMessageBox.Yes)

    dialog = BinDialog(bin_root=bin_root, items=[item])
    try:
        dialog._table.selectRow(0)
        dialog._empty_selected()
    finally:
        dialog.close()

    assert sent == [], "nothing outside the shown bins reaches the trash"
    assert dialog._status.text() == "no run folder in the bin to empty"
    assert os.path.isdir(outside) and dialog._table.rowCount() == 1


# --------------------------------------------------------------------------- #
# the bin view: a deferred close must not be lost (review dialog I1/I2)       #
# --------------------------------------------------------------------------- #


def test_a_deferred_close_completes_when_settling_clears_the_last_flag(
        volume, qapp):
    """The Empty-bin confirmation runs in a nested event loop: the
    measurement worker's ``finished`` signal can land and drop the last
    thread while its ``done`` handler still holds ``_busy`` (the signals
    are queued; the handler runs only when the loop returns to the
    dialog).  A close or Escape in that window is deferred on the busy
    flag, and when the user then declines the confirmation, settling is
    the last thing that clears ``_busy`` with no worker left behind: the
    deferred close must complete there, or the dialog stays open until
    the user closes it a second time."""
    from PySide6.QtGui import QCloseEvent

    from duplitree.ui.bin_dialog import BinDialog

    item = make_bin_item(volume, "run1", "a.txt", "scan/a.txt", 10)
    dialog = BinDialog(bin_root=os.path.join(volume, ".duplitree-bin"),
                       items=[item])
    try:
        dialog.show()
        # the state the measurement worker leaves behind when its
        # finished signal is delivered before its done handler runs:
        # no thread remains in _threads, the busy flag the confirmation
        # handler still holds
        dialog._set_busy(True, "measuring the bin…")
        event = QCloseEvent()
        dialog.closeEvent(event)
        assert not event.isAccepted() and dialog._close_pending
        assert dialog.isVisible()
        # the user declines the confirmation: settling clears the busy
        # flag and must complete the deferred close (no worker remains)
        dialog._settle()
        assert not dialog._close_pending, \
            "the deferred close was lost: settling never completed it"
        assert not dialog.isVisible(), \
            "the dialog closes itself once the decline settles"
        assert not dialog._busy and dialog._threads == set()
    finally:
        dialog.close()


def test_empty_confirm_is_skipped_when_the_close_is_already_pending(
        volume, qapp, monkeypatch):
    """The measurement worker of an Empty bin runs while a close or
    Escape can be deferred; when its done handler lands with
    ``_close_pending`` already set, no confirmation may open on top of
    the dialog that is going away (the modal question would outlive
    it).  The handler settles instead, which completes the deferred
    close, and the empty run never starts."""
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QMessageBox

    from duplitree.ui.bin_dialog import BinDialog

    item = make_bin_item(volume, "run1", "a.txt", "scan/a.txt", 10)
    dialog = BinDialog(bin_root=os.path.join(volume, ".duplitree-bin"),
                       items=[item])
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a: asked.append(a) or QMessageBox.Yes)
    try:
        dialog.show()
        # the state the measurement worker leaves when its done handler
        # runs after a close was deferred meanwhile
        dialog._set_busy(True, "measuring the bin…")
        event = QCloseEvent()
        dialog.closeEvent(event)
        assert not event.isAccepted() and dialog._close_pending
        dialog._empty_confirm(
            (10, None), [os.path.join(volume, ".duplitree-bin", "run1")], 1,
            [os.path.join(volume, ".duplitree-bin")])
        assert asked == [], \
            "no confirmation opens on a dialog that is going away"
        assert not dialog._busy
        assert not dialog.isVisible(), \
            "settling completed the deferred close"
    finally:
        dialog.close()
