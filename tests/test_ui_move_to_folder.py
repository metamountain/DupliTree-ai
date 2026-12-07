"""Offscreen tests for the right-click "Move to folder …" action (task 112).

No OpenGL context is created and no window is shown (the suite runs on the
offscreen platform, see ``conftest.py``).  The view is a real CloudView over a
scanned tmp tree, never shown: the loader delivers the scene and is stopped,
the fingerprint worker is pumped in until the duplicate link is built, and the
settings store and the bin root are redirected into ``tmp_path``.

Coverage:

* the context menu offers "Move to folder …" directly above "Delete…", for a
  file cell and for a folder cloud;
* a file move runs as one plan "move" operation through the executor: the
  picker is asked with the scan root, the file lands at the target on disk,
  the run is journaled, the old dot is marked gone - and Ctrl+Z
  (``_undo_last_removal``) puts the file back;
* a folder move: same, whole subtree at the target, undo restores it;
* a target outside the scan root, a folder moved into its own subtree and a
  destination name that already exists are all refused with a toast and move
  nothing.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFileDialog, QMenu

from duplitree.snapshot import scan
from duplitree.ui import clouds, shortcuts
from duplitree.ui.cloud_loader import human
from tests.ui_helpers import (aim_cloud, aim_dot, always_yes, dot_pos,
                              finish_file_job, move, open_context_menu, press)


MB = 1 << 20

DUP = b"x" * (2 * MB)        # identical content: the two copies form one link
SOLO = b"y" * (700 * 1024)   # the lone file that moves in these tests


def build_tree(root):
    """A scan root: two identical 2 MiB files (the link pair), one lone file
    below MIN_DUPE, and a folder with two same-size but different files (a
    folder move target that forms no link)."""
    (root / "box").mkdir()
    (root / "box" / "a.bin").write_bytes(b"z" * MB)
    (root / "box" / "b.bin").write_bytes(b"w" * MB)
    (root / "dup_a.bin").write_bytes(DUP)
    (root / "dup_b.bin").write_bytes(DUP)
    (root / "solo.bin").write_bytes(SOLO)


def trigger_move(menu: QMenu) -> None:
    action = next(a for a in menu.actions() if a.text() == "Move to folder …")
    action.trigger()


def pick_folder(monkeypatch, chosen: str) -> list:
    """Answer the folder picker with ``chosen``; the (caption, start dir)
    pairs asked are recorded and returned."""
    asked = []

    def get_existing_directory(parent, caption, directory=""):
        asked.append((caption, directory))
        return chosen

    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        get_existing_directory)
    return asked


def run_dirs_of(qroot) -> list[Path]:
    """The executor's run folders: one per run, each holding the run's
    journal (``journal.jsonl``)."""
    out = []
    for dirpath, _dirnames, filenames in os.walk(str(qroot)):
        if "journal.jsonl" in filenames:
            out.append(Path(dirpath))
    return sorted(out)


@pytest.fixture
def view(qapp, tmp_path, monkeypatch):
    """A real CloudView over the scanned tree, never shown, at rest.

    The loader delivers the whole scene and is stopped before the tests run;
    the fingerprint worker is pumped in until the duplicate link is built, so
    every test works on a static, fully loaded scene.  The settings store and
    the bin root are redirected to ``tmp_path``.
    """
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(shortcuts, "settings_path", lambda: settings)
    root = tmp_path / "root"
    root.mkdir()
    build_tree(root)
    db = str(tmp_path / "move.sqlite")
    scan(str(root), db).close()
    v = clouds.CloudView(db)
    for timer in v.findChildren(QTimer):
        timer.stop()
    v.resize(1280, 800)
    deadline = time.time() + 30.0
    while time.time() < deadline:
        v._tick()
        qapp.processEvents()
        # The scene is built on the loader thread (F6) and installed by the
        # tick: wait for the install before calling the scene loaded.
        if (v.folder_id is not None and v.results.empty()
                and all(c.loaded for c in v.clouds)):
            break
        time.sleep(0.02)
    assert v.folder_id is not None, "the scene never installed"
    assert all(c.loaded for c in v.clouds), "the scene never loaded"
    v.loader.stop()
    v.loader.join(timeout=20)
    v._tick()          # hand out the last deliveries the loader published
    v._tick()
    deadline = time.time() + 30.0
    while time.time() < deadline and not v.links:
        v._tick()
        qapp.processEvents()
        time.sleep(0.02)
    assert len(v.links) == 1, "the identical pair must form exactly one link"
    v.motion = False   # static scene: hit tests and camera asserts agree
    monkeypatch.setattr(v, "_bin_root", lambda: str(tmp_path / "bin"))
    v._test_root = root
    v._test_qroot = tmp_path / "bin"
    yield v
    v.loader.stop()
    v.print_q.put((0.0, None))   # sentinel: let the fingerprint worker exit
    if getattr(v, "search_worker", None) is not None:
        v.search_stop()
    v.con.close()
    v.close()


def aim_file(view) -> int:
    """Aim at the lone file cell and return its cloud index."""
    loose = next(i for i, c in enumerate(view.clouds) if c.kind == "loose")
    di = next(j for j, d in enumerate(view.clouds[loose].dots) if d.name == "solo.bin")
    aim_dot(view, loose, di)
    return loose


def aim_folder(view) -> int:
    """Aim at the "box" folder cloud and return its index."""
    ci = next(i for i, c in enumerate(view.clouds) if c.name == "box")
    aim_cloud(view, ci)
    return ci


# --------------------------------------------------------------------------- #
# the menu: "Move to folder …" directly above "Delete…"                        #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("aim", ["file", "folder"])
def test_the_menu_offers_move_directly_above_delete(view, monkeypatch, aim):
    """The context menu of a file cell and of a folder cloud both carry
    "Move to folder …" directly above "Delete…" (shown under the same
    conditions)."""
    if aim == "file":
        aim_file(view)
    else:
        aim_folder(view)
    menu = open_context_menu(view, monkeypatch)
    texts = [a.text() for a in menu.actions()]
    assert "Move to folder …" in texts
    i = texts.index("Move to folder …")
    assert texts[i + 1] == "Delete…", "move sits directly above delete"


# --------------------------------------------------------------------------- #
# the real executor: the item lands at the target, Ctrl+Z puts it back         #
# --------------------------------------------------------------------------- #


def test_move_file_lands_at_the_target_and_ctrl_z_puts_it_back(
        view, monkeypatch):
    """Move… run for real: the picker is asked with the scan root, the
    confirmation names the file and the target, one journaled "move" run
    lands the file at the target on disk and marks the old dot gone - and
    Ctrl+Z moves it back byte for byte."""
    root = view._test_root
    inner = root / "inner"
    inner.mkdir()
    picked = pick_folder(monkeypatch, str(inner))
    asked = always_yes(monkeypatch)

    aim_file(view)
    trigger_move(open_context_menu(view, monkeypatch))
    finish_file_job(view)

    assert picked == [("Move to folder", view.root_dir)], \
        "the picker opens at the scan root"
    assert len(asked) == 1 and asked[0][0] == "Move to folder …"
    assert asked[0][1] == (f"Moves solo.bin ({human(len(SOLO))}) to inner. "
                           "You can undo this.")
    assert not (root / "solo.bin").exists(), "the file left its old place"
    assert (root / "inner" / "solo.bin").read_bytes() == SOLO, \
        "the file is at the target, intact"
    runs = run_dirs_of(view._test_qroot)
    assert len(runs) == 1, "one journaled run per move"
    assert view.removal_undo[-1][0] == str(runs[0] / "journal.jsonl")
    assert list(view.removal_undo[-1][1].values()) == [("solo.bin", "file")]
    assert view.removed_dupes.get("solo.bin") == "moved"
    loose = next(i for i, c in enumerate(view.clouds) if c.kind == "loose")
    dot = next(d for d in view.clouds[loose].dots if d.name == "solo.bin")
    assert dot.gone == "moved", "the old cell is marked gone"
    assert view.toast[0] == "moved to inner · Ctrl+Z undoes"

    view._undo_last_removal()
    finish_file_job(view)
    assert (root / "solo.bin").read_bytes() == SOLO, \
        "Ctrl+Z put the file back byte for byte"
    assert not (root / "inner" / "solo.bin").exists()
    assert view.removal_undo == []
    assert view.removed_dupes == {}
    assert dot.gone == "", "the restored cell is live again"


def test_move_folder_lands_at_the_target_and_ctrl_z_puts_it_back(
        view, monkeypatch):
    """Move… of a folder cloud: the whole subtree lands at the target and
    Ctrl+Z brings the folder back."""
    root = view._test_root
    inner = root / "inner"
    inner.mkdir()
    pick_folder(monkeypatch, str(inner))
    asked = always_yes(monkeypatch)
    a_bin = (root / "box" / "a.bin").read_bytes()
    b_bin = (root / "box" / "b.bin").read_bytes()

    aim_folder(view)
    trigger_move(open_context_menu(view, monkeypatch))
    finish_file_job(view)

    assert len(asked) == 1
    assert asked[0][1] == f"Moves box ({human(2 * MB)}) to inner. " \
                          "You can undo this."
    assert not (root / "box").exists(), "the folder left its old place"
    assert (root / "inner" / "box" / "a.bin").read_bytes() == a_bin
    assert (root / "inner" / "box" / "b.bin").read_bytes() == b_bin, \
        "the whole subtree is at the target"
    runs = run_dirs_of(view._test_qroot)
    assert len(runs) == 1, "one journaled run per move"
    assert list(view.removal_undo[-1][1].values()) == [("box", "folder")]
    assert view.toast[0] == "moved to inner · Ctrl+Z undoes"

    view._undo_last_removal()
    finish_file_job(view)
    assert (root / "box" / "a.bin").read_bytes() == a_bin, \
        "Ctrl+Z brought the folder back"
    assert (root / "box" / "b.bin").read_bytes() == b_bin
    assert not (root / "inner" / "box").exists()
    assert view.removal_undo == []


# --------------------------------------------------------------------------- #
# refusals: nothing moves, a toast explains why                                #
# --------------------------------------------------------------------------- #


def test_a_move_to_the_scan_root_targets_just_the_name(view, monkeypatch):
    """A target that is the scan root itself: the plan dst is the bare name -
    a file from inside "box" moves up to the root."""
    root = view._test_root
    pick_folder(monkeypatch, str(root))
    asked = always_yes(monkeypatch)
    a_bin = (root / "box" / "a.bin").read_bytes()

    ci = next(i for i, c in enumerate(view.clouds) if c.name == "box")
    di = next(j for j, d in enumerate(view.clouds[ci].dots) if d.name == "a.bin")
    aim_dot(view, ci, di)
    trigger_move(open_context_menu(view, monkeypatch))
    finish_file_job(view)

    assert not (root / "box" / "a.bin").exists(), "the file left the folder"
    assert (root / "a.bin").read_bytes() == a_bin, "the file is at the root"
    assert len(asked) == 1
    assert asked[0][1] == f"Moves a.bin ({human(MB)}) to root. " \
                          "You can undo this."
    assert view.toast[0] == "moved to root · Ctrl+Z undoes"
    assert view.removed_dupes.get("box/a.bin") == "moved"


def test_target_outside_the_scan_root_moves_nothing(view, monkeypatch, tmp_path):
    """A target outside the scan root is refused (plan paths are
    root-relative): no confirmation, no job, nothing moved."""
    root = view._test_root
    outside = tmp_path / "outside"
    outside.mkdir()
    pick_folder(monkeypatch, str(outside))
    asked = always_yes(monkeypatch)

    aim_file(view)
    trigger_move(open_context_menu(view, monkeypatch))

    assert view._file_job is None, "no file job was started"
    assert asked == [], "the confirmation never asked"
    assert (root / "solo.bin").exists(), "nothing moved"
    assert view.removal_undo == []
    assert view.toast[0] == "target must be inside root"


def test_a_folder_cannot_move_into_its_own_subtree(view, monkeypatch):
    """A folder refused as its own target: moving "box" into a folder inside
    "box" (created after the scan, so only the picker knows it) goes nowhere
    and is refused."""
    root = view._test_root
    deep = root / "box" / "deep"
    deep.mkdir(parents=True)
    pick_folder(monkeypatch, str(deep))
    asked = always_yes(monkeypatch)

    aim_folder(view)
    trigger_move(open_context_menu(view, monkeypatch))

    assert view._file_job is None, "no file job was started"
    assert asked == [], "the confirmation never asked"
    assert (root / "box" / "a.bin").exists(), "nothing moved"
    assert view.toast[0] == "already in that folder"


def test_a_taken_destination_name_moves_nothing(view, monkeypatch):
    """A destination name that already exists on disk is refused (no
    overwrite, no auto-rename): the existing file stays untouched."""
    root = view._test_root
    coll = root / "coll"
    coll.mkdir()
    (coll / "solo.bin").write_bytes(b"other")
    pick_folder(monkeypatch, str(coll))
    asked = always_yes(monkeypatch)

    aim_file(view)
    trigger_move(open_context_menu(view, monkeypatch))

    assert view._file_job is None, "no file job was started"
    assert asked == [], "the confirmation never asked"
    assert (root / "solo.bin").exists(), "nothing moved"
    assert (coll / "solo.bin").read_bytes() == b"other", \
        "the existing file is untouched"
    assert view.toast[0] == "solo.bin already exists there"