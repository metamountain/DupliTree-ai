"""Offscreen tests for the right-click "Delete…" action of the cloud view
(task 48) and the single-click behaviour of duplicate links.

No OpenGL context is created and no window is shown (the suite runs on the
offscreen platform, see ``conftest.py``).  The view is a real CloudView over a
scanned tmp tree, never shown: the loader delivers the scene and is stopped,
the fingerprint worker is pumped in until the duplicate link is built, and the
settings store and the bin root are redirected into ``tmp_path``.

Coverage:

* a single left click on a duplicate link opens its action panel at the
  cursor; the camera stays exactly where it was (no flight, no zoom, no
  morph);
* a right click on a file cell or a folder cloud offers "Delete…";
  triggering it asks the size confirmation ("Moves N items (…) to the
  Duplitree bin on <volume>. You can undo this.") and, once confirmed,
  submits one ``remove`` operation to the plan the executor runs;
* the real executor moves a file and a whole folder into the (redirected)
  bin root - the run is journaled, the items leave the tree - and
  undoing the two runs restores both, byte for byte.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMenu

import duplitree.execute as ex
from duplitree.execute.run import ExecResult
from duplitree.snapshot import scan
from duplitree.ui import clouds, shortcuts
from tests.ui_helpers import (aim_cloud, aim_dot, always_yes, dot_pos,
                              finish_file_job, move, open_context_menu, press)


MB = 1 << 20

DUP = b"x" * (2 * MB)        # identical content: the two copies form one link
SOLO = b"y" * (700 * 1024)   # below MIN_DUPE: never a duplicate candidate


def build_tree(root):
    """A scan root: two identical 2 MiB files (the link pair), one lone file
    below MIN_DUPE, and a folder with two same-size but different files (a
    folder delete target that forms no link)."""
    (root / "box").mkdir()
    (root / "box" / "a.bin").write_bytes(b"z" * MB)
    (root / "box" / "b.bin").write_bytes(b"w" * MB)
    (root / "dup_a.bin").write_bytes(DUP)
    (root / "dup_b.bin").write_bytes(DUP)
    (root / "solo.bin").write_bytes(SOLO)


def trigger_delete(menu: QMenu) -> None:
    action = next(a for a in menu.actions() if a.text() == "Delete…")
    action.trigger()


def finish_measure_job(view) -> None:
    """The bin-size check runs on its own executor: wait for it and let the
    poller deliver its outcome (a failed walk is swallowed there)."""
    future, *_ = view._measure_job
    future.result(timeout=10)
    view._poll_measure_job()


def run_dirs_of(qroot) -> list[Path]:
    """The executor's run folders: one per run, each holding the binned
    items and the run's journal (``journal.jsonl``)."""
    out = []
    for dirpath, _dirnames, filenames in os.walk(str(qroot)):
        if "journal.jsonl" in filenames:
            out.append(Path(dirpath))
    return sorted(out)


def fake_execute(monkeypatch, tmp_path) -> list:
    """Capture the (root, plan, kwargs) the view hands to the executor and
    report a clean success, so the tests measure the plan, not the run."""
    captured = []

    def fake(root, plan, **kwargs):
        captured.append((root, list(plan), kwargs))
        return ExecResult(done=[op.id for op in plan], skipped=[],
                          journal_path=str(tmp_path / "fake.jsonl"))

    monkeypatch.setattr(ex, "execute", fake)
    return captured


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
    db = str(tmp_path / "delete.sqlite")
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


# --------------------------------------------------------------------------- #
# the link click: panel at the cursor, camera stays put                        #
# --------------------------------------------------------------------------- #


def test_link_click_opens_the_panel_at_the_cursor_and_keeps_the_camera(view):
    """One left click on a duplicate link opens its action panel at the
    cursor; the camera does not move (no flight, no zoom, no morph)."""
    s, ox, oy = view._fit()
    t = view._now()
    cp = view._link_ctrl(0, s, ox, oy, t)
    x, y = view._poly_point(view._link_poly(0, cp, t), 0.5)
    move(view, x, y)
    assert view.hover_link == 0, "the pointer hovers the link"

    before = view._fit()
    assert view.zoom is None and view.morph is None
    press(view, x, y)

    assert view.panel is not None, "one click opens the link's action panel"
    assert view.panel["link"] == tuple(view.links[0])
    assert abs(view.panel["at"].x() - x) < 1e-3
    assert abs(view.panel["at"].y() - y) < 1e-3, "the panel anchors at the cursor"

    after = view._fit()
    for a, b in zip(before, after):
        assert abs(a - b) <= 1e-6, "the camera must not move on a link click"
    assert view.zoom is None and view.morph is None


# --------------------------------------------------------------------------- #
# "Delete…" in the context menu: confirmation and the plan step                #
# --------------------------------------------------------------------------- #


def test_context_menu_delete_file_cell_adds_a_remove_step_to_the_plan(
        view, monkeypatch, tmp_path):
    """Right-clicking a file cell and choosing Delete… asks the size
    confirmation and submits one accepted ``remove`` op for the file to the
    executor (journal + bin, never a hard delete)."""
    asked = always_yes(monkeypatch)
    captured = fake_execute(monkeypatch, tmp_path)

    loose = next(i for i, c in enumerate(view.clouds) if c.kind == "loose")
    di = next(j for j, d in enumerate(view.clouds[loose].dots) if d.name == "solo.bin")
    aim_dot(view, loose, di)
    trigger_delete(open_context_menu(view, monkeypatch))
    finish_file_job(view)

    assert len(asked) == 1 and asked[0][0] == "Delete…"
    text = asked[0][1]
    assert text.startswith("Moves 1 item")
    assert "Duplitree bin on" in text and "You can undo this" in text

    root, ops, kwargs = captured[0]
    assert root == view.root_dir
    assert kwargs["bin_root"] == str(tmp_path / "bin")
    assert kwargs["dry_run"] is False
    assert len(ops) == 1
    op = ops[0]
    assert op.kind == "remove" and op.src == "solo.bin"
    assert op.status == "accepted" and op.source == "user"
    assert list(view.removal_undo[-1][1].values()) == [("solo.bin", "file")]


def test_context_menu_delete_folder_adds_a_remove_step_to_the_plan(
        view, monkeypatch, tmp_path):
    """Right-clicking a folder cloud and choosing Delete… submits one accepted
    ``remove`` op for the whole folder; the confirmation counts its files."""
    asked = always_yes(monkeypatch)
    captured = fake_execute(monkeypatch, tmp_path)

    ci = next(i for i, c in enumerate(view.clouds) if c.name == "box")
    aim_cloud(view, ci)
    trigger_delete(open_context_menu(view, monkeypatch))
    finish_file_job(view)

    assert len(asked) == 1 and asked[0][0] == "Delete…"
    text = asked[0][1]
    assert text.startswith("Moves 2 items")
    assert "Duplitree bin on" in text and "You can undo this" in text

    root, ops, kwargs = captured[0]
    assert root == view.root_dir
    assert kwargs["dry_run"] is False
    assert len(ops) == 1
    assert ops[0].kind == "remove" and ops[0].src == "box"
    assert list(view.removal_undo[-1][1].values()) == [("box", "folder")]


# --------------------------------------------------------------------------- #
# the real executor: bin run, journal, and the byte-verified undo       #
# --------------------------------------------------------------------------- #


def test_delete_file_and_folder_move_to_the_bin_and_undo_restores_both(view, monkeypatch):
    """Delete… run for real: a file and a whole folder leave the tree and
    arrive in the (redirected) Duplitree bin, each run journaled; undoing the
    two runs, newest first, restores both exactly (byte for byte)."""
    asked = always_yes(monkeypatch)
    root = view._test_root
    qroot = view._test_qroot
    solo = (root / "solo.bin").read_bytes()
    a_bin = (root / "box" / "a.bin").read_bytes()
    b_bin = (root / "box" / "b.bin").read_bytes()

    # 1. the file cell
    loose = next(i for i, c in enumerate(view.clouds) if c.kind == "loose")
    di = next(j for j, d in enumerate(view.clouds[loose].dots) if d.name == "solo.bin")
    aim_dot(view, loose, di)
    trigger_delete(open_context_menu(view, monkeypatch))
    finish_file_job(view)
    finish_measure_job(view)   # the delete's chained bin-size check
    assert not (root / "solo.bin").exists(), "the file left the tree"
    runs = run_dirs_of(qroot)
    assert len(runs) == 1, "one journaled run per delete"
    run1 = runs[0]
    assert (run1 / "solo.bin").read_bytes() == solo, "the file is in the bin, intact"
    assert view.removal_undo[-1][0] == str(run1 / "journal.jsonl")
    assert view.removed_dupes.get("solo.bin") == "bin"
    assert view.toast[0].startswith("moved to the Duplitree bin")
    assert len(view.removal_undo) == 1

    # 2. the folder cloud
    ci = next(i for i, c in enumerate(view.clouds) if c.name == "box")
    aim_cloud(view, ci)
    trigger_delete(open_context_menu(view, monkeypatch))
    finish_file_job(view)
    finish_measure_job(view)   # the delete's chained bin-size check
    assert not (root / "box").exists(), "the folder left the tree"
    runs = run_dirs_of(qroot)
    assert len(runs) == 2, "one journaled run per delete"
    run2 = next(p for p in runs if p != run1)
    assert (run2 / "box" / "a.bin").read_bytes() == a_bin
    assert (run2 / "box" / "b.bin").read_bytes() == b_bin, "the whole subtree is in the bin"
    assert len(view.removal_undo) == 2
    assert [title for title, _ in asked] == ["Delete…", "Delete…"]
    assert asked[1][1].startswith("Moves 2 items")
    assert "Duplitree bin on" in asked[1][1] and "You can undo this" in asked[1][1]

    # 3. undo, newest first: the folder, then the file
    view._undo_last_removal()
    finish_file_job(view)
    assert (root / "box").is_dir(), "undo brought the folder back"
    assert (root / "box" / "a.bin").read_bytes() == a_bin
    assert (root / "box" / "b.bin").read_bytes() == b_bin
    assert not (root / "solo.bin").exists()
    assert len(view.removal_undo) == 1

    view._undo_last_removal()
    finish_file_job(view)
    assert (root / "solo.bin").read_bytes() == solo, "undo restored the file byte for byte"
    assert view.removal_undo == []
    assert view.removed_dupes == {}


# --------------------------------------------------------------------------- #
# bin off: the OS trash takes the item, no Duplitree journal                   #
# --------------------------------------------------------------------------- #


def test_delete_with_the_bin_off_goes_to_the_os_trash(view, monkeypatch):
    """With the Duplitree bin switched off in the settings, Delete… sends the
    item to the OS trash (mocked here): the confirmation names it, no run is
    journaled, and there is no Duplitree-level undo for such a removal."""
    import duplitree.trash as trash

    asked = always_yes(monkeypatch)
    monkeypatch.setattr(shortcuts, "bin_use", lambda: False)
    calls = []
    monkeypatch.setattr(trash, "send_to_trash",
                        lambda paths: calls.extend(paths))

    loose = next(i for i, c in enumerate(view.clouds) if c.kind == "loose")
    di = next(j for j, d in enumerate(view.clouds[loose].dots) if d.name == "solo.bin")
    aim_dot(view, loose, di)
    trigger_delete(open_context_menu(view, monkeypatch))
    finish_file_job(view)

    name = trash.trash_name()
    assert len(asked) == 1
    assert name in asked[0][1], "the confirmation names the OS trash"
    assert "Restore them from" in asked[0][1]
    assert calls == [os.path.join(str(view.root_dir), "solo.bin")]
    assert view.removed_dupes.get("solo.bin") == "trash"
    assert view.removal_undo == [], "a trash removal is not journaled"
    assert view.toast[0].startswith(f"moved to the {name}")


def test_the_gb_limit_fires_on_a_big_volume_after_a_delete(
        view, monkeypatch):
    """After a successful bin removal the bin size is measured on a
    background thread; above the warning size (the setting in GB and 10 %
    of the volume, whichever is lower - either limit triggers) the toast
    stays longer and carries the "open_bin" action that a click on it
    triggers.  Here the 10 % of a 4 TB volume (400 GiB) is far above the
    setting, so the 20 GiB setting is what fires."""
    from duplitree.execute import binview

    always_yes(monkeypatch)
    monkeypatch.setattr(binview, "bin_total_size", lambda root: 25 * (1 << 30))
    monkeypatch.setattr(binview, "volume_totals",
                        lambda path: (4 * (1 << 40), 2 * (1 << 40)))
    monkeypatch.setattr(shortcuts, "bin_warn_gb", lambda: 20.0)

    loose = next(i for i, c in enumerate(view.clouds) if c.kind == "loose")
    di = next(j for j, d in enumerate(view.clouds[loose].dots) if d.name == "solo.bin")
    aim_dot(view, loose, di)
    trigger_delete(open_context_menu(view, monkeypatch))
    finish_file_job(view)      # the delete run (the size check then starts)
    finish_measure_job(view)   # the size measurement

    toast = view.toast
    assert toast is not None and len(toast) == 5, "the warning toast is the 5-tuple"
    assert toast[4] == "open_bin"
    assert "Duplitree bin on" in toast[0] and "Open bin…" in toast[0]


def test_the_volume_share_limit_fires_on_a_small_volume_after_a_delete(
        view, monkeypatch):
    """With a 20 GB setting the 10 % of a 100 GiB volume is lower
    (10 GiB) and is the limit that actually triggers: the 12 GiB bin
    stays below the setting and above the volume share."""
    from duplitree.execute import binview

    always_yes(monkeypatch)
    monkeypatch.setattr(binview, "bin_total_size", lambda root: 12 * (1 << 30))
    monkeypatch.setattr(binview, "volume_totals",
                        lambda path: (100 * (1 << 30), 50 * (1 << 30)))
    monkeypatch.setattr(shortcuts, "bin_warn_gb", lambda: 20.0)

    loose = next(i for i, c in enumerate(view.clouds) if c.kind == "loose")
    di = next(j for j, d in enumerate(view.clouds[loose].dots) if d.name == "solo.bin")
    aim_dot(view, loose, di)
    trigger_delete(open_context_menu(view, monkeypatch))
    finish_file_job(view)      # the delete run (the size check then starts)
    finish_measure_job(view)   # the size measurement

    toast = view.toast
    assert toast is not None and len(toast) == 5, "the warning toast is the 5-tuple"
    assert toast[4] == "open_bin"
    assert "Duplitree bin on" in toast[0] and "Open bin…" in toast[0]


def test_a_measurement_failure_of_the_size_check_does_not_crash(
        view, monkeypatch):
    """The walk that measures the bin size can fail (e.g. the bin folder
    vanished meanwhile): the finished job then carries the exception and
    the size check swallows it - no warning toast, and the tick that
    polls the job must not crash on the unpack of a failed outcome."""
    from duplitree.execute import binview

    always_yes(monkeypatch)

    def boom(root):
        raise OSError("the bin folder is gone")

    monkeypatch.setattr(binview, "bin_total_size", boom)

    loose = next(i for i, c in enumerate(view.clouds) if c.kind == "loose")
    di = next(j for j, d in enumerate(view.clouds[loose].dots) if d.name == "solo.bin")
    aim_dot(view, loose, di)
    trigger_delete(open_context_menu(view, monkeypatch))
    finish_file_job(view)      # the delete run (the size check then starts)

    success = view.toast
    assert success is not None and len(success) == 3, \
        "the delete ran: a plain (message, t, at) toast"

    success = view.toast
    assert success is not None and len(success) == 3, \
        "the delete ran: a plain (message, t, at) toast"

    # The measurement job's future holds the walk's failure: wait for it,
    # then let the poller swallow it (the test helper's future.result()
    # would re-raise the stored exception instead).
    future, *_ = view._measure_job
    try:
        future.result(timeout=10)
    except OSError:
        pass
    view._poll_measure_job()
    assert view.toast == success, "no warning toast is raised on a failed walk"
    view._tick()               # the timer path must not crash either


def test_bin_off_delete_refuses_a_parent_that_escapes_the_scan_root(
        view, monkeypatch, tmp_path):
    """With the bin off, the OS-trash target is re-checked against the scan
    root on the worker thread, right before the move: a subfolder the scene
    still shows that has since been replaced by a link or junction pointing
    outside the scanned tree is refused - the trash never receives the item
    and nothing outside the tree is touched."""
    import shutil

    import duplitree.trash as trash

    root = view._test_root
    outside = tmp_path / "outside"
    (outside / "box").mkdir(parents=True)
    (outside / "box" / "a.bin").write_bytes(b"z" * 8)
    (outside / "box" / "b.bin").write_bytes(b"w" * 8)
    # the scanned folder is replaced by a link to the outside copy: the
    # scene still shows its dots, the disk now resolves outside the tree
    shutil.rmtree(root / "box")
    try:
        os.symlink(outside / "box", root / "box")
    except OSError as exc:
        pytest.skip(f"symbolic links are unavailable: {exc}")

    asked = always_yes(monkeypatch)
    monkeypatch.setattr(shortcuts, "bin_use", lambda: False)
    calls = []
    monkeypatch.setattr(trash, "send_to_trash",
                        lambda paths: calls.extend(paths))

    ci = next(i for i, c in enumerate(view.clouds) if c.name == "box")
    di = next(j for j, d in enumerate(view.clouds[ci].dots) if d.name == "a.bin")
    aim_dot(view, ci, di)
    trigger_delete(open_context_menu(view, monkeypatch))
    finish_file_job(view)

    assert len(asked) == 1
    assert calls == [], "the escaped item is never sent to the trash"
    assert view.removed_dupes.get("box/a.bin") is None
    assert "resolves inside the scan folder" in view.toast[0]
    assert (outside / "box" / "a.bin").exists(), \
        "nothing outside the tree is touched"


def test_rows_pending_accounts_for_the_hot_set_slots():
    """Under software GL the hot clouds are repainted on purpose every
    frame, so their rows never sit in the cached backdrop: the pending
    check takes the hot set and judges each hot cloud by its split slots
    (I8) - the dust rows in ``("c", ci, "only")`` (in the backdrop) and
    the file rows in ``("c", ci, "skip")`` (redrawn every frame).  A hot
    cloud is ready once its plain slot is up or both split slots are:
    one missing means the frame still owes it a pass.  Counting a hot
    cloud by its plain slot alone would keep the scene pending forever
    (it never gets one); excluding it entirely would cache an incomplete
    frame."""
    import types

    from duplitree.ui.cloud_paint import CloudPaint

    hot_dots = [1]
    cold_dots = [2, 3]
    clouds = [types.SimpleNamespace(dots=hot_dots),
              types.SimpleNamespace(dots=cold_dots)]
    # only the cold cloud's rows are in the backdrop cache; the hot
    # cloud's rows are rebuilt every frame and never cached
    gpu = types.SimpleNamespace(slots={("c", 1)})
    static = {1: (cold_dots, b"rows")}
    slot_dots = {("c", 1): cold_dots}
    paint = types.SimpleNamespace(gpu=gpu, clouds=clouds, gpu_static=static,
                                  gpu_hot=set(), gpu_slot_dots=slot_dots,
                                  _slot_dots=lambda: slot_dots)

    assert CloudPaint._rows_pending(paint) is True, \
        "a cloud whose rows are not in the backdrop cache keeps the scene pending"
    assert CloudPaint._rows_pending(paint, frozenset({0})) is True, \
        "a hot cloud whose split slots are not up keeps the scene pending"
    gpu.slots = {("c", 1), ("c", 0, "only")}
    slot_dots[("c", 0, "only")] = hot_dots
    assert CloudPaint._rows_pending(paint, frozenset({0})) is True, \
        "one split slot alone means one pass of the frame was still deferred"
    assert CloudPaint._rows_pending(paint, frozenset({0}),
                                    backdrop=True) is False, \
        "the backdrop holds the hot cloud's dust rows: 'only' is enough for it"
    gpu.slots = {("c", 1), ("c", 0, "only"), ("c", 0, "skip")}
    slot_dots[("c", 0, "skip")] = hot_dots
    assert CloudPaint._rows_pending(paint, frozenset({0})) is False, \
        "both split slots up: the hot cloud is at rest and the frame is ready"


def test_rows_pending_backdrop_waits_for_the_hot_clouds_dust_slot():
    """The software-GL backdrop draws a hot cloud's dust rows from the split
    ``("c", ci, "only")`` slot, not from the plain slot (I8): a hot cloud that
    only has a fresh plain slot is ready for the scene but must not be
    reported ready for the backdrop, or the backdrop would bake the dust of a
    still-building cloud into the cache.  A non-hot cloud is ready for the
    backdrop by its plain slot (no permanent backdrop stall)."""
    import types

    from duplitree.ui.cloud_paint import CloudPaint

    hot_dots = [1]
    cold_dots = [2, 3]
    clouds = [types.SimpleNamespace(dots=hot_dots),
              types.SimpleNamespace(dots=cold_dots)]
    # both clouds' rows are up to date in their plain slots; the hot cloud's
    # dust split slot is not built yet
    gpu = types.SimpleNamespace(slots={("c", 0), ("c", 1)})
    static = {0: (hot_dots, b"h"), 1: (cold_dots, b"c")}
    slot_dots = {("c", 0): hot_dots, ("c", 1): cold_dots}
    paint = types.SimpleNamespace(gpu=gpu, clouds=clouds, gpu_static=static,
                                  gpu_hot=set(), gpu_slot_dots=slot_dots,
                                  _slot_dots=lambda: slot_dots)
    hot = frozenset({0})

    assert CloudPaint._rows_pending(paint, hot) is False, \
        "the scene is ready from the plain slots"
    assert CloudPaint._rows_pending(paint, hot, backdrop=True) is True, \
        "the backdrop must wait for the hot cloud's dust slot"
    gpu.slots = {("c", 0), ("c", 1), ("c", 0, "only")}
    slot_dots[("c", 0, "only")] = hot_dots
    assert CloudPaint._rows_pending(paint, hot, backdrop=True) is False, \
        "the dust is in the backdrop: it can be cached"


def test_rows_pending_stays_true_while_a_split_slot_holds_old_rows():
    """A loader delivery replaces ``c.dots`` with a new list; a split slot
    that was uploaded from the previous list still holds the old rows even
    though ``gpu_static`` already matches the new dots and the slot exists.
    The pending check must catch that by the dots identity the slot was
    uploaded from, or the backdrop caches (and the scene draws) the old
    generation's dust until an unrelated event re-uploads it."""
    import types

    from duplitree.ui.cloud_paint import CloudPaint

    old_dots = [1]
    new_dots = [1, 2]
    cloud = types.SimpleNamespace(dots=old_dots)
    gpu = types.SimpleNamespace(slots={("c", 0, "only")})
    static = {0: (old_dots, b"rows")}
    slot_dots = {("c", 0, "only"): old_dots}
    paint = types.SimpleNamespace(gpu=gpu, clouds=[cloud], gpu_static=static,
                                  gpu_hot=set(), gpu_slot_dots=slot_dots,
                                  _slot_dots=lambda: slot_dots)
    hot = frozenset({0})

    # the delivery lands: new dots, static rebuilt with them - the "only"
    # slot still holds the old generation's dust rows
    cloud.dots = new_dots
    static[0] = (new_dots, b"new rows")
    assert CloudPaint._rows_pending(paint, hot, backdrop=True) is True, \
        "the dust slot holds the old rows: the backdrop must not cache it"

    # the frame's "only" pass re-uploaded the dust from the new rows
    slot_dots[("c", 0, "only")] = new_dots
    assert CloudPaint._rows_pending(paint, hot, backdrop=True) is False, \
        "the dust slot holds the new rows: the backdrop is ready"


def test_gpu_dots_reuploads_the_skip_rows_when_the_only_pass_ran_first():
    """Under software GL a hovered cloud's frame is split: the backdrop pass
    re-uploads its dust rows into ``("c", ci, "only")`` first, then the scene
    pass redraws its file rows from ``("c", ci, "skip")``.  If a loader
    delivery replaced the cloud's dots in between, the "only" pass uploads
    the new dust and its bookkeeping clears the delivery mark from
    ``gpu_hot``; the "skip" pass must still re-upload the file rows - slot
    existence and static freshness say nothing about which generation the
    uploaded rows came from, only the dots identity does.  Without that, the
    scene draws the old generation's file rows until an unrelated event
    re-uploads the slot."""
    import types

    import numpy as np
    from duplitree.ui import gpu
    from duplitree.ui.cloud_paint import CloudPaint

    def dot(px):
        return types.SimpleNamespace(px=px, py=0.0, r=5.0, hscale=1.0, g=-1)

    old_dots = [dot(0.0)]
    new_dots = [dot(0.0), dot(1.0)]
    cloud = types.SimpleNamespace(dots=new_dots, x=0.0, y=0.0, r=30.0,
                                  groups=[])
    # two rows in the rebuilt static buffer: one dust, one file
    rows = np.array([(0.0, 0.0, 5.0, gpu.DUST, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                     (0.0, 0.0, 5.0, gpu.FILE, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)],
                    dtype=np.float32)
    owner = np.array([0, 1])
    zero1 = np.zeros(2, dtype=np.float32)

    class FakeGpu:
        slots = {("c", 0, "only"), ("c", 0, "skip")}
        uploads: list = []

        def upload(self, key, data):
            self.uploads.append((key, data))

        def draw(self, key, ox, oy, scale, alpha):
            pass

        def keep_only(self, keys):
            pass

    gpu_ = FakeGpu()
    # the "only" pass already ran this frame: the "only" slot holds the new
    # rows and the delivery mark is gone from gpu_hot; the "skip" slot was
    # uploaded from the old dots before the delivery and is still stale
    slot_dots = {("c", 0, "only"): new_dots, ("c", 0, "skip"): old_dots}
    view = types.SimpleNamespace(
        gpu=gpu_, clouds=[cloud], gpu_static={0: (new_dots, rows, zero1, zero1, owner)},
        gpu_hot=set(), gpu_slot_dots=slot_dots,
        sim=frozenset(), glow={},
        width=lambda: 4000, height=lambda: 3000, _arrival=lambda c: 1.0,
        _dot_cull=CloudPaint._dot_cull)
    # the methods take self: bind the view in (the namespace does not do it)
    view._upload_dot_rows = (lambda *args:
                             CloudPaint._upload_dot_rows(view, *args))
    view._slot_dots = lambda: view.gpu_slot_dots

    hot = frozenset({0})
    assert CloudPaint._rows_pending(view, hot) is True, \
        "the scene is owed the skip pass: its slot holds the old rows"
    CloudPaint._gpu_dots(view, 1.0, 0.0, 0.0, 1.0,
                         only=hot, dust_mode="skip")
    assert [key for key, _ in gpu_.uploads] == [("c", 0, "skip")], \
        "the stale skip slot is re-uploaded even though nothing else triggers it"
    assert view.gpu_slot_dots[("c", 0, "skip")] is new_dots, \
        "the re-upload records the dots the new rows came from"
    assert CloudPaint._rows_pending(view, hot) is False, \
        "both split slots hold the new rows: the frame is ready"
