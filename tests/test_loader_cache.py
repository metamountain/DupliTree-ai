"""Tests for the Loader delivery cache and the group-matching fast path.

Everything here is headless: only the plain ``Loader`` worker thread and a
small scanned snapshot database are used - no CloudView is instantiated, no
OpenGL context is created, and no window is shown (the suite runs on the
offscreen platform, see ``conftest.py``).

Coverage:

* the single-pass group matcher of ``Loader._groups`` assigns exactly the
  same group to every dot as the pre-optimisation reference loop (including
  the ``MAX_GROUPS`` cap and its held-folder exception), on random trees;
* the bounded LRU delivery cache: a repeat visit replays the delivery
  byte-identically (fresh ``Dot``/``Group`` objects, the read-only speck
  lists shared on purpose), view-side mutations of one delivery never leak
  into the cache or a later delivery, a changed folder signature is a miss,
  and the dot budget evicts least-recently-used entries;
* the group's rest ("smaller files") dust circle is packed inside its group
  and rides the group's position (regression guard for the bucketed
  one-pass rework of the job pipeline);
* ``Loader.stop`` ends the worker thread.
"""
from __future__ import annotations

import math
import queue
import random
import sqlite3

import pytest

from duplitree.ui import clouds
from duplitree.ui.cloud_layout import world_radius
from duplitree.ui.cloud_loader import Dot, Group, Loader
from duplitree.ui.clouds import DENSITY
from duplitree.snapshot import scan

MB = 1 << 20


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    """Absolute agreement within ``tol`` (scaled up for large magnitudes)."""
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def assert_packed(items, hull: float) -> None:
    """The packing contract on the delivered items (same as the logic suite)."""
    assert math.isfinite(hull) and hull >= 0.0
    for i, a in enumerate(items):
        assert math.isfinite(a.x) and math.isfinite(a.y)
        for b in items[i + 1:]:
            need = a.r + b.r
            dist = math.hypot(b.x - a.x, b.y - a.y)
            assert dist >= need - 1e-6 * max(need, 1.0), \
                "overlap of %g between r=%g and r=%g" % (need - dist, a.r, b.r)


# --------------------------------------------------------------------------- #
# fixture: one small scanned tree + one Loader thread                          #
# --------------------------------------------------------------------------- #


class SmallHarness:
    """Folder ``F`` with two loose files and one subfolder holding one file.

    The dir cloud of ``F`` has one subfolder group plus a loose dust circle;
    with ``k=1`` the group grows a rest dust circle as well - the case the
    bucketed pipeline must keep packing correctly.  (The scan root itself is
    not used: a dir cloud of the root matches no files, its loose files are
    only reachable through the "loose" pseudo cloud.)
    """

    def __init__(self, base):
        folder = base / "cache_root" / "F"
        (folder / "sub").mkdir(parents=True)
        (folder / "top.bin").write_bytes(b"x" * 4 * MB)
        (folder / "mid.bin").write_bytes(b"x" * 2 * MB)
        (folder / "sub" / "in.bin").write_bytes(b"x" * 1 * MB)
        self.db = str(base / "cache.sqlite")
        self.snap = scan(str(base / "cache_root"), self.db)
        self.con = sqlite3.connect(self.db)
        self.folder_id = self.con.execute(
            "SELECT id FROM entries WHERE path = 'F'").fetchone()[0]
        self.total = self.con.execute(
            "SELECT bytes FROM stats WHERE entry_id = ?", (self.folder_id,)
        ).fetchone()[0]
        self.out = queue.Queue()
        self.loader = Loader(self.db, self.out)
        self.loader.start()

    def close(self):
        self.con.close()
        self.snap.close()
        self.loader.stop()
        self.loader.join(timeout=5)

    def cloud(self, kind: str = "dir"):
        if kind == "dir":
            _id, _p, _name, nbytes, nfiles, nfolders = self.entry("F")
            return clouds.Cloud(_id, "F", "F", nbytes, nfiles, nfolders, "dir")
        # "loose": the files directly inside the folder (as open_folder builds them)
        _id, _p, _name, nbytes, nfiles, _ = self.entry("F")
        kids = self.con.execute(
            "SELECT COALESCE(s.bytes, 0), COALESCE(s.files, 0) FROM entries e "
            "LEFT JOIN stats s ON s.entry_id = e.id "
            "WHERE e.parent_id = ? AND e.is_dir = 1", (_id,)).fetchall()
        return clouds.Cloud(None, "files here", "", nbytes - sum(k[0] for k in kids),
                            nfiles - sum(k[1] for k in kids), 0, "loose")

    def entry(self, path: str):
        return self.con.execute(
            "SELECT e.id, e.path, e.name, COALESCE(s.bytes, 0), COALESCE(s.files, 0), "
            "COALESCE(s.subfolders, 0) FROM entries e LEFT JOIN stats s ON s.entry_id = e.id "
            "WHERE e.path = ?", (path,)).fetchone()

    def run_job(self, cloud, k: int, gen: int | None = None):
        if gen is None:
            gen = self.loader.gen
        self.loader.jobs.put((gen, 0, cloud, k, self.total, self.folder_id))
        gen_out, _idx, dots, hull, groups = self.out.get(timeout=30)
        assert gen_out == gen
        return dots, hull, groups


@pytest.fixture
def harness(tmp_path):
    h = SmallHarness(tmp_path)
    yield h
    h.close()


# --------------------------------------------------------------------------- #
# Loader._groups: matcher identity with the pre-optimisation reference loop   #
# --------------------------------------------------------------------------- #

GROUPS_SCHEMA = (
    "CREATE TABLE entries (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, "
    "parent_id INTEGER, name TEXT NOT NULL, is_dir INTEGER NOT NULL, "
    "size INTEGER NOT NULL, mtime REAL NOT NULL)",
    "CREATE TABLE stats (entry_id INTEGER PRIMARY KEY, files INTEGER, "
    "subfolders INTEGER, bytes INTEGER)",
)


def reference_tail(groups, dots):
    """The pre-optimisation keep/assign logic of ``_groups``, verbatim.

    It scans every dot against every group twice (once for the keep decision,
    once for the assignment); the production code does both in one pass.
    """
    holds = set()
    for d in dots:
        for gi, g in enumerate(groups):
            if d.path.startswith(g.path + "/"):
                holds.add(gi)
                break
    keep = [g for gi, g in enumerate(groups) if gi < Loader.MAX_GROUPS or gi in holds]
    for d in dots:
        d.g = next((gi for gi, g in enumerate(keep) if d.path.startswith(g.path + "/")), -1)
    return keep


def make_random_group_db(base, n_folders: int, seed: int) -> tuple[str, clouds.Cloud, list[Dot]]:
    """A folder C with ``n_folders`` subfolders (one file each, random sizes)
    plus a few loose files.  Sizes are distinct so the -bytes sort is
    deterministic; no subfolder reaches the 80 % open-up threshold."""
    rng = random.Random(seed)
    db = str(base / f"rand{seed}.sqlite")
    con = sqlite3.connect(db)
    try:
        for stmt in GROUPS_SCHEMA:
            con.execute(stmt)
        rows = [(1, "C", None, "C", 1, 0, 0)]
        next_id = 2
        sub_ids = []
        sizes = []
        for i in range(n_folders):
            sub_id = next_id
            next_id += 1
            sub_ids.append(sub_id)
            sizes.append(rng.randint(10, 10 ** 6))
            rows.append((sub_id, f"C/d{i:02d}", 1, f"d{i:02d}", 1, 0, 0))
        for i, sub_id in enumerate(sub_ids):
            fid = next_id
            next_id += 1
            rows.append((fid, f"C/d{i:02d}/f.bin", sub_id, "f.bin", 0, sizes[i], 0))
        loose_sizes = []
        for i in range(3):
            fid = next_id
            next_id += 1
            loose_sizes.append(rng.randint(1, 1000))
            rows.append((fid, f"C/loose{i}.txt", 1, f"loose{i}.txt", 0, loose_sizes[i], 0))
        con.executemany("INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        total = 0
        total_files = 0
        for i, sub_id in enumerate(sub_ids):
            con.execute("INSERT INTO stats VALUES (?, 1, 0, ?)", (sub_id, sizes[i]))
            total += sizes[i]
            total_files += 1
        total += sum(loose_sizes)
        total_files += len(loose_sizes)
        con.execute("INSERT INTO stats VALUES (?, ?, 0, ?)", (1, total_files, total))
        con.commit()
    finally:
        con.close()
    cloud = clouds.Cloud(1, "C", "C", total, total_files, n_folders, "dir")
    dots = [Dot("f.bin", f"C/d{i:02d}/f.bin", sizes[i], 0) for i in range(n_folders)]
    for i in range(3):
        dots.append(Dot(f"loose{i}.txt", f"C/loose{i}.txt", loose_sizes[i], 0))
    return db, cloud, dots


def fresh_dots(template: list[Dot]) -> list[Dot]:
    """The same dots again (new objects, same values; g reset as delivered)."""
    return [Dot(d.name, d.path, d.size, d.cat, dust=d.dust, g=-1) for d in template]


def test_groups_matcher_matches_reference_on_random_tree(tmp_path):
    """More subfolders than MAX_GROUPS: the cap drops some, but a folder that
    holds a shown file must survive - exactly like the reference loop."""
    n = Loader.MAX_GROUPS + 11
    db, cloud, template = make_random_group_db(tmp_path, n, seed=20261202)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        # production matcher, run on one fresh dot set
        dots_a = fresh_dots(template)
        groups_a = Loader._groups(con, cloud, dots_a)
        # the reference loop over the very groups the production code produced
        dots_b = fresh_dots(template)
        keep_b = reference_tail(groups_a, dots_b)
        assert keep_b == groups_a                      # same keep decision
        for da, db_ in zip(dots_a, dots_b):
            assert da.path == db_.path
            assert da.g == db_.g, (da.path, da.g, db_.g)
    finally:
        con.close()
    # the cap really applied: kept groups = MAX_GROUPS + the held ones
    assert len(groups_a) <= Loader.MAX_GROUPS + n
    assert len(groups_a) > Loader.MAX_GROUPS           # at least one folder is held


def test_groups_matcher_matches_reference_small_tree(tmp_path):
    db, cloud, template = make_random_group_db(tmp_path, 5, seed=7)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        dots_a = fresh_dots(template)
        groups_a = Loader._groups(con, cloud, dots_a)
        dots_b = fresh_dots(template)
        reference_tail(groups_a, dots_b)
        for da, db_ in zip(dots_a, dots_b):
            assert da.g == db_.g
    finally:
        con.close()
    # every subfolder file landed in its own group, the loose files in none
    for d in dots_a:
        if d.path.startswith("C/d"):
            folder = d.path.rsplit("/", 1)[0]
            assert d.g == groups_a.index(next(g for g in groups_a if g.path == folder))
        else:
            assert d.g == -1


def test_groups_matcher_deterministic_across_runs(tmp_path):
    db, cloud, template = make_random_group_db(tmp_path, 9, seed=99)
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        first = Loader._groups(con, cloud, fresh_dots(template))
        second = Loader._groups(con, cloud, fresh_dots(template))
        assert [(g.path, g.bytes, g.files) for g in first] == \
               [(g.path, g.bytes, g.files) for g in second]
    finally:
        con.close()


# --------------------------------------------------------------------------- # #
# Loader._copy_payload: the snapshot copy a cache hit hands out                #
# --------------------------------------------------------------------------- #


def test_copy_payload_fresh_objects_shared_specks_reset_mutable_state():
    src = Dot("a.png", "p/a.png", 10, 0, dust=3, x=1.0, y=2.0, r=5.0, phase=0.5,
              specks=[(0.2, 1.0), (0.7, 2.0)], g=1)
    src.gone = "trash"
    src.px, src.py, src.vx, src.vy = 0.5, -0.5, 1.0, -1.0
    group = Group(7, "g", "p/g", 100, 2, x=3.0, y=4.0, r=9.0)
    dots, hull, groups = Loader._copy_payload([src], 42.0, [group])
    (d, g) = (dots[0], groups[0])
    assert d is not src and g is not group             # fresh objects per delivery
    assert (d.name, d.path, d.size, d.cat, d.dust, d.g) == ("a.png", "p/a.png", 10, 0, 3, 1)
    assert (d.x, d.y, d.r, d.phase) == (1.0, 2.0, 5.0, 0.5)
    assert d.specks is src.specks                      # read-only payload: shared on purpose
    assert d.gone == "" and (d.px, d.py, d.vx, d.vy) == (0.0, 0.0, 0.0, 0.0)
    assert (g.id, g.path, g.bytes, g.files) == (7, "p/g", 100, 2)
    assert (g.x, g.y, g.r) == (3.0, 4.0, 9.0)
    assert hull == 42.0
    # the source keeps its own state: the copy never writes back
    src.gone = "trash"
    assert d.gone == ""


# --------------------------------------------------------------------------- # #
# the bounded LRU delivery cache                                               #
# --------------------------------------------------------------------------- #


def delivery_signature(delivery) -> list:
    """The view-relevant state of a delivery, as plain values."""
    dots, hull, groups = delivery
    return [(d.name, d.path, d.size, d.cat, d.dust, d.g,
             round(d.x, 9), round(d.y, 9), round(d.r, 9), d.phase, len(d.specks))
            for d in dots] + [hull] + \
           [(g.id, g.path, g.bytes, g.files, round(g.x, 9), round(g.y, 9), round(g.r, 9))
            for g in groups]


def test_repeat_visit_is_replayed_from_cache_identically(harness):
    first = harness.run_job(harness.cloud("dir"), k=1)
    assert harness.loader._cache, "a finished delivery must be cached"
    second = harness.run_job(harness.cloud("dir"), k=1)
    assert delivery_signature(first) == delivery_signature(second)
    # fresh objects (the view may mutate its delivery), the specks shared
    assert first[0][0] is not second[0][0]
    for a, b in zip(first[0], second[0]):
        assert a.specks is b.specks
    for ga, gb in zip(first[2], second[2]):
        assert ga is not gb
        assert (ga.path, ga.bytes, ga.files) == (gb.path, gb.bytes, gb.files)


def test_view_mutations_of_one_delivery_never_reach_a_later_one(harness):
    dots1, _hull, _groups = harness.run_job(harness.cloud("dir"), k=1)
    victim = next(d for d in dots1 if d.dust == 0)
    victim.gone = "trash"
    victim.px, victim.py, victim.vx, victim.vy = 7.0, -7.0, 1.0, 2.0
    dots2, _hull2, _groups2 = harness.run_job(harness.cloud("dir"), k=1)
    same = next(d for d in dots2 if d.name == victim.name)
    assert same.gone == ""
    assert (same.px, same.py, same.vx, same.vy) == (0.0, 0.0, 0.0, 0.0)
    assert (same.x, same.y) == (victim.x, victim.y)    # geometry is the cached one
    # and the first delivery kept its own mutations (no aliasing either way)
    assert victim.gone == "trash"


def test_changed_folder_signature_is_a_cache_miss(harness):
    first = harness.run_job(harness.cloud("dir"), k=1)
    # a rescan changed the folder: the caller hands the loader new stats, so
    # the job key differs and the delivery is recomputed, not replayed
    _id, _p, _name, nbytes, nfiles, nfolders = harness.entry("F")
    stale = clouds.Cloud(_id, "F", "F", nbytes + 1, nfiles, nfolders, "dir")
    second = harness.run_job(stale, k=1)
    assert first[0][0] is not second[0][0]
    assert len(harness.loader._cache) == 2             # both signatures kept
    # and the unchanged one still replays
    third = harness.run_job(harness.cloud("dir"), k=1)
    assert delivery_signature(first) == delivery_signature(third)


def test_cache_budget_evicts_least_recently_used(harness, monkeypatch):
    # The dir cloud delivers 3 dots (one shown file + the two rest dust
    # circles); the loose cloud delivers 2.  A budget of 4 dots fits exactly
    # one of them.
    monkeypatch.setattr(clouds.Loader, "CACHE_MAX_DOTS", 4)
    dir_cloud = harness.cloud("dir")
    loose_cloud = harness.cloud("loose")
    first = harness.run_job(dir_cloud, k=1)
    assert len(first[0]) == 3
    assert len(harness.loader._cache) == 1
    harness.run_job(loose_cloud, k=2)                  # 3 + 2 > 4: evicts the dir entry
    assert harness.loader._cache_dots <= 4
    assert len(harness.loader._cache) == 1
    (key,) = iter(harness.loader._cache)
    assert key[0] == "loose"
    assert harness.loader._cache_dots == 2
    # the evicted folder is recomputed on the next visit ...
    again = harness.run_job(dir_cloud, k=1)
    (key,) = iter(harness.loader._cache)
    assert key[0] == "dir"                             # ... and pushes the loose one out
    assert len(again[0]) == 3
    # a recompute is not a replay: the deterministic geometry (positions,
    # radii, groups) comes out identical, only the RNG-driven phase differs
    geom = lambda dots: [(d.name, d.g, round(d.x, 9), round(d.y, 9), round(d.r, 9))
                         for d in dots]
    assert geom(again[0]) == geom(first[0])
    # ... and the LRU order follows usage, not insertion
    harness.run_job(loose_cloud, k=2)
    (key,) = iter(harness.loader._cache)
    assert key[0] == "loose"


def test_clear_cache_drops_every_entry(harness):
    harness.run_job(harness.cloud("dir"), k=1)
    harness.run_job(harness.cloud("loose"), k=2)
    assert len(harness.loader._cache) == 2
    harness.loader.clear_cache()
    assert harness.loader._cache == {} and harness.loader._cache_dots == 0
    # the next visit is a full recompute, not a replay
    harness.run_job(harness.cloud("dir"), k=1)
    assert len(harness.loader._cache) == 1


# --------------------------------------------------------------------------- # #
# the group's rest dust circle is packed and rides its group                   #
# --------------------------------------------------------------------------- #


def test_group_rest_dust_is_packed_inside_its_group(harness):
    """With k=1 the group's file is hidden: the group still grows a rest dust
    circle, which the inner pack must place inside the membrane and offset by
    the group position (a regression guard for the bucketed one-pass rework).
    """
    dots, hull, groups = harness.run_job(harness.cloud("dir"), k=1)
    assert [g.name for g in groups] == ["sub"]
    g = groups[0]
    by_name = {d.name: d for d in dots}
    assert set(by_name) == {"top.bin", "1 smaller files"}
    group_dust = [d for d in dots if d.dust and d.g == 0]
    cloud_dust = [d for d in dots if d.dust and d.g < 0]
    assert len(group_dust) == 1 and len(cloud_dust) == 1
    gd = group_dust[0]
    assert gd.size == 1 * MB and gd.dust == 1
    # a single member packs at the group centre, then rides the group's position
    assert close(gd.x, g.x, 1e-9) and close(gd.y, g.y, 1e-9)
    # the group really was placed off-origin (loose dust is the bigger circle)
    assert g.x > 0.0
    # the membrane covers the inner pack including the dust circle
    assert g.r >= gd.r * 1.03 - 1e-6
    assert g.r >= math.sqrt(1.0 / DENSITY) * world_radius(1 * MB, harness.total) - 1e-6
    assert_packed([g] + cloud_dust, hull)
    for d in dots:
        assert math.hypot(d.x, d.y) + d.r <= hull + 1e-6


# --------------------------------------------------------------------------- # #
# Loader.stop ends the worker thread                                           #
# --------------------------------------------------------------------------- #


def test_stop_ends_the_loader_thread(harness):
    assert harness.loader.is_alive()
    harness.loader.stop()
    harness.loader.join(timeout=5)
    assert not harness.loader.is_alive()
    harness.loader.stop()
    harness.loader.join(timeout=5)


def test_loader_explicitly_closes_its_connection(tmp_path, monkeypatch):
    db = tmp_path / "loader.sqlite"
    root = tmp_path / "root"
    root.mkdir()
    scan(str(root), str(db)).close()
    opened = []
    closed = []
    connect = sqlite3.connect

    class TrackedConnection(sqlite3.Connection):
        def close(self):
            closed.append(self)
            super().close()

    def tracked_connect(*args, **kwargs):
        con = connect(*args, **kwargs, factory=TrackedConnection)
        opened.append(con)
        return con

    monkeypatch.setattr(sqlite3, "connect", tracked_connect)
    loader = Loader(str(db), queue.Queue())
    loader.start()
    loader.stop()
    loader.join(timeout=5)
    assert not loader.is_alive()
    assert len(opened) == 1 and closed == opened


def test_cached_growing_cloud_settles_homes_for_its_generation(harness):
    for generation in range(2):
        cloud = harness.cloud()
        cloud.pack = 1
        neighbor = clouds.Cloud(None, "other", "", 1, 0, 0, "dir", pack=2)
        harness.loader.gen = generation
        harness.loader.scene = [cloud, neighbor]
        _, hull, _ = harness.run_job(cloud, 10)
        assert hull > cloud.pack
        assert harness.loader.take_homes(generation - 1, 0) is None
        homes = harness.loader.take_homes(generation, 0)
        assert homes and math.dist(*homes) >= hull + neighbor.pack - 1e-6


def _cached_folders(loader) -> set:
    while True:
        try:
            return {key[8] for key in tuple(loader._cache)}
        except RuntimeError:       # the loader thread grew the cache meanwhile
            continue


def test_idle_loader_prefetches_subfolder_cells_so_a_click_hits_the_cache(harness):
    import time
    from duplitree.ui.cloud_loader import read_folder
    root_id = harness.con.execute("SELECT parent_id FROM entries WHERE id = ?",
                                  (harness.folder_id,)).fetchone()[0]
    root = read_folder(harness.con, root_id, "R", clouds.MAX_CLOUDS)
    assert any(c.id == harness.folder_id for c in root.clouds)
    loader = harness.loader
    loader.scene = root.clouds
    loader.jobs.put((loader.gen, 0, root.clouds[0], 4, root.row[4], root_id))
    harness.out.get(timeout=30)
    deadline = time.monotonic() + 20
    while harness.folder_id not in _cached_folders(loader) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert harness.folder_id in _cached_folders(loader), "the subfolder F was never prefetched"
    time.sleep(0.5)                # let the prefetch of F's clouds finish
    before = len(loader._cache)
    # Going into F: open_folder's jobs for F's clouds are all cache hits now.
    sub = read_folder(harness.con, harness.folder_id, "R", clouds.MAX_CLOUDS)
    total = sub.row[4]
    loader.gen += 1
    for i, c in enumerate(sub.clouds):
        k = max(4, min(220, int(clouds.FILE_BUDGET * c.bytes / max(total, 1)) + 4))
        loader.jobs.put((loader.gen, i, c, k, total, harness.folder_id))
        assert harness.out.get(timeout=30)[0] == loader.gen
    assert len(loader._cache) == before
