import pytest

from duplitree.plan import Operation, Plan
from duplitree.snapshot import scan
from duplitree.vtree import build


@pytest.fixture()
def snap(tmp_path):
    root = tmp_path / "root"
    (root / "A" / "sub").mkdir(parents=True)
    (root / "A" / "a.txt").write_bytes(b"aaaa")
    (root / "A" / "sub" / "s.txt").write_bytes(b"ss")
    (root / "B").mkdir()
    (root / "B" / "b.txt").write_bytes(b"bbb")
    (root / "Prüfstatik  Wolber").mkdir()
    (root / "Prüfstatik  Wolber" / "x.pdf").write_bytes(b"x")
    (root / "top.txt").write_bytes(b"t")
    s = scan(str(root), str(tmp_path / "s.sqlite"))
    yield s
    s.close()


def make_plan(*ops):
    plan = Plan()
    for op in ops:
        plan.add(op)
    return plan


def names(node):
    return [c.name for c in node.sorted_children()]


def test_empty_plan_mirrors_snapshot(snap):
    vt = build(snap, Plan())
    assert names(vt.old) == names(vt.new) == ["A", "B", "Prüfstatik  Wolber", "top.txt"]
    assert vt.new.files == 5 and vt.new.subfolders == 4 and vt.new.bytes == 11
    assert not vt.new.changed and not vt.old.changed
    assert vt.mapping("A/sub/s.txt") == "A/sub/s.txt"


def test_move_folder_maps_descendants(snap):
    op = Operation("move", "A", "B/A2")
    vt = build(snap, make_plan(op))
    assert vt.find_new("A") is None
    moved = vt.find_new("b/a2")                          # case-insensitive lookup
    assert "moved_in" in moved.marks and moved.origin == "A"
    assert "moved_out" in vt.find_old("A").marks
    assert vt.mapping("A/sub/s.txt") == "B/A2/sub/s.txt"
    assert vt.origin("B/A2/a.txt") == "A/a.txt"
    assert vt.find_new("B").files == 3 and vt.find_new("B").bytes == 9
    assert vt.new.changed and vt.find_new("B").changed and not vt.find_new("Prüfstatik  Wolber").changed


def test_move_into_ghost_parents(snap):
    vt = build(snap, make_plan(Operation("move", "top.txt", "Neu/Tief/top.txt")))
    assert "ghost" in vt.find_new("Neu").marks and "ghost" in vt.find_new("Neu/Tief").marks
    assert vt.find_new("Neu").entry_id is None
    assert vt.mapping("top.txt") == "Neu/Tief/top.txt"


def test_mkdir_then_move_into_it(snap):
    vt = build(snap, make_plan(Operation("mkdir", "C"), Operation("move", "B/b.txt", "C/b.txt")))
    assert "ghost" in vt.find_new("C").marks
    assert vt.find_new("C/b.txt") is not None and not vt.conflicts


def test_rename_and_case_only_rename(snap):
    vt = build(snap, make_plan(Operation("rename", "A", "Alpha"), Operation("rename", "B", "b")))
    assert vt.find_new("Alpha").name == "Alpha" and "renamed" in vt.find_new("Alpha").marks
    assert vt.find_new("B").name == "b" and "renamed" in vt.find_old("B").marks
    assert not vt.conflicts


def test_case_only_rename_with_differently_spelled_src(snap):
    vt = build(snap, make_plan(Operation("rename", "top.txt", "Top.txt"),
                               Operation("rename", "top.txt", "top.txt")))
    assert vt.find_new("top.txt").name == "top.txt" and not vt.conflicts


def test_move_then_rename_moved_item(snap):
    vt = build(snap, make_plan(Operation("move", "top.txt", "B/top.txt"),
                               Operation("rename", "B/top.txt", "oben.txt")))
    assert vt.mapping("top.txt") == "B/oben.txt"


def test_remove(snap):
    vt = build(snap, make_plan(Operation("remove", "A")))
    assert vt.find_new("A") is None
    assert vt.mapping("A/a.txt") is None
    assert "removed" in vt.find_old("A").marks
    assert vt.new.files == 3


def test_copy(snap):
    vt = build(snap, make_plan(Operation("copy", "A", "B/A")))
    assert vt.find_new("A") is not None
    copy = vt.find_new("B/A/sub/s.txt")
    assert copy is not None and copy.origin is None
    assert "copied" in vt.find_new("B/A").marks
    assert vt.mapping("A/sub/s.txt") == "A/sub/s.txt"


def test_merge_folder_with_clash(snap, tmp_path):
    root = tmp_path / "m"
    (root / "X" / "same").mkdir(parents=True)
    (root / "X" / "same" / "x1.txt").write_bytes(b"1")
    (root / "X" / "dup.txt").write_bytes(b"x")
    (root / "X" / "only.txt").write_bytes(b"o")
    (root / "Y" / "same").mkdir(parents=True)
    (root / "Y" / "same" / "y1.txt").write_bytes(b"2")
    (root / "Y" / "dup.txt").write_bytes(b"y")
    with scan(str(root), str(tmp_path / "m.sqlite")) as s:
        op = Operation("merge_folder", "X", "Y")
        vt = build(s, make_plan(op))
    assert names(vt.find_new("Y/same")) == ["x1.txt", "y1.txt"]
    assert vt.find_new("Y/only.txt") is not None
    assert names(vt.find_new("X")) == ["dup.txt"]            # clash stays behind
    assert [c.op_id for c in vt.conflicts] == [op.id]
    assert "conflict" in vt.find_new("X/dup.txt").marks
    assert "merged" in vt.find_new("Y").marks and "merged_away" in vt.find_old("X").marks


def test_merge_without_clash_removes_source(snap):
    vt = build(snap, make_plan(Operation("merge_folder", "A", "B")))
    assert vt.find_new("A") is None
    assert names(vt.find_new("B")) == ["sub", "a.txt", "b.txt"]


@pytest.mark.parametrize("op, message", [
    (Operation("move", "missing.txt", "B/m.txt"), "source does not exist"),
    (Operation("move", "top.txt", "B/b.txt"), "target already exists"),
    (Operation("move", "A", "A/sub/A"), "target is inside the source"),
    (Operation("move", "B/b.txt", "top.txt/inner/b.txt"), "a file blocks the target folder"),
    (Operation("mkdir", "A"), "folder already exists"),
    (Operation("merge_folder", "top.txt", "B"), "merge needs two folders"),
    (Operation("merge_folder", "A", "A/sub"), "merge folders must not contain each other"),
])
def test_conflicts_never_raise(snap, op, message):
    vt = build(snap, make_plan(op))
    assert [(c.op_id, c.message) for c in vt.conflicts] == [(op.id, message)]
    assert vt.new.files == 5


@pytest.mark.parametrize("op", [
    Operation("move", "A", "A/sub/neu/A"),
    Operation("move", "B/b.txt", "top.txt/neu/b.txt"),
    Operation("merge_folder", "A", "A/neu/ziel"),
    Operation("mkdir", "top.txt/neu"),
])
def test_rejected_op_leaves_no_ghost_folders(snap, op):
    vt = build(snap, make_plan(op))
    assert len(vt.conflicts) == 1
    assert not any("ghost" in n.marks for n in vt.new.walk())
    assert vt.new.subfolders == 4


def test_load_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "dup.json"
    op = Operation("remove", "A").to_dict()
    path.write_text('{"version": 1, "ops": [%s, %s]}' % ((__import__("json").dumps(op),) * 2),
                    encoding="utf-8")
    with pytest.raises(ValueError):
        Plan.load(path)


def test_status_filtering(snap):
    accepted = Operation("move", "top.txt", "B/top.txt", status="accepted")
    proposed = Operation("remove", "A")
    rejected = Operation("remove", "B", status="rejected")
    plan = make_plan(accepted, proposed, rejected)
    assert build(snap, plan).find_new("A") is None
    vt = build(snap, plan, include_proposed=False)
    assert vt.find_new("A") is not None and vt.find_new("B/top.txt") is not None
    assert vt.find_new("B") is not None


# ---------------------------------------------------------------------- #
# rejected ops: exact state, not only counts                             #
# ---------------------------------------------------------------------- #

def _tree_view(tree):
    """A deterministic view of a tree: path -> (size, entry id, origin,
    recursive totals) for every node."""
    return {
        n.path: (n.size, n.entry_id, n.origin, n.files, n.subfolders,
                 n.bytes)
        for n in tree.walk()
    }


def test_rejected_ops_leave_exact_paths_origins_and_marks(snap):
    """Rejected operations must not corrupt the trees: the exact paths,
    sizes, entry ids, origins and recursive totals of both trees stay
    as they were before the plan, the mapping of every old path still
    resolves to itself, and the only mark a node may gain is
    ``conflict``.
    """
    baseline = build(snap, Plan())
    rejected = [
        Operation("move", "missing.txt", "B/m.txt"),
        Operation("move", "top.txt", "B/b.txt"),
        Operation("move", "A", "A/sub/A"),
        Operation("move", "B/b.txt", "top.txt/inner/b.txt"),
        Operation("mkdir", "A"),
        Operation("merge_folder", "top.txt", "B"),
        Operation("merge_folder", "A", "A/sub"),
    ]
    expected_messages = [
        "source does not exist",
        "target already exists",
        "target is inside the source",
        "a file blocks the target folder",
        "folder already exists",
        "merge needs two folders",
        "merge folders must not contain each other",
    ]
    vt = build(snap, make_plan(*rejected))
    assert [(c.op_id, c.message) for c in vt.conflicts] == [
        (op.id, message) for op, message in zip(rejected, expected_messages)
    ]
    # exact shape of both trees: paths, sizes, ids, origins, totals
    assert _tree_view(vt.old) == _tree_view(baseline.old)
    assert _tree_view(vt.new) == _tree_view(baseline.new)
    # the only mark any node may gain is the conflict mark
    for base, now in ((baseline.old, vt.old), (baseline.new, vt.new)):
        base_marks = {n.path: set(n.marks) for n in base.walk()}
        for n in now.walk():
            assert n.marks - base_marks[n.path] <= {"conflict"}, n.path
    # the mapping of every old path still resolves to itself
    for n in baseline.new.walk():
        assert vt.mapping(n.origin) == n.origin


# ---------------------------------------------------------------------- #
# Unicode casefold collisions and scale                                  #
# ---------------------------------------------------------------------- #

def test_casefold_colliding_names_resolve_to_one_node(tmp_path):
    """Sibling names that collide under ``casefold`` but are distinct
    entries (Straße/STRASSE, Ǆ/ǅ, äÄ/ÄÄ) must not break the virtual
    tree: every casefold-equivalent spelling resolves to the very same
    node, and building raises no conflict for them.
    """
    root = tmp_path / "cf"
    root.mkdir()
    (root / "Straße").mkdir()
    (root / "STRASSE").mkdir()
    (root / "Straße" / "a.txt").write_bytes(b"aaaa")
    (root / "STRASSE" / "b.txt").write_bytes(b"bbbb")
    (root / "Ǆ.txt").write_bytes(b"dz")
    (root / "ǅ.txt").write_bytes(b"Dz")
    (root / "äÄ.txt").write_bytes(b"ae")
    (root / "ÄÄ.txt").write_bytes(b"AE")
    with scan(str(root), str(tmp_path / "cf.sqlite")) as s:
        vt = build(s, Plan())

    assert not vt.conflicts
    for spellings in (
        ("Straße", "STRASSE", "strasse"),
        ("Ǆ.txt", "ǅ.txt"),
        ("äÄ.txt", "ÄÄ.txt"),
    ):
        node = vt.find_new(spellings[0])
        assert node is not None, spellings
        for other in spellings[1:]:
            assert vt.find_new(other) is node, (other, spellings)
    street = vt.find_new("Straße")
    assert street.name in ("Straße", "STRASSE")
    # the root keeps at most one node per casefold key
    kids = vt.new.sorted_children()
    assert len(kids) == len({n.name.casefold() for n in kids}) == 3
    # totals count exactly one member of each colliding pair
    assert vt.new.files == 3
    assert vt.new.subfolders == 1
    assert vt.new.bytes == 8


def test_large_tree_round_trip_via_public_build(tmp_path):
    """A 5,000-node tree (a 300-deep chain plus wide folders) builds
    without recursion errors and round-trips: an empty plan mirrors the
    snapshot exactly, every path maps to itself, the deep chain is
    reachable, and an accepted plan still resolves deep and wide paths.
    """
    root = tmp_path / "big"
    root.mkdir()
    deep = root
    deep_parts: list[str] = []
    for i in range(300):
        deep = deep / f"d{i:03d}"
        deep.mkdir()
        (deep / "f.txt").write_bytes(b"x" * (i % 7 + 1))
        deep_parts.append(f"d{i:03d}")
    deep_path = "/".join(deep_parts)
    # 439 wide folders with 9 files each plus 9 files directly in the
    # root complete exactly 5,000 nodes:
    # 1 root + 300 chain folders + 300 chain files + 439 * 10 + 9
    for w in range(439):
        folder = root / f"w{w:03d}"
        folder.mkdir()
        for i in range(9):
            (folder / f"file{i}.txt").write_bytes(b"y" * 3)
    for i in range(9):
        (root / f"r{i}.txt").write_bytes(b"y" * 3)

    with scan(str(root), str(tmp_path / "big.sqlite")) as s:
        entries = s.iter_entries()
        assert len(entries) == 5000

        empty = build(s, Plan())
        assert empty.new.files == 300 + 439 * 9 + 9
        assert empty.new.subfolders == 300 + 439
        assert empty.new.bytes == (
            sum(i % 7 + 1 for i in range(300)) + 439 * 9 * 3 + 9 * 3
        )
        assert not empty.new.changed and not empty.old.changed
        assert not empty.conflicts
        # every snapshot path maps to itself, in both directions
        for e in entries:
            assert empty.mapping(e.path) == e.path
            assert empty.origin(e.path) == e.path
        # the 300-deep chain stays reachable through the public tree
        leaf = empty.find_new(deep_path + "/f.txt")
        assert leaf is not None
        assert leaf.size == 299 % 7 + 1
        assert leaf.origin == deep_path + "/f.txt"

        # an accepted plan still resolves on the large tree
        plan = Plan()
        plan.add(Operation("move", "w000", "w001/w000",
                           status="accepted"))
        vt = build(s, plan)
        assert not vt.conflicts
        assert vt.mapping("w000/file0.txt") == "w001/w000/file0.txt"
        assert vt.origin(deep_path + "/f.txt") == deep_path + "/f.txt"
        assert vt.new.files == 300 + 439 * 9 + 9
