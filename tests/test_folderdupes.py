"""Tests for the duplicate folder finder (duplitree.folderdupes).

All trees are built in pytest's ``tmp_path``; the finder only reads the
scanned files and never modifies them.
"""

from __future__ import annotations

import time

import pytest

from duplitree.dupes import find_duplicates
from duplitree.folderdupes import find_folder_duplicates, match_children
from duplitree.snapshot import scan


def make_snapshot(tmp_path, spec):
    """Build ``{relative path: bytes}`` under tmp_path, scan it, and return
    ``(root, snapshot)``."""
    root = tmp_path / "root"
    root.mkdir()
    for rel, data in spec.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root, scan(str(root), str(tmp_path / "snapshot.sqlite"))


def match_pairs(matches):
    """Set of the reported ``(a, b)`` folder path pairs."""
    return {(match.a, match.b) for match in matches}


# ---------------------------------------------------------------------- #
# matching                                                               #
# ---------------------------------------------------------------------- #


def test_exact_copy_with_renamed_files_is_identical(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "Projekt/Bericht.txt": b"quarterly report",
            "Projekt/Daten.csv": b"1,2,3",
            "Projekt/Bilder/logo.png": b"PNGDATA",
            # Same files, different names (and subfolder name).
            "Projekt - Kopie/Absatz.txt": b"quarterly report",
            "Projekt - Kopie/tabelle.csv": b"1,2,3",
            "Projekt - Kopie/Grafik/logo.png": b"PNGDATA",
            "Unrelated/other.txt": b"totally different content here",
        },
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        matches = find_folder_duplicates(snap, dupes)
    finally:
        snap.close()
    assert len(matches) == 1
    match = matches[0]
    assert (match.a, match.b) == ("Projekt", "Projekt - Kopie")
    assert match.identical is True
    assert match.similarity == pytest.approx(1.0)
    assert match.shared_bytes == 16 + 5 + 7
    assert match.only_a == 0 and match.only_b == 0


def test_ninety_percent_copy_with_one_extra_file(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "src/one.bin": b"a" * 90,
            "src/two.bin": b"b" * 90,
            "copy/one.bin": b"a" * 90,
            "copy/two.bin": b"b" * 90,
            "copy/extra.bin": b"c" * 10,  # only on the copy side
        },
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        matches = find_folder_duplicates(snap, dupes)
    finally:
        snap.close()
    assert len(matches) == 1
    match = matches[0]
    assert (match.a, match.b) == ("copy", "src")
    assert match.identical is False
    assert match.similarity == pytest.approx(180 / 190)
    assert match.shared_bytes == 180
    assert match.only_a == 1 and match.only_b == 0


def test_pairs_below_min_similarity_are_not_reported(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "part/one.bin": b"a" * 90,
            "part/two.bin": b"b" * 90,
            "part2/one.bin": b"a" * 90,
            "part2/two.bin": b"c" * 90,  # different content
            "part2/three.bin": b"d" * 90,
        },
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        matches = find_folder_duplicates(snap, dupes)
    finally:
        snap.close()
    # part ~ part2 shares 90 of 270 bytes (0.33) < min_similarity.
    assert matches == []


def test_unrelated_folders_are_not_matched(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "alpha/one.txt": b"alpha data one",
            "alpha/two.txt": b"alpha data two",
            "beta/one.txt": b"beta data one",
            "beta/two.txt": b"beta data two",
            # Each of the four files has a twin, so every content below is
            # "known" (no unique tokens), yet no two folders resemble each
            # other.
            "twin/one.txt": b"alpha data one",
            "twin/two.txt": b"alpha data two",
            "twin/one2.txt": b"beta data one",
            "twin/two2.txt": b"beta data two",
        },
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        matches = find_folder_duplicates(snap, dupes)
    finally:
        snap.close()
    assert matches == []


# ---------------------------------------------------------------------- #
# nesting and ancestry                                                   #
# ---------------------------------------------------------------------- #


def test_nested_copies_report_only_the_top_level(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            # A and B are copies (B carries one extra file); C and D are
            # exact copies of B.  The subfolders hold enough files to be
            # candidates themselves (A/sub ~ B/sub would score 1.0), so
            # only the top-most suppression can keep them out.
            "A/one.txt": b"one one one",
            "A/sub/two.txt": b"two two two",
            "A/sub/three.txt": b"three three three",
            "A/deep/three.bin": b"x" * 100,
            "B/one.txt": b"one one one",
            "B/sub/two.txt": b"two two two",
            "B/sub/three.txt": b"three three three",
            "B/deep/three.bin": b"x" * 100,
            "B/extra.txt": b"only in B",
            "C/one.txt": b"one one one",
            "C/sub/two.txt": b"two two two",
            "C/sub/three.txt": b"three three three",
            "C/deep/three.bin": b"x" * 100,
            "C/extra.txt": b"only in B",
            "D/one.txt": b"one one one",
            "D/sub/two.txt": b"two two two",
            "D/sub/three.txt": b"three three three",
            "D/deep/three.bin": b"x" * 100,
            "D/extra.txt": b"only in B",
        },
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        matches = find_folder_duplicates(snap, dupes)
    finally:
        snap.close()
    # Every top-level pair is a match (A resembles B/C/D at 133/142);
    # none of the "A/sub"-style subfolder matches survive.
    assert match_pairs(matches) == {
        ("A", "B"), ("A", "C"), ("A", "D"),
        ("B", "C"), ("B", "D"), ("C", "D"),
    }
    assert not any("/" in match.a or "/" in match.b for match in matches)
    # B, C and D hold the same multiset of content; A is missing the
    # extra file, so the pairs involving A are not identical.
    triple = {"B", "C", "D"}
    assert all(
        match.identical
        for match in matches
        if match.a in triple and match.b in triple
    )
    assert all(
        not match.identical
        for match in matches
        if "A" in (match.a, match.b)
    )


def test_no_ancestor_or_descendant_matches(tmp_path):
    # "big" is 80 of 90 bytes in its subtree "big/inner", so big ~
    # big/inner scores 0.889 - above min_similarity; only the
    # ancestor/descendant guard can keep it out (still absent at
    # min_similarity=0.6).
    root, snap = make_snapshot(
        tmp_path,
        {
            "big/inner/a.bin": b"a" * 40,
            "big/inner/b.bin": b"b" * 40,
            "big/extra.bin": b"z" * 10,
            "mirror/inner/a.bin": b"a" * 40,
            "mirror/inner/b.bin": b"b" * 40,
            "mirror/extra.bin": b"z" * 10,
        },
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        matches = find_folder_duplicates(snap, dupes)
        relaxed = find_folder_duplicates(snap, dupes, min_similarity=0.6)
    finally:
        snap.close()
    for match in matches:
        # Never an ancestor or descendant pair.
        assert not match.a.startswith(match.b + "/")
        assert not match.b.startswith(match.a + "/")
    # big ~ mirror is the true copy; the cross-branch pairs score 0.889
    # too (mirror/inner is 80 of big's 90 bytes).  The subtree pair
    # big/inner ~ mirror/inner is hidden below big ~ mirror.
    assert match_pairs(matches) == {
        ("big", "mirror"),
        ("big", "mirror/inner"),
        ("big/inner", "mirror"),
    }
    # Relaxing the threshold does not bring the ancestor pair back.
    assert match_pairs(relaxed) == match_pairs(matches)


def test_folder_with_a_single_file_is_not_a_candidate(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "one/only.txt": b"lone file content",
            "two/only.txt": b"lone file content",
            "three/one.txt": b"shared",
            "three/two.txt": b"shared",
            "four/one.txt": b"shared",
            "four/two.txt": b"shared",
        },
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        matches = find_folder_duplicates(snap, dupes, min_files=2)
        relaxed = find_duplicates(snap, cache=False)
        loose = find_folder_duplicates(snap, relaxed, min_files=1)
    finally:
        snap.close()
    # ("four", "three") is the normalized order: "four" < "three" in
    # casefold order.
    assert match_pairs(matches) == {("four", "three")}
    # With min_files=1 the identical single-file pair is reported too.
    assert match_pairs(loose) == {("one", "two"), ("four", "three")}


# ---------------------------------------------------------------------- #
# special names                                                          #
# ---------------------------------------------------------------------- #


def test_umlaut_and_space_names_are_matched(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {
            "F\u00e4rbe  Projekt/Bericht 1.txt": b"content with umlauts",
            "F\u00e4rbe  Projekt/Daten.csv": b"1,2,3",
            "Faerbe-Kopie/Bericht 1.txt": b"content with umlauts",
            "Faerbe-Kopie/Daten.csv": b"1,2,3",
            "Uml\u00e4ute/Gr\u00f6\u00dfe.txt": b"unique umlaut content",
        },
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        matches = find_folder_duplicates(snap, dupes)
    finally:
        snap.close()
    assert len(matches) == 1
    match = matches[0]
    assert {match.a, match.b} == {"F\u00e4rbe  Projekt", "Faerbe-Kopie"}
    assert match.identical is True
    assert match.similarity == pytest.approx(1.0)


# ---------------------------------------------------------------------- #
# match_children                                                         #
# ---------------------------------------------------------------------- #


def test_match_children_pairs_files_by_status(tmp_path):
    spec = {
        "P/a.txt": b"same a",
        "P/b.txt": b"same b",
        "P/c1.txt": b"twin c",
        "P/c2.txt": b"twin c",
        "P/only-a.txt": b"stays on the left",
        "K/a.txt": b"same a",
        "K/b.txt": b"same b",
        "K/c.txt": b"twin c",
        "K/only-b.txt": b"stays on the right",
    }
    root, snap = make_snapshot(tmp_path, spec)
    try:
        dupes = find_duplicates(snap, cache=False)
        rows = match_children(snap, dupes, "P", "K")
    finally:
        snap.close()
    # "same" first (the twin group has the most copies), then the
    # single-side groups, "only_a" before "only_b".  The second twin row
    # is padded (K holds one copy less), so from its two paths it is
    # "only_a", not "same".
    assert rows == [
        ("P/c1.txt", "K/c.txt", "same"),
        ("P/c2.txt", None, "only_a"),
        ("P/a.txt", "K/a.txt", "same"),
        ("P/b.txt", "K/b.txt", "same"),
        ("P/only-a.txt", None, "only_a"),
        (None, "K/only-b.txt", "only_b"),
    ]


def test_match_children_unknown_folder_is_rejected(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {"P/a.txt": b"x", "P/b.txt": b"y", "K/a.txt": b"x", "K/b.txt": b"y"},
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        with pytest.raises(ValueError, match="not a folder"):
            match_children(snap, dupes, "P", "missing")
        with pytest.raises(ValueError, match="itself"):
            match_children(snap, dupes, "P", "P")
    finally:
        snap.close()


def test_match_children_accepts_backslash_folder_paths(tmp_path):
    # by_path accepts backslash separators; the descendant collection
    # must run on the canonical forward-slash paths and still find every
    # file below the nested folders.
    root, snap = make_snapshot(
        tmp_path,
        {
            "P/sub/one.txt": b"same one",
            "P/sub/two.txt": b"left only",
            "K/sub/one.txt": b"same one",
            "K/sub/three.txt": b"right only",
        },
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        rows = match_children(snap, dupes, "P\\sub", "K\\sub")
    finally:
        snap.close()
    assert rows == [
        ("P/sub/one.txt", "K/sub/one.txt", "same"),
        ("P/sub/two.txt", None, "only_a"),
        (None, "K/sub/three.txt", "only_b"),
    ]


def test_match_children_same_folder_with_mixed_separators_is_rejected(tmp_path):
    root, snap = make_snapshot(
        tmp_path,
        {"P/sub/one.txt": b"x", "P/sub/two.txt": b"y", "K/a.txt": b"z"},
    )
    try:
        dupes = find_duplicates(snap, cache=False)
        # "P/sub" and "P\\sub" resolve to the very same folder
        with pytest.raises(ValueError, match="itself"):
            match_children(snap, dupes, "P/sub", "P\\sub")
    finally:
        snap.close()


# ---------------------------------------------------------------------- #
# speed                                                                  #
# ---------------------------------------------------------------------- #


@pytest.mark.slow
def test_two_thousand_folders_are_found_quickly(tmp_path):
    # 10 groups of 60 folders share 10 group files each; one global file
    # sits in all 2000 folders (its digest is over-common and must not
    # explode the candidate-pair count); every folder has a unique file.
    root = tmp_path / "root"
    root.mkdir()
    for i in range(2000):
        folder = root / ("folder_%04d" % i)
        folder.mkdir()
        (folder / "common.bin").write_bytes(b"GLOBAL")
        (folder / ("u_%04d.bin" % i)).write_bytes(b"u%d" % i)
        if i < 600:
            group = i // 60
            for k in range(10):
                (folder / ("g%02d_%d.bin" % (group, k))).write_bytes(
                    b"G%d-%d" % (group, k)
                )
    snap = scan(str(root), str(tmp_path / "snapshot.sqlite"))
    dupes = find_duplicates(snap, cache=False)
    start = time.perf_counter()
    try:
        matches = find_folder_duplicates(snap, dupes)
    finally:
        elapsed = time.perf_counter() - start
        snap.close()
    assert elapsed < 5.0, f"took {elapsed:.2f} s"

    def group_of(folder: str) -> int | None:
        number = int(folder.split("_")[1])
        return number // 60 if number < 600 else None

    # Exactly the pairs inside one group match (group files + the global
    # one); folders of different groups share only the over-common global
    # file and never become candidates.
    assert len(matches) == 10 * (60 * 59 // 2)
    assert all(not match.identical for match in matches)
    assert ("folder_0000", "folder_0001") in match_pairs(matches)
    for match in matches:
        assert group_of(match.a) == group_of(match.b) is not None


def test_small_group_counts_are_exact(tmp_path):
    # Small exact-count counterpart of the slow 2000-folder benchmark:
    # 3 groups of 6 folders share 10 group files each, one global file
    # sits in every folder, and every folder has a unique file.  The
    # similarity of two folders from the same group stays above the
    # default minimum (the 10 group files dominate over the unique one).
    root = tmp_path / "root"
    root.mkdir()
    for i in range(18):
        folder = root / ("folder_%04d" % i)
        folder.mkdir()
        (folder / "common.bin").write_bytes(b"GLOBAL")
        (folder / ("u_%04d.bin" % i)).write_bytes(b"u%d" % i)
        group = i // 6
        for k in range(10):
            (folder / ("g%02d_%d.bin" % (group, k))).write_bytes(
                b"G%d-%d" % (group, k)
            )
    snap = scan(str(root), str(tmp_path / "snapshot.sqlite"))
    dupes = find_duplicates(snap, cache=False)
    try:
        matches = find_folder_duplicates(snap, dupes)
    finally:
        snap.close()

    def group_of(folder: str) -> int:
        return int(folder.split("_")[1]) // 6

    # Exactly the pairs inside one group match (3 groups of 6 folders);
    # cross-group pairs share only the global file and fall below the
    # similarity minimum.
    assert len(matches) == 3 * (6 * 5 // 2)
    assert all(not match.identical for match in matches)
    assert ("folder_0000", "folder_0001") in match_pairs(matches)
    for match in matches:
        assert group_of(match.a) == group_of(match.b)
