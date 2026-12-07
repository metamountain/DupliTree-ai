"""Tests for similar-name detection (duplitree.similar)."""

from __future__ import annotations

import time

import pytest

from duplitree.similar import (
    find_similar_files,
    find_similar_folders,
    normalize_name,
)
from duplitree.snapshot import scan


@pytest.fixture()
def snap(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    # Umlaut variants, copy markers and dates in folder names ...
    for name in ("F\u00e4rbe", "Faerbe", "Projekt", "PROJEKT - Kopie",
                 "projekt_alt 2019-05-01", "Archiv",
                 "Zahlen", "Tiere", "Musik"):
        (root / name).mkdir()
    (root / "Dokumente").mkdir()
    # ... and in file names: copy markers and dates in front of the
    # extension, version numbers, and unrelated names.
    docs = root / "Dokumente"
    for name in ("Plan.pdf", "Plan - Kopie.pdf", "Plan (1).pdf",
                 "Kopie von Plan.pdf", "Bericht v2.pdf", "Bericht v3.pdf",
                 "Stand 2019-05-01.txt", "Stand 20190501.txt",
                 "Notizen.txt"):
        (docs / name).write_bytes(b"x")
    # The same name in another folder must never form a pair.
    (root / "Archiv" / "Plan.pdf").write_bytes(b"y")
    s = scan(str(root), str(tmp_path / "s.sqlite"))
    yield s
    s.close()


def pair_set(results):
    return {frozenset((pair.a, pair.b)) for pair in results}


# ---------------------------------------------------------------------- #
# normalize_name                                                         #
# ---------------------------------------------------------------------- #


def test_normalize_name_separates_stem_from_extension():
    # Copy markers sit in front of the extension, so the stem has to be
    # compared without it: both spellings collapse onto "plan".
    assert normalize_name("Plan.pdf") == "plan"
    assert normalize_name("Plan - Kopie.pdf") == "plan"
    assert normalize_name("Plan (1).pdf") == "plan"
    assert normalize_name("Kopie von Plan.pdf") == "plan"
    assert normalize_name("Plan - Kopie  (1).pdf") == "plan"


def test_normalize_name_umlaut_variants():
    assert normalize_name("F\u00e4rbe") == normalize_name("Faerbe") == "farbe"
    assert normalize_name("Stra\u00dfe") == normalize_name("Strasse")


def test_normalize_name_dates_before_copy_markers():
    # The marker in front of the date must not hide behind it ...
    assert normalize_name("projekt_alt 2019-05-01") == "projekt"
    # ... and a date behind the marker must not hide the marker.
    assert normalize_name("projekt 2019-05-01_alt") == "projekt"
    # Both date spellings collapse identically, extension included.
    assert (normalize_name("Stand 2019-05-01.txt")
            == normalize_name("Stand 20190501.txt") == "stand")
    # A leading dot marks a hidden file, not an extension.
    assert normalize_name(".gitignore") == normalize_name("gitignore")


# ---------------------------------------------------------------------- #
# find_similar_folders                                                   #
# ---------------------------------------------------------------------- #


def test_folders_with_umlaut_and_copy_marker_variants_match(snap):
    pairs = find_similar_folders(snap)
    found = pair_set(pairs)

    assert frozenset(("Faerbe", "F\u00e4rbe")) in found
    assert frozenset(("Projekt", "PROJEKT - Kopie")) in found
    # The date must be stripped before the "_alt" marker is checked.
    assert frozenset(("Projekt", "projekt_alt 2019-05-01")) in found
    assert (frozenset(("PROJEKT - Kopie", "projekt_alt 2019-05-01"))
            in found)
    # Every match above is an exact match after normalization, and no
    # unrelated folder (Archiv, Zahlen, Tiere, Musik, Dokumente) pairs.
    assert len(pairs) == 4
    assert all(pair.score == 1.0 for pair in pairs)


def test_unrelated_folder_names_do_not_match(snap):
    unrelated = {"Archiv", "Zahlen", "Tiere", "Musik", "Dokumente"}
    # Even with no threshold at all, unrelated names generate no pair:
    # they share neither name, prefix bucket, nor token.
    for pair in find_similar_folders(snap, threshold=0.0):
        assert not {pair.a, pair.b} <= unrelated
    # The umlaut variants must not leak into the unrelated set either.
    assert normalize_name("Zahlen") != normalize_name("Tiere")


# ---------------------------------------------------------------------- #
# find_similar_files                                                     #
# ---------------------------------------------------------------------- #


def test_files_match_by_stem_across_copy_markers_and_dates(snap):
    pairs = find_similar_files(snap)
    found = pair_set(pairs)

    # Copy markers in front of the extension normalize away from the
    # stem: all four "Plan" spellings match each other.
    assert frozenset(("Dokumente/Plan.pdf", "Dokumente/Plan - Kopie.pdf")) in found
    assert frozenset(("Dokumente/Plan.pdf", "Dokumente/Plan (1).pdf")) in found
    assert frozenset(("Dokumente/Plan.pdf", "Dokumente/Kopie von Plan.pdf")) in found
    # Both date spellings are stripped.
    assert frozenset(("Dokumente/Stand 2019-05-01.txt",
                      "Dokumente/Stand 20190501.txt")) in found
    # Version numbers differ but stay above the 0.9 threshold.
    assert frozenset(("Dokumente/Bericht v2.pdf",
                      "Dokumente/Bericht v3.pdf")) in found
    # The same name in a different folder is never a pair, and the
    # unrelated "Notizen.txt" pairs with nothing.
    assert frozenset(("Dokumente/Plan.pdf", "Archiv/Plan.pdf")) not in found
    assert len(pairs) == 8
    assert all(pair.score >= 0.9 for pair in pairs)


def test_files_from_different_folders_are_never_compared(snap, tmp_path):
    # Two files with the same name in two different folders: within one
    # folder they are "similar" (identical names), across folders they
    # must never become a pair.
    root = tmp_path / "root2"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir(parents=True)
    (root / "a" / "Liste.txt").write_bytes(b"1")
    (root / "b" / "Liste.txt").write_bytes(b"2")
    s = scan(str(root), str(tmp_path / "s2.sqlite"))
    try:
        assert find_similar_files(s) == []
    finally:
        s.close()


# ---------------------------------------------------------------------- #
# scale                                                                  #
# ---------------------------------------------------------------------- #


def test_find_similar_folders_processes_5000_folders_in_under_5_seconds(tmp_path):
    # 5,000 folders that all share the three-character prefix "ord" (one
    # oversized bucket, never expanded all-pairs) plus two similar names
    # buried in the mass.  The public function must stay far below 5 s.
    root = tmp_path / "big"
    root.mkdir()
    for i in range(5000):
        (root / f"Ordner{i:04d}").mkdir()
    (root / "Projekt").mkdir()
    (root / "Projekt - Kopie").mkdir()
    s = scan(str(root), str(tmp_path / "big.sqlite"))
    try:
        start = time.perf_counter()
        pairs = find_similar_folders(s)
        elapsed = time.perf_counter() - start
    finally:
        s.close()

    assert elapsed < 5.0, f"find_similar_folders took {elapsed:.2f}s"
    found = pair_set(pairs)
    assert frozenset(("Projekt", "Projekt - Kopie")) in found
    # No other pair: the shared prefix bucket is too large to expand.
    assert len(pairs) == 1
    assert pairs[0].score == 1.0


def test_find_similar_files_processes_5000_folders_in_under_5_seconds(tmp_path):
    # One identically named file in each of 5,000 folders: identical
    # names in different folders are never compared, so the per-folder
    # grouping must keep the search flat.
    root = tmp_path / "big"
    root.mkdir()
    for i in range(5000):
        folder = root / f"Ordner{i:04d}"
        folder.mkdir()
        (folder / "same.txt").write_bytes(b"x")
    s = scan(str(root), str(tmp_path / "big.sqlite"))
    try:
        start = time.perf_counter()
        pairs = find_similar_files(s)
        elapsed = time.perf_counter() - start
    finally:
        s.close()

    assert elapsed < 5.0, f"find_similar_files took {elapsed:.2f}s"
    assert pairs == []
