"""Similar names: folders and files that (nearly) share the same name.

This module is the name-similarity layer of Duplitree AI and has no Qt
dependency.  It operates on a :class:`~duplitree.snapshot.Snapshot`
(read-only; the scanned files are never modified).

Grown trees accumulate names that mean the same thing but are spelled
differently: ``Projekt`` / ``PROJEKT - Kopie`` / ``projekt_alt 2019-05-01``,
``Färbe`` / ``Faerbe``, ``Bericht v2.pdf`` / ``Bericht v3.pdf``.  This module
finds those pairs by comparing *normalized* names:

* case is folded,
* umlauts are transliterated in both directions
  (``ä`` / ``ae`` -> ``a``, ``ö`` / ``oe`` -> ``o``, ``ü`` / ``ue`` -> ``u``,
  ``ß`` / ``ss`` -> ``ss``),
* dates (``2019-05-01`` and ``20190501``) are stripped,
* the extension after the last dot is dropped, so files are compared by
  their stem,
* copy suffixes (``- Kopie``, ``Kopie von ``, `` (1)``, ``_alt``, ``_old``,
  `` - Copy``) are stripped from the stem - after the dates, because the
  marker can sit between the name and a date (``projekt 2019-05-01_alt``),
* punctuation is dropped and runs of spaces collapsed to one space.

Two entries are only compared when they become candidates through cheap
indexes (never all-pairs): an identical normalized name, a shared bucket of
the first three normalized characters, or a shared normalized token.  Any
bucket with more than :data:`MAX_BUCKET_SIZE` members is too common to be
discriminative and generates no candidates.  The score of a candidate pair
is ``1.0`` for identical normalized names, otherwise the
:class:`difflib.SequenceMatcher` ratio of the two normalized names; pairs
below the threshold are dropped.

* :func:`find_similar_folders` compares the names of all folders of the
  snapshot (the scan root itself is not a candidate),
* :func:`find_similar_files` compares the names of files *within one
  folder* (two files in different folders are never a pair).

Both results are sorted by score descending, then by the paths (``a``
before ``b`` in ``str.casefold`` order); the ``reason`` is an English
sentence for the UI.

Only the standard library is used.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from duplitree.hygiene import COPY_SUFFIXES

if TYPE_CHECKING:
    from duplitree.snapshot import Snapshot

__all__ = [
    "MAX_BUCKET_SIZE",
    "SimilarPair",
    "find_similar_files",
    "find_similar_folders",
    "normalize_name",
]

#: Buckets (normalized prefix, shared token) with more than this many
#: members are too common to be discriminative and generate no candidate
#: pairs (the same guard as in :mod:`duplitree.folderdupes`).
MAX_BUCKET_SIZE = 64

#: Umlaut characters mapped to their ASCII forms (the transliteration is
#: applied to the casefolded name, so lowercase forms only).
_UMLAUT_MAP = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss"})

#: German umlaut digraphs collapsed onto the same letter, so both spellings
#: (``Faerbe`` / ``Färbe``) normalize identically.
_umlaut_digraphs = (("ae", "a"), ("oe", "o"), ("ue", "u"))

#: Date formats stripped from names: ``2019-05-01`` and ``20190501``.  The
#: digit lookarounds keep dates attached to longer number runs intact.
_date_hyphen = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_date_compact = re.compile(r"(?<!\d)\d{8}(?!\d)")

_runs_of_spaces = re.compile(r" +")

#: Copy suffixes in casefolded form (the name is casefolded first); the
#: empty marker means the pattern is a leading prefix instead.
_copy_suffixes = [pattern.casefold() for pattern in COPY_SUFFIXES]
_copy_prefixes = ("kopie von ",)


@dataclass(frozen=True)
class SimilarPair:
    """Two folders or files with similar names.

    ``a`` and ``b`` are snapshot-relative paths with ``a`` before ``b`` in
    ``str.casefold`` order.  ``score`` is ``1.0`` when the normalized names
    are identical, otherwise the :class:`difflib.SequenceMatcher` ratio of
    the normalized names.  ``reason`` is an English sentence for the UI.
    """

    a: str
    b: str
    score: float
    reason: str


def normalize_name(name: str) -> str:
    """Return the normalized form of a file or folder ``name``.

    See the module docstring for the individual steps.  The result may be
    the empty string (for example a name consisting of punctuation only);
    callers must not compare such names.
    """
    s = name.casefold().translate(_UMLAUT_MAP)
    for digraph, base in _umlaut_digraphs:
        s = s.replace(digraph, base)
    # Dates come before the copy markers, so a name such as
    # "projekt 2019-05-01_alt" loses both the date and the marker.  The
    # space a removed date leaves behind is trimmed, so a marker right in
    # front of the date ("projekt_alt 2019-05-01") still ends the stem.
    s = _date_hyphen.sub(" ", s)
    s = _date_compact.sub(" ", s)
    s = s.rstrip()
    # The extension takes no part in the comparison: copy markers sit at
    # the end of the stem, right in front of the extension, so the stem
    # has to be separated from the extension before they can be stripped
    # ("plan - kopie.pdf" otherwise keeps "pdf" behind the marker).  A
    # leading dot is a hidden-file marker, not an extension separator.
    head, dot, _tail = s.rpartition(".")
    if dot and head:
        s = head
    # Strip copy markers, repeatedly: names can carry several of them
    # ("projekt_alt - Kopie").  A name that starts with "Kopie von ..."
    # loses that prefix instead.
    changed = True
    while changed:
        changed = False
        for suffix in _copy_suffixes:
            if s.endswith(suffix):
                s = s[: -len(suffix)].rstrip()
                changed = True
        for prefix in _copy_prefixes:
            if s.startswith(prefix):
                s = s[len(prefix):].lstrip()
                changed = True
    s = "".join(ch for ch in s if ch.isspace() or ch.isalnum())
    return _runs_of_spaces.sub(" ", s).strip()


def _order_pair(a: str, b: str) -> tuple[str, str]:
    """Return ``(a, b)`` with ``a`` before ``b`` in ``str.casefold`` order."""
    return (a, b) if a.casefold() <= b.casefold() else (b, a)


def _reason_for(score: float) -> str:
    if score >= 1.0:
        return "Names are identical after normalization."
    return f"Very similar names ({round(score * 100)} % match)."


def _candidate_pairs(
    items: list[tuple[str, str, frozenset[str]]],
) -> set[tuple[str, str]]:
    """Candidate ``(path, path)`` pairs from the items' normalized names.

    ``items`` holds ``(path, normalized name, token set)`` triples.  A pair
    is a candidate when the two names are identical, share the bucket of
    their first three normalized characters, or share a token; each bucket
    with more than :data:`MAX_BUCKET_SIZE` members is skipped (never
    all-pairs).
    """
    pairs: set[tuple[str, str]] = set()

    def add_all(bucket: list[str]) -> None:
        count = len(bucket)
        for i in range(count):
            first = bucket[i]
            for j in range(i + 1, count):
                pairs.add(_order_pair(first, bucket[j]))

    # 1) identical normalized names: every pair inside a name group.
    by_name: dict[str, list[str]] = {}
    for path, norm, _tokens in items:
        if norm:
            by_name.setdefault(norm, []).append(path)
    for bucket in by_name.values():
        if len(bucket) <= MAX_BUCKET_SIZE:
            add_all(bucket)

    # 2) buckets of the first three normalized characters.
    by_prefix: dict[str, list[str]] = {}
    for path, norm, _tokens in items:
        if norm:
            by_prefix.setdefault(norm[:3], []).append(path)
    for bucket in by_prefix.values():
        if len(bucket) <= MAX_BUCKET_SIZE:
            add_all(bucket)

    # 3) buckets of the individual normalized tokens.
    by_token: dict[str, list[str]] = {}
    for path, _norm, tokens in items:
        for token in tokens:
            by_token.setdefault(token, []).append(path)
    for bucket in by_token.values():
        if len(bucket) <= MAX_BUCKET_SIZE:
            add_all(bucket)

    return pairs


def _find_similar(items: list[tuple[str, str]], *, threshold: float) -> list[SimilarPair]:
    """Compare ``items`` (snapshot-relative paths with names) by name.

    Builds the candidate pairs (see :func:`_candidate_pairs`), scores every
    candidate with :class:`difflib.SequenceMatcher` on the normalized names
    (``1.0`` for identical normalized names), and returns the pairs at or
    above ``threshold`` sorted by score descending, then by the paths.
    """
    normalized: dict[str, str] = {}
    item_list: list[tuple[str, str, frozenset[str]]] = []
    for path, name in items:
        norm = normalize_name(name)
        if not norm:
            continue  # an empty normalized name cannot be compared
        normalized[path] = norm
        item_list.append((path, norm, frozenset(norm.split())))

    pairs: set[tuple[str, str]] = set()
    for (a, b) in _candidate_pairs(item_list):
        if a in normalized and b in normalized:
            pairs.add((a, b))

    results: list[SimilarPair] = []
    for a, b in pairs:
        norm_a, norm_b = normalized[a], normalized[b]
        if norm_a == norm_b:
            score = 1.0
        else:
            score = difflib.SequenceMatcher(None, norm_a, norm_b).ratio()
        if score < threshold:
            continue
        results.append(SimilarPair(a, b, score, _reason_for(score)))
    results.sort(key=lambda pair: (-pair.score, pair.a.casefold(), pair.b.casefold()))
    return results


def find_similar_folders(
    snapshot: "Snapshot", *, threshold: float = 0.85,
) -> list[SimilarPair]:
    """Find folders whose names are similar after normalization.

    Every folder of the snapshot (the scan root itself excluded) is
    compared with the folders it becomes a candidate pair with (identical
    normalized name, shared three-character prefix bucket, or shared token
    bucket; see the module docstring).  The score is ``1.0`` for identical
    normalized names, otherwise the
    :class:`difflib.SequenceMatcher` ratio of the normalized names; pairs
    below ``threshold`` are dropped.  The result is sorted by score
    descending, then by the paths.
    """
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold {threshold!r} must be in [0, 1]")
    items = [
        (entry.path, entry.name)
        for entry in snapshot.iter_entries()
        if entry.is_dir and entry.path != ""
    ]
    return _find_similar(items, threshold=threshold)


def find_similar_files(
    snapshot: "Snapshot", *, threshold: float = 0.9,
) -> list[SimilarPair]:
    """Find files with similar names within one folder.

    Only files that sit in the same folder are compared (two files in
    different folders are never a pair); the candidate logic and scoring
    are the same as in :func:`find_similar_folders`, applied per parent
    folder.  The result is sorted by score descending, then by the paths.
    """
    if not 0 <= threshold <= 1:
        raise ValueError(f"threshold {threshold!r} must be in [0, 1]")
    by_parent: dict[int | None, list[tuple[str, str]]] = {}
    for entry in snapshot.iter_entries():
        if entry.is_dir:
            continue
        by_parent.setdefault(entry.parent_id, []).append((entry.path, entry.name))
    # One pass per folder group, so files from different folders are never
    # compared against each other.
    results: list[SimilarPair] = []
    for group in by_parent.values():
        results.extend(_find_similar(group, threshold=threshold))
    results.sort(key=lambda pair: (-pair.score, pair.a.casefold(), pair.b.casefold()))
    return results
