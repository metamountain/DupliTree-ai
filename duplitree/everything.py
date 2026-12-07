"""Everything-based scanner: snapshot a tree through the voidtools service.

Everything (https://www.voidtools.com/) maintains a near-instant index of
every file on NTFS volumes.  This module queries the running Everything
service through the ``es.exe`` command-line client, exports the results as
CSV, and assembles them into the same snapshot database as
:func:`duplitree.snapshot.scan` -- identical schema, skip rules, and
semantics, but dramatically faster on large trees because no disk walk is
performed.

:func:`detect` reports which of the four Everything states the machine is
in (client missing / service down / volume not indexed / ready) by asking
Everything itself; the app uses it to pick the scanner and to show the
onboarding hint.  :func:`scan_with_everything` imports the export
streaming: the CSV is read line by line (never fully buffered) and inserted
into SQLite in big batches, publishing the live totals of the ~10 Hz
progress stream (see :class:`duplitree.snapshot.LiveProgress`) while it
runs.

Only the standard library is used: ``subprocess``, ``csv``, ``os``,
``shutil``, ``datetime`` (plus ``sqlite3`` for the database write and
``dataclasses``/``threading`` for the small helpers below).

Notes on the ``es.exe`` dialect (verified against ES 1.1.1.40 with
Everything 1.4):

* The CSV export columns are fixed by the display flags: full path, size,
  date modified, attributes (``-size -date-modified -attributes``).  The
  path column is wrapped in double quotes, and folder paths carry a
  trailing path separator unless ``-no-folder-append-path-separator`` is
  passed.
* ``-utf8-bom`` makes the exported file UTF-8 with a byte order mark.
  ``es.exe`` *stdout* is not reliable UTF-8 (console code page), so every
  query exports to a short-lived CSV file under the project ``tmp/``
  directory instead.
* ``-date-format 1`` yields local ISO-8601 dates (``2026-01-02T03:04:05``)
  independent of the locale; the default format is locale dependent.  It is
  the most precise and unambiguous form the client offers (there is no
  epoch or UTC output): the timestamps carry whole-second precision in
  local time, so a fractional filesystem mtime loses precision and a local
  time repeated at a DST transition is ambiguous (documented in
  ``PITFALLS.md``).
* A double-quoted ``path:`` phrase that contains a drive prefix
  (``path:"C:\\x"``) matches nothing in this build of Everything, so
  drive prefixes are stripped before querying; a volume root (``D:\\``)
  reduces to the empty phrase, which cannot be scoped on the service side
  at all, so a volume-root query is sent unscoped and the results are
  restricted to the volume on the client side (see
  :func:`_rel_under_root`).
* es.exe parses any command-line token starting with ``-`` *or* ``/`` as a
  switch (its own help: "Switches can start with a / instead of -"), and
  escaping such a token would require double quotes in the *raw* command
  line, which an argv list built in Python cannot produce.  User text
  starting with ``-`` or ``/`` is therefore rejected with
  :class:`ValueError` before :mod:`subprocess` is invoked (see
  :func:`_validate_query_text`).
* Compound (multi-token) queries are parsed unreliably depending on the
  ES/Everything version pair -- on some machines they match nothing -- so
  a ``path:`` restriction is only sent on the service side as a *lone*
  ``path:`` phrase (a single token, used for an empty query); every other
  root restriction is enforced on the client side by re-filtering every
  result against the exact path prefix.
* The ``Attributes`` column is a numeric ``FILE_ATTRIBUTE_*`` mask:
  directory is ``0x0010``, reparse point (junction or symlink) is ``0x0400``.
"""

from __future__ import annotations

import csv
import datetime
import io
import logging
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from duplitree import snapshot

_log = logging.getLogger("duplitree.everything")

__all__ = [
    "Detection",
    "EverythingError",
    "STATE_NOT_INDEXED",
    "STATE_NOT_INSTALLED",
    "STATE_NOT_RUNNING",
    "STATE_READY",
    "available",
    "detect",
    "find_es",
    "scan_with_everything",
    "select_scanner",
]

#: Seconds to wait for one es.exe query before giving up.
TIMEOUT = 30.0

#: Seconds between cancellation checks while waiting for ``es.exe`` to
#: finish an export (the wait is bounded so a ``stop`` event is honoured
#: within half a second instead of the full timeout).
_CANCEL_POLL_S = 0.5

#: Seconds to wait for one detection probe (version, count, or 1-result
#: query).  Short: the probe only feeds a UI hint or a scanner choice and
#: must never hold up a startup.
PROBE_TIMEOUT = 10.0

# The four Everything states reported by :func:`detect`.
STATE_NOT_INSTALLED = "not_installed"     # no es.exe client found
STATE_NOT_RUNNING = "not_running"         # client found, service does not answer
STATE_NOT_INDEXED = "not_indexed"         # service answers, root's volume is not indexed
STATE_READY = "ready"                     # root is covered by the index

#: The voidtools download page the onboarding hint opens (the app never
#: downloads or installs anything itself).
EVERYTHING_DOWNLOADS_URL = "https://www.voidtools.com/downloads/"

#: Windows file attribute bits as reported in the CSV ``Attributes`` column.
_ATTR_DIR = 0x0010            # FILE_ATTRIBUTE_DIRECTORY
_ATTR_REPARSE_POINT = 0x0400  # junction / symlink

_EXPORT_LOCK = threading.Lock()
_EXPORT_SEQ = 0
# Suppress console-window flashes when launching es.exe from a windowed GUI exe.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class EverythingError(RuntimeError):
    """Raised when the Everything client or service is unavailable or a
    query fails (including the query timeout)."""


@dataclass(frozen=True)
class _Row:
    """One exported CSV row: path, folder/reparse flags, size, and the
    last-modified time as a POSIX timestamp (whole seconds, local time)."""

    path: str
    is_dir: bool
    is_link: bool
    size: int
    mtime: float


@dataclass(frozen=True)
class Detection:
    """The result of :func:`detect`: one of the four Everything states.

    ``state`` is one of :data:`STATE_NOT_INSTALLED`, :data:`STATE_NOT_RUNNING`,
    :data:`STATE_NOT_INDEXED`, :data:`STATE_READY`; ``reason`` is a
    human-readable explanation (safe to show in the UI and the log),
    ``version`` the Everything service version ("" when the service did not
    answer).
    """

    state: str
    reason: str
    version: str = ""


def find_es() -> str | None:
    """Path of the ``es.exe`` command-line client, or ``None`` if absent.

    In a frozen PyInstaller bundle checks ``tools/es.exe`` and ``es.exe``
    next to ``sys.executable`` first; then checks ``tools/es.exe`` relative
    to the project root (the parent of the ``duplitree`` package) and the
    package directory itself; finally searches ``PATH``.
    """
    import sys

    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        for rel in (os.path.join("tools", "es.exe"), "es.exe"):
            candidate = os.path.join(exe_dir, rel)
            if os.path.isfile(candidate):
                return candidate
    package_dir = os.path.dirname(os.path.abspath(__file__))
    for base in (os.path.dirname(package_dir), package_dir):
        candidate = os.path.join(base, "tools", "es.exe")
        if os.path.isfile(candidate):
            return candidate
    return shutil.which("es") or shutil.which("es.exe")


def available(es: str | None = None) -> bool:
    """Whether an ``es`` client exists and the Everything service answers.

    A trivial query (all files) must exit with code 0.  Returns ``False``
    when the client is missing or the service is not reachable; no
    exception escapes this function.
    """
    exe = es if es is not None else find_es()
    if exe is None:
        return False
    try:
        proc = subprocess.run(
            [exe, "-get-result-count", ""],
            capture_output=True,
            timeout=15.0,
            creationflags=_NO_WINDOW,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def _probe_version(exe: str, timeout: float = PROBE_TIMEOUT) -> str | None:
    """The Everything service version, or None when it does not answer.

    ``es -get-everything-version`` exits 0 with the version on stdout when
    the service answers and with a non-zero code (7/8) when the IPC window
    is missing; ``-timeout`` makes es wait for the database to load so a
    freshly started service is not misread as empty.  The service is
    "up" when the exit code is 0, even if the version text comes back
    empty.  No exception escapes this function.
    """
    try:
        proc = subprocess.run(
            [exe, "-timeout", str(int(timeout * 1000)), "-get-everything-version"],
            capture_output=True,
            timeout=timeout + 5.0,
            creationflags=_NO_WINDOW,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.decode("utf-8-sig", "replace").strip()


def _probe_count(exe: str, query: str, timeout: float = PROBE_TIMEOUT) -> int | None:
    """How many results ``query`` has, or None when the probe fails."""
    try:
        proc = subprocess.run(
            [exe, "-timeout", str(int(timeout * 1000)), "-get-result-count", query],
            capture_output=True,
            timeout=timeout + 5.0,
            creationflags=_NO_WINDOW,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    text = proc.stdout.decode("utf-8-sig", "replace").strip()
    try:
        return int(text)
    except ValueError:
        return None


def _probe_paths(exe: str, query: str, limit: int,
                 timeout: float = PROBE_TIMEOUT) -> list[str] | None:
    """The paths of up to ``limit`` results of ``query``, or None on failure.

    Uses the same short-lived CSV export as the queries below; the export
    file is always removed again.
    """
    try:
        text = _run_export(exe, query, limit, timeout)
    except EverythingError:
        return None
    return [row.path for row in _parse_csv(text)]


def _probe_has_hit_under_root(exe: str, query: str, root_abs: str,
                              timeout: float = PROBE_TIMEOUT) -> bool:
    """Whether a sample of ``query``'s results lands under ``root_abs``.

    A drive-stripped ``path:`` phrase (see :func:`_path_phrase`) can match
    the same folder on another volume, so a positive scoped count alone
    cannot approve the root: the probe keeps the drive letter (or UNC
    share) by requiring at least one sampled result to lie under the
    exact root.  A failed probe reports ``False`` (the safe direction:
    the filesystem walk is used).
    """
    paths = _probe_paths(exe, query, 100, timeout)
    if paths is None:
        return False
    return any(_rel_under_root(p, root_abs) is not None for p in paths)


def detect(root: str | None = None, *, es: str | None = None,
           timeout: float = PROBE_TIMEOUT) -> Detection:
    """Ask Everything which state it is in, optionally for ``root``'s volume.

    Returns a :class:`Detection` whose ``state`` is one of the four module
    states:

    * :data:`STATE_NOT_INSTALLED` -- no ``es.exe`` client found (see
      :func:`find_es`);
    * :data:`STATE_NOT_RUNNING` -- a client was found but the service does
      not answer (``-get-everything-version`` exits non-zero or times
      out);
    * :data:`STATE_NOT_INDEXED` -- the service answers, but ``root`` lies
      on a volume the index does not cover (NAS/network drives are not
      indexed by default);
    * :data:`STATE_READY` -- ``root`` is covered by the index (or no
      ``root`` was given and the service simply answers).

    With a ``root`` the volume check asks the index itself: a scoped
    ``-get-result-count`` query (a non-empty ``path:`` phrase, reliable for
    subfolder and UNC roots; see the module notes).  On a lettered drive
    the phrase loses its drive prefix, though, and the count then spans
    every volume that carries the same path: the probe therefore keeps
    the drive letter by additionally requiring a sample of the scoped
    results to land under the exact root (a hit on another volume cannot
    approve it, see :func:`_probe_has_hit_under_root`).  A volume root
    cannot be scoped on the service side at all (the phrase reduces to
    the empty string), so the probe is best effort: a 1-result query and
    a recent-results query are checked for a hit on the volume; when
    neither lands on it the volume is reported as not indexed.  That can
    only go wrong in the safe direction (a cold but indexed volume may
    read as not indexed and fall back to the file walk, which is always
    correct).

    The probes are short round trips with ``timeout`` seconds each; the
    function never raises, so it is safe to call from any thread (the UI
    calls it from a worker thread and must not block the paint thread).
    """
    if os.name != "nt":
        return Detection(
            STATE_NOT_INSTALLED,
            "Everything is Windows-only, the filesystem walk is used",
        )
    exe = es if es is not None else find_es()
    if exe is None:
        return Detection(
            STATE_NOT_INSTALLED,
            "es.exe client not found (no tools/es.exe next to the package, "
            "not on PATH)",
        )
    version = _probe_version(exe, timeout)
    if version is None:
        return Detection(
            STATE_NOT_RUNNING,
            f"Everything is installed (client {exe}), service not running",
        )
    if root is None:
        return Detection(
            STATE_READY,
            f"Everything service up (version {version})",
            version,
        )
    root_abs = os.path.abspath(root)
    phrase = _path_phrase(root_abs)
    if phrase:
        # Subfolder or UNC root: the path: phrase is a single reliable
        # token, so a scoped result count is a sound index probe.  On a
        # lettered drive the phrase has lost the drive prefix, though, so
        # the count spans every volume that carries the same path: a
        # hit on another volume must not approve this root.
        scoped = f'path:"{phrase}"'
        count = _probe_count(exe, scoped, timeout)
        if count is None:
            return Detection(
                STATE_NOT_RUNNING,
                f"Everything service not answering ({exe})",
                version,
            )
        if count > 0:
            if _probe_has_hit_under_root(exe, scoped, root_abs, timeout):
                return Detection(
                    STATE_READY,
                    f"Everything service up (version {version}), {root} is "
                    f"indexed ({count} items)",
                    version,
                )
            return Detection(
                STATE_NOT_INDEXED,
                f"Everything runs (version {version}), but {root} is not "
                "in the index under this volume (the index has the same "
                "path on another volume, or no results at all)",
                version,
            )
        return Detection(
            STATE_NOT_INDEXED,
            f"Everything runs (version {version}), but {root} is not in "
            "the index (its volume is not indexed)",
            version,
        )
    # A volume root (e.g. D:\): scope directly with the unquoted drive root
    # token ("D:\") -- Everything 1.4/1.5 enables path matching on unquoted
    # backslashes (only double-quoted path:"D:\" fails in 1.4).  Fall back to
    # an unscoped 100-result sample if the drive token yields nothing.
    drive, _ = os.path.splitdrive(root_abs)
    if len(drive) == 2:
        for probe_q in (f"{drive}\\", drive):
            scoped_paths = _probe_paths(exe, probe_q, 1, timeout) or []
            if any(_rel_under_root(p, root_abs) is not None for p in scoped_paths):
                return Detection(
                    STATE_READY,
                    f"Everything service up (version {version}), {root} is "
                    "indexed",
                    version,
                )
    paths = _probe_paths(exe, "", 1, timeout) or []
    if not any(_rel_under_root(p, root_abs) is not None for p in paths):
        recent = _probe_paths(exe, "", 100, timeout) or []
        paths = recent
    if any(_rel_under_root(p, root_abs) is not None for p in paths):
        return Detection(
            STATE_READY,
            f"Everything service up (version {version}), {root} is "
            "indexed",
            version,
        )
    return Detection(
        STATE_NOT_INDEXED,
        f"Everything runs (version {version}), but the volume of {root} "
        "is not indexed (the index has no results on it)",
        version,
    )


def select_scanner(root: str | None = None, es: str | None = None) -> tuple[str, str]:
    """Pick the snapshot scanner for a scan and log the choice.

    Returns ``(scanner, reason)`` with ``scanner`` either ``"everything"``
    (:func:`detect` reported :data:`STATE_READY` for ``root``, so
    :func:`scan_with_everything` should run) or ``"filesystem"`` (fall back
    to :func:`duplitree.snapshot.scan`), with a human-readable ``reason``.
    The choice is logged at info level, so the scan log shows which
    scanner ran and why; the probe costs one or two short ``es.exe`` round
    trips and is only made when a client binary is present.

    Everything (and ``es.exe``) is a Windows tool: on other platforms the
    choice is always ``"filesystem"`` (the other entry points of this
    module also no-op there naturally: :func:`find_es` finds no client).
    """
    det = detect(root, es=es)
    if det.state == STATE_READY:
        scanner = "everything"
    else:
        scanner = "filesystem"
    _log.info("Scanner selection: %s (%s)", scanner, det.reason)
    return scanner, det.reason


def _validate_query_text(text: str) -> None:
    """Reject text that es.exe would parse as a command-line switch.

    es.exe treats any token starting with ``-`` or ``/`` as a switch (its
    own help: "Switches can start with a / instead of -"), so a search for
    the literal text ``-csv`` or ``/h`` would alter the client's behavior
    instead of searching.  Escaping would require double quotes in the
    raw command line, which an argv list built in Python cannot produce
    (the serializer either drops or re-escapes them), so such text is
    rejected with :class:`ValueError` before :mod:`subprocess` is invoked.
    """
    if text.startswith("-") or text.startswith("/"):
        raise ValueError(
            f"query {text!r} starts with '-' or '/' and would be "
            "interpreted by es.exe as a command-line switch; rephrase the "
            "search (e.g. as a double-quoted phrase of a longer term)"
        )


def _scope_query(query: str, root_abs: str | None) -> str:
    """The query string sent to es.exe for ``query`` scoped to ``root_abs``.

    A user query is *never* combined with a ``path:`` clause, because the
    resulting compound query is parsed unreliably by some ES/Everything
    version pairs (on some machines it matches nothing).  The ``root``
    restriction is enforced in Python on the results instead (see
    :func:`_rel_under_root`).  Only an *empty* query can be scoped on the
    service side, because a lone ``path:`` phrase is a single token and is
    reliable -- it also keeps "all files under root" cheap.  A volume root
    (``D:\\``) reduces to an empty phrase, so such a query is sent
    unscoped and the fixed client-side filter restricts it to the volume.
    """
    text = (query or "").strip()
    if text or root_abs is None:
        return text
    phrase = _path_phrase(root_abs)
    if not phrase:
        drive, _ = os.path.splitdrive(root_abs)
        if len(drive) == 2:
            return f"{drive}\\"
        return text
    return f'path:"{phrase}"'


def _path_phrase(abspath: str) -> str:
    """``path:`` filter value for ``abspath``.

    A drive prefix (``C:``) may not be part of a double-quoted phrase in
    this build of Everything (such phrases match nothing), so it is
    stripped; UNC roots are kept as-is.  A volume root (``D:\\``) reduces
    to the empty string: it cannot be scoped on the service side at all
    (see :func:`_scope_query`).  Results are re-filtered by
    :func:`_rel_under_root` regardless, so over-matching cannot leak
    results.
    """
    rest = abspath
    drive, _sep = os.path.splitdrive(rest)
    if len(drive) == 2:  # a letter prefix like "C:", not a UNC share
        rest = rest[len(drive):]
    while rest.startswith(os.sep) or rest.startswith("/"):
        rest = rest[1:]
    return rest


def _rel_under_root(path: str, root_abs: str) -> str | None:
    """The part of ``path`` below ``root_abs`` ("" for the root itself), or
    ``None`` if ``path`` lies outside ``root_abs``.

    The single drive-aware helper for the volume-root filter of the
    detection probes and the row selection of :func:`scan_with_everything`
    (whose precomputed relative paths feed :func:`_collect_rows`).  The
    containment test is case- and
    separator-insensitive (the Everything index stores the on-disk case,
    which may differ from what the user typed); the relative part returned
    keeps the case of ``path``.  A volume root such as ``D:\\`` is
    normalized so the containment prefix is ``D:\\`` -- never ``D:\\\\``
    (no child path could ever start with that) -- and a UNC root keeps its
    ``\\\\server\\share`` prefix intact.
    """
    p = path.replace("/", os.sep)
    r = root_abs.replace("/", os.sep)
    if r.endswith(os.sep):
        r = r[:-1]  # a volume root "D:\\" normalizes to "D:"
    prefix = r + os.sep
    if p.lower() == r.lower():
        return ""
    if not p.lower().startswith(prefix.lower()):
        return None
    return p[len(prefix):]


def _run_export_file(exe: str, query: str, limit: int | None,
                     timeout: float | None = None,
                     stop=None) -> str:
    """Run ``es.exe`` with the standard CSV flags and return the CSV path.

    Results are exported to a UTF-8 (BOM) file under the project ``tmp/``
    directory because ``es.exe`` stdout is not reliable UTF-8.  On success
    the caller owns the returned file and must remove it again (the scan
    path does so in a ``finally`` block); on every failure path the
    partial file is removed here.  ``timeout`` (default :data:`TIMEOUT`
    for the full scan export, :data:`PROBE_TIMEOUT` for the detection
    probes) bounds the ``es.exe`` round trip, which is waited on in
    bounded ``_CANCEL_POLL_S`` intervals so a ``stop`` event is honoured
    within half a second: the child is then killed and reaped.  Raises
    :class:`EverythingError` on any failure (including the query timeout)
    and :class:`~duplitree.snapshot.ScanCancelled` if ``stop`` is set,
    and :class:`ValueError` for switch-shaped query text (see
    :func:`_validate_query_text`).
    """
    if timeout is None:
        timeout = TIMEOUT
    _validate_query_text(query)
    try:
        out_path = _next_export_path()
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    except OSError as exc:
        raise EverythingError(f"cannot create scratch dir for CSV export: {exc}") from exc
    argv = [
        exe,
        "-csv",
        "-no-header",
        "-utf8-bom",
        "-date-format", "1",
        "-no-digit-grouping",
        "-no-folder-append-path-separator",
        "-size",
        "-date-modified",
        "-attributes",
        "-export-csv", out_path,
    ]
    if limit is not None:
        argv += ["-n", str(limit)]
    argv.append(query)
    if stop is not None and stop.is_set():
        raise snapshot.ScanCancelled("scan stopped before completion")
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE,
                                creationflags=_NO_WINDOW)
    except OSError as exc:
        raise EverythingError(f"could not run {exe}: {exc}") from exc
    deadline = time.monotonic() + timeout
    try:
        while True:
            if stop is not None and stop.is_set():
                raise snapshot.ScanCancelled("scan stopped before completion")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EverythingError(
                    f"es.exe timed out after {timeout:.0f}s (query: {query!r})"
                )
            try:
                out, err = proc.communicate(
                    timeout=min(remaining, _CANCEL_POLL_S)
                )
                break
            except subprocess.TimeoutExpired:
                continue  # the child is still running; wait again
    finally:
        if proc.poll() is None:
            # Cancelled or timed out: kill and reap the child so it
            # cannot outlive the scan, and drop the partial CSV.
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait()
            except OSError:
                pass
            _try_remove(out_path)
    if proc.returncode != 0:
        detail = err.decode("utf-8", "replace").strip()
        _try_remove(out_path)
        raise EverythingError(
            f"es.exe exited with code {proc.returncode}: {detail}"
        )
    return out_path


def _run_export(exe: str, query: str, limit: int | None,
               timeout: float | None = None) -> str:
    """Run :func:`_run_export_file` and return the CSV text.

    Raises :class:`EverythingError` if the export file is not readable or
    not valid UTF-8; the file is removed again on every path.
    """
    out_path = _run_export_file(exe, query, limit, timeout)
    try:
        with open(out_path, encoding="utf-8-sig") as fh:
            return fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        raise EverythingError(
            f"es.exe produced no readable CSV export: {exc}"
        ) from exc
    finally:
        _try_remove(out_path)


def _try_remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _next_export_path() -> str:
    """Unique path of a short-lived CSV export under the project ``tmp/``."""
    global _EXPORT_SEQ
    with _EXPORT_LOCK:
        _EXPORT_SEQ += 1
        seq = _EXPORT_SEQ
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "tmp", "es", f"export-{os.getpid()}-{seq}.csv")


def _iter_rows_file(path: str):
    """Yield the :class:`_Row` values of a CSV file, one record at a time.

    The ``csv`` reader drives the file iterator, so the export is read
    line by line and never held in memory whole.  Opening with
    ``encoding="utf-8-sig"`` and ``newline=""`` keeps the reader in charge
    of newline handling: a CRLF line break inside a quoted field stays
    part of the field, and ``str.splitlines()`` is never used (it would
    also treat Unicode line boundaries such as U+2028 as breaks and tear a
    valid filename in two).  A file that cannot be opened, decoded, or
    read (the client died while writing it) raises
    :class:`EverythingError` so the caller falls back to the walk.
    """
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            yield from _parse_rows(csv.reader(fh))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise EverythingError(f"cannot read the CSV export: {exc}") from exc


def _iter_rows_text(text: str):
    """Yield the :class:`_Row` values of a raw CSV text, record by record.

    The text source (the fake runner used by the tests) is fed to the
    reader through ``io.StringIO(text, newline="")`` so newline handling
    matches :func:`_iter_rows_file` exactly.
    """
    try:
        with io.StringIO(text, newline="") as fh:
            yield from _parse_rows(csv.reader(fh))
    except (csv.Error, UnicodeDecodeError) as exc:
        raise EverythingError(f"cannot parse the CSV export: {exc}") from exc


def _parse_rows(reader):
    """The :class:`_Row` behind each record of a ``csv`` reader.

    The path column is double-quoted by ``es.exe`` and may contain commas
    or escaped quotes, which the ``csv`` module handles.  Blank lines and
    missing trailing columns are tolerated, but a row that the reader
    accepts and that does not convert (a garbage size or attributes
    value) raises :class:`EverythingError`: the export is unusable, so
    the caller falls back to the filesystem walk instead of committing a
    partial or wrong snapshot.
    """
    for row in reader:
        if not row or not row[0].strip():
            continue
        try:
            path = row[0]
            if path.endswith(os.sep) or path.endswith("/"):
                path = path[:-1]
            size = int(row[1]) if len(row) > 1 and row[1].strip() else 0
            mtime = _parse_mtime(row[2]) if len(row) > 2 else 0.0
            attrs = int(row[3]) if len(row) > 3 and row[3].strip() else 0
        except (ValueError, TypeError) as exc:
            raise EverythingError(
                f"es.exe produced a malformed CSV row {row!r}: {exc}"
            ) from exc
        yield _Row(
            path=path,
            is_dir=bool(attrs & _ATTR_DIR),
            is_link=bool(attrs & _ATTR_REPARSE_POINT),
            size=size,
            mtime=mtime,
        )


def _parse_csv(text: str) -> list[_Row]:
    """Parse the four-column CSV exported by ``es.exe``.

    See :func:`_iter_rows_text` for the newline/Unicode rules; the
    returned list holds every row of ``text``.
    """
    return list(_iter_rows_text(text))


def _parse_mtime(value: str) -> float:
    """POSIX timestamp of a date string from the CSV, or 0.0 if unknown.

    ``-date-format 1`` yields local ISO-8601 without an offset
    (``2026-01-02T03:04:05``); aware variants (UTC offset, ``Z``) are
    understood as well.  es.exe offers no more precise or unambiguous
    form (no epoch, no UTC), so whole-second local time is the best the
    client provides (see PITFALLS.md).  A value that does not convert
    to a timestamp -- unparseable text, out-of-range years (year 0001
    raises ``OSError`` on Windows), overflow -- degrades to 0.0 (the
    unknown mtime the walk would record for an unreadable file) instead
    of failing the whole query.
    """
    text = value.strip()
    if not text:
        return 0.0
    try:
        stamp = datetime.datetime.fromisoformat(text)
    except ValueError:
        return 0.0
    try:
        return stamp.timestamp()
    except (OSError, OverflowError, ValueError):
        return 0.0


def _collect_rows(
    root_abs: str,
    rows: list[_Row],
    progress: object | None,
    tree_progress: object | None = None,
    rels: list[str] | None = None,
) -> tuple[list[tuple], list[tuple[str, str]]]:
    """Turn the export's rows into the entry/error tuples used by the scan DB.

    Mirrors the semantics of :func:`duplitree.snapshot.scan`: the root is
    entry 1 (stat'ed without following links), reparse points (junctions,
    symlinks) are recorded as ``skipped link`` errors and never entered or
    descended into, and :data:`snapshot.SKIP_DIRS` / :data:`snapshot.SKIP_FILES`
    names are dropped case-insensitively.  Rows are processed
    parent-before-child (ascending path depth) so the ids handed out are
    compatible with :func:`snapshot._store_stats`; the same ordering is
    breadth-first by level, which the ``tree_progress`` callback (same
    state dict and contract as in :func:`snapshot.scan`) relies on.

    ``rels`` are the rows' ``/``-separated relative paths, one per row in
    the same order, precomputed by the caller (they are already filtered
    to the rows below the root); without them each row's path is checked
    against ``root_abs`` again.
    """
    try:
        root_lstat = os.lstat(root_abs)
    except OSError as exc:
        raise NotADirectoryError(
            f"scan root is not a directory: {root_abs}"
        ) from exc
    if not (root_lstat.st_mode & 0o170000) == 0o040000:
        raise NotADirectoryError(f"scan root is not a directory: {root_abs}")
    root_name = os.path.basename(root_abs) or root_abs

    selected: list[tuple[_Row, str]]
    if rels is not None:
        # Precomputed by the caller: the rows are already filtered to the
        # ones below the root (the root row never reaches the database).
        selected = list(zip(rows, rels))
    else:
        selected = []
        for row in rows:
            rel = _rel_under_root(row.path, root_abs)
            if rel is None or rel == "":
                # Outside the root (over-match of the path: phrase), or
                # the root itself: already entry 1.
                continue
            selected.append((row, rel.replace(os.sep, "/")))
    selected.sort(key=lambda item: (item[1].count("/"), item[1].lower()))

    entries: list[tuple] = [
        (1, "", None, root_name, 1, 0, root_lstat.st_mtime)
    ]
    errors: list[tuple[str, str]] = []
    by_rel = {"": 1}
    next_id = 2
    seen = 1
    track = tree_progress is not None
    level = 1
    total_bytes = 0
    files = 0
    top: dict[str, int] = {}
    sub: dict[str, dict[str, int]] = {}
    top_files: dict[str, int] = {}
    sub_files: dict[str, dict[str, int]] = {}

    def _state(scan_done: bool = False, top_done=None, sub_done=None,
               top_complete: bool = False):
        return snapshot._progress_state(
            seen, total_bytes, level, top, sub,
            files=files,
            top_files=dict(top_files),
            sub_files={k: dict(v) for k, v in sub_files.items()},
            top_done=top_done if top_done is not None else {},
            sub_done=sub_done if sub_done is not None else {},
            top_complete=top_complete,
            scan_done=scan_done,
        )

    for row, rel in selected:
        parent_rel, _, name = rel.rpartition("/")
        if row.is_link:
            # Links are never followed or listed (a junction reports as a
            # directory): recorded as an error, same as snapshot.scan.
            errors.append((rel, "skipped link"))
            continue
        lowered = name.lower()
        if row.is_dir:
            if lowered in snapshot.SKIP_DIRS:
                continue
        elif lowered in snapshot.SKIP_FILES:
            continue
        parent_id = by_rel.get(parent_rel)
        if parent_id is None:
            # The index is complete, so this can only happen if the folder
            # itself was skipped (e.g. a SKIP_DIRS name with children).
            continue
        entries.append((
            next_id,
            rel,
            parent_id,
            name,
            1 if row.is_dir else 0,
            row.size,
            row.mtime,
        ))
        if track:
            if row.is_dir:
                if not parent_rel:
                    top[name] = top.get(name, 0)
                elif "/" not in parent_rel:
                    sub.setdefault(parent_rel, {}).setdefault(name, 0)
            else:
                total_bytes += row.size
                files += 1
                if not parent_rel:
                    pass
                elif "/" not in parent_rel:
                    top[parent_rel] = top.get(parent_rel, 0) + row.size
                    top_files[parent_rel] = top_files.get(parent_rel, 0) + 1
                else:
                    top_seg, sub_seg, *_ = parent_rel.split("/", 2)
                    top[top_seg] = top.get(top_seg, 0) + row.size
                    sub.setdefault(top_seg, {})[sub_seg] = \
                        sub[top_seg].get(sub_seg, 0) + row.size
                    top_files[top_seg] = top_files.get(top_seg, 0) + 1
                    sub_files.setdefault(top_seg, {})
                    sub_files[top_seg][sub_seg] = \
                        sub_files[top_seg].get(sub_seg, 0) + 1
        by_rel[rel] = next_id
        next_id += 1
        seen += 1
        if track:
            level = rel.count("/") + 1
        if progress is not None or track:
            if seen % snapshot.PROGRESS_INTERVAL == 0:
                if progress is not None:
                    progress(seen, rel)
                if track:
                    tree_progress(_state())
    final_state = None
    if track:
        # The index is complete: every top-level folder holds its whole
        # subtree, so the final state marks the scan and all folders done.
        final_state = _state(
            scan_done=True,
            top_done={name: True for name in top},
            sub_done={t: {n: True for n in folders}
                      for t, folders in sub.items()},
            top_complete=True,
        )
        tree_progress(final_state)
    return entries, errors, final_state


class _ReadCounters:
    """Live totals while a CSV export is read line by line.

    Feeds the same state dict as the walk's progress stream (see
    :func:`snapshot.scan`), so the scan view renders the import like the
    walk.  The export rows are unordered, so ``top_done``/``sub_done``
    stay off until :meth:`finish` (the whole export read = every folder
    complete), and ``level`` is the deepest level seen so far.  Publishing
    is throttled to ~10 Hz, matching :class:`snapshot.LiveProgress`.
    """

    _INTERVAL = 0.1

    def __init__(self, tree_progress: object | None,
                 publisher: object | None) -> None:
        self._tree = tree_progress
        # With a direct callback the queue keeps the walk's milestone
        # contract for the import (only the final state lands on it, in
        # :func:`scan_with_everything`); it carries the throttled
        # read-phase states only when it is the sole progress feed.
        self._publisher = (publisher if tree_progress is None else None)
        self._seen = 1  # the root
        self._files = 0
        self._bytes = 0
        self._level = 1
        self._top: dict[str, int] = {}
        self._sub: dict[str, dict[str, int]] = {}
        self._top_files: dict[str, int] = {}
        self._sub_files: dict[str, dict[str, int]] = {}
        self._next = 0.0

    def feed(self, row: _Row, rel: str) -> None:
        """Count one row under the root ("" is never fed)."""
        name = rel.rpartition("/")[2]
        parent = rel.rpartition("/")[0]
        if row.is_dir:
            if not parent:
                self._top[name] = self._top.get(name, 0)
            elif "/" not in parent:
                # depth-2 folders only: a deeper parent ("A/B") must not
                # be inserted as a top-level key of self._sub
                self._sub.setdefault(parent, {}).setdefault(name, 0)
        else:
            self._files += 1
            size = row.size
            self._bytes += size
            if not parent:
                pass
            elif "/" not in parent:
                self._top[parent] = self._top.get(parent, 0) + size
                self._top_files[parent] = self._top_files.get(parent, 0) + 1
                self._sub.setdefault(parent, {})
            else:
                top_seg, sub_seg, *_ = parent.split("/", 2)
                self._top[top_seg] = self._top.get(top_seg, 0) + size
                self._top_files[top_seg] = \
                    self._top_files.get(top_seg, 0) + 1
                self._sub.setdefault(top_seg, {})
                self._sub[top_seg][sub_seg] = \
                    self._sub[top_seg].get(sub_seg, 0) + size
                self._sub_files.setdefault(top_seg, {})
                self._sub_files[top_seg][sub_seg] = \
                    self._sub_files[top_seg].get(sub_seg, 0) + 1
        self._seen += 1
        depth = rel.count("/") + 1
        if depth > self._level:
            self._level = depth
        if self._tree is not None or self._publisher is not None:
            now = time.monotonic()
            if now >= self._next:
                self._next = now + self._INTERVAL
                self._publish(force=False)

    def _publish(self, force: bool, top_done: dict[str, bool] | None = None,
                 sub_done: dict[str, dict[str, bool]] | None = None,
                 scan_done: bool = False) -> None:
        state = snapshot._progress_state(
            self._seen, self._bytes, self._level, self._top, self._sub,
            files=self._files,
            top_files=dict(self._top_files),
            sub_files={k: dict(v) for k, v in self._sub_files.items()},
            top_done=top_done if top_done is not None else {},
            sub_done=sub_done if sub_done is not None else {},
            top_complete=top_done is not None,
            scan_done=scan_done,
        )
        if self._tree is not None:
            self._tree(state)
        elif self._publisher is not None:
            self._publisher.publish(state, force=force)

    def finish(self) -> None:
        """The export is fully read: every top folder is complete."""
        top_done = {name: True for name in self._top}
        sub_done = {top: {name: True for name in folders}
                    for top, folders in self._sub.items()}
        self._publish(force=True, top_done=top_done, sub_done=sub_done)


def scan_with_everything(
    root: str,
    db_path: str,
    progress: object | None = None,
    es: str | None = None,
    runner: Callable[[str, str, int | None], str] | None = None,
    tree_progress: object | None = None,
    progress_queue: object | None = None,
    stop: object | None = None,
    phase_progress: object | None = None,
) -> "snapshot.Snapshot":
    """Build a snapshot database through the Everything service.

    Produces the same schema and semantics as :func:`duplitree.snapshot.scan`
    (``entries``/``errors``/``stats``/``meta`` tables, :data:`SKIP_DIRS` /
    :data:`SKIP_FILES` skip rules, junctions and symlinks recorded as
    ``skipped link`` errors, ``/``-separated relative paths, recursive
    folder stats, ``meta`` root) -- but reads the file list from the
    Everything index instead of walking the disk, which is dramatically
    faster on large trees.  Like :func:`snapshot.scan`, the scan commits in
    one transaction, so a failure leaves a previous snapshot intact.

    ``progress(n_entries, current_rel_path)`` is called at most once per
    :data:`snapshot.PROGRESS_INTERVAL` entries.  ``tree_progress(state)``
    takes the same per-level progress dict (rows are processed in the same
    breadth-first-by-depth order as the disk walk; see
    :func:`snapshot.scan` for the state layout and copy contract).  During
    the import it is additionally called with the live totals of the read
    phase (throttled to ~10 Hz, and once more with ``top_complete`` when
    the export is fully read).  ``progress_queue`` (a ``queue.Queue``) is
    the same channel as in :func:`snapshot.scan`
    (:class:`snapshot.LiveProgress`): the import hands it the forced final
    state (like the walk's forced end-of-scan publish), and, when no
    ``tree_progress`` is given, the throttled read-phase and import-phase
    totals as well.

    With the real client the CSV export is read line by line (the whole
    file is never buffered); with a ``runner`` (tests) the returned text is
    parsed in one pass.  ``es`` overrides the client binary (see
    :func:`find_es`); ``runner`` overrides the export execution and is
    called as ``runner(exe, query, limit)`` returning the CSV text.

    Raises :class:`EverythingError` if the client or service is
    unavailable, if the export cannot be read or parsed, or if it contains
    no row for ``root`` (the index covers a different volume),
    :class:`~duplitree.snapshot.ScanCancelled` if ``stop`` is set (before
    the export or while it runs), and :class:`NotADirectoryError` if
    ``root`` is not a directory.
    """
    exe = es if es is not None else find_es()
    if exe is None:
        raise EverythingError(
            "es.exe not found (looked for tools/es.exe next to the package "
            "and for 'es' on PATH)"
        )
    root_abs = os.path.abspath(root)
    _require_directory(root_abs)
    if stop is not None and stop.is_set():
        raise snapshot.ScanCancelled("scan stopped before completion")
    _log.info("Scanner: Everything index import of %s (client %s)",
              root_abs, exe)
    scoped = _scope_query("", root_abs)
    publisher = (snapshot.LiveProgress(progress_queue)
                 if progress_queue is not None else None)
    t_walk0 = time.perf_counter()
    saw_root = False
    if runner is not None:
        # A test/dry-run runner returns CSV text that is already in memory:
        # parse it in one pass, there is nothing to stream.
        text = runner(exe, scoped, None)
        rows = []
        rels = []
        for row in _iter_rows_text(text):
            rel = _rel_under_root(row.path, root_abs)
            if rel is None:
                continue  # outside the root (an over-match of the phrase)
            if rel == "":
                saw_root = True  # the root row: entry 1
                continue
            rows.append(row)
            rels.append(rel.replace(os.sep, "/"))
    else:
        # The real client writes the full export once the query completes;
        # stream the file line by line (never buffered whole) and feed the
        # live totals into the progress stream while reading it.
        export_path = _run_export_file(exe, scoped, None, stop=stop)
        rows = []
        rels = []
        counters = _ReadCounters(tree_progress, publisher)
        try:
            batch = 0
            for row in _iter_rows_file(export_path):
                # The file is fully written once the read starts, so this
                # check only keeps a long read phase from continuing after
                # the user quit.
                if stop is not None and \
                        (batch := batch + 1) % 4096 == 0 and stop.is_set():
                    raise snapshot.ScanCancelled(
                        "scan stopped before completion")
                rel = _rel_under_root(row.path, root_abs)
                if rel is None:
                    continue
                if rel == "":
                    saw_root = True
                    continue
                srel = rel.replace(os.sep, "/")
                rows.append(row)
                rels.append(srel)
                counters.feed(row, srel)
        finally:
            _try_remove(export_path)
        counters.finish()
    if not saw_root and not rows:
        # The export contained neither the scan root nor a single row
        # below it: the index covers a different volume (or no files at
        # all), so it cannot be turned into a snapshot of this root.
        # Raise before any database write; the caller falls back to the
        # filesystem walk.  A volume-root or subfolder export that lists
        # the children without a bare root row is accepted: the root is
        # re-created from the lstat of the directory itself.
        raise EverythingError(
            f"the Everything export has no row for {root_abs}: the index "
            "covers a different volume (or no files at all)")
    # A queue-only caller (no direct tree callback) receives the import-
    # phase states over the queue as well, so the forced final state below
    # reaches it too (the scan_done milestone the view waits for).
    sink = (publisher.publish
            if tree_progress is None and publisher is not None
            else tree_progress)
    entries, errors, final_state = _collect_rows(
        root_abs, rows, progress, sink, rels=rels)
    t_walk = time.perf_counter() - t_walk0
    if publisher is not None and final_state is not None:
        # The final milestone lands on the ~10 Hz queue, like the walk's
        # forced end-of-scan publish.  In a tree-progress run the read-
        # phase and import states travel through the direct callback only,
        # so the queue can never hand the view a state that is newer than
        # the one being processed (its counters stop at the read phase,
        # where rows later dropped by the skip rules are still counted).
        publisher.publish(final_state, force=True)
    phases = _write_db(
        root_abs, db_path, entries, errors,
        walk_s=t_walk, stop=stop, phase_progress=phase_progress,
    )
    _log.info(
        "Scan phases for %s: walk %.3f s, insert %.3f s, stats %.3f s, "
        "index %.3f s, commit %.3f s (total %.3f s, %d entries)",
        root_abs, phases["walk"], phases["insert"], phases["stats"],
        phases["index"], phases["commit"], sum(phases.values()),
        len(entries),
    )
    return snapshot.Snapshot(db_path)


def _require_directory(root_abs: str) -> None:
    """Raise :class:`NotADirectoryError` unless ``root_abs`` is a directory.

    The scan root is stat'ed without following links, like
    :func:`duplitree.snapshot.scan`; checking it up front keeps a bogus
    root from ever reaching ``es.exe``.
    """
    try:
        root_lstat = os.lstat(root_abs)
    except OSError as exc:
        raise NotADirectoryError(
            f"scan root is not a directory: {root_abs}"
        ) from exc
    if not (root_lstat.st_mode & 0o170000) == 0o040000:
        raise NotADirectoryError(f"scan root is not a directory: {root_abs}")


def _write_db(
    root_abs: str,
    db_path: str,
    entries: list[tuple],
    errors: list[tuple[str, str]],
    *,
    walk_s: float = 0.0,
    stop: object | None = None,
    phase_progress: object | None = None,
) -> dict[str, float]:
    """Write entries, errors, stats, indexes, and meta in one transaction.

    Reuses the schema and flush helpers of :mod:`duplitree.snapshot` so the
    database stays compatible with :func:`duplitree.snapshot.scan`.
    """
    import sqlite3

    conn = sqlite3.connect(db_path, isolation_level=None)
    try:
        for pragma in snapshot._SCAN_PRAGMAS:
            conn.execute(pragma)
        conn.execute("BEGIN")
        try:
            for statement in snapshot._SCHEMA_TABLES:
                conn.execute(statement)
            return snapshot._write_snapshot_body(
                conn, root_abs, entries, errors,
                walk_s=walk_s, stop=stop, phase_progress=phase_progress,
            )
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
    finally:
        conn.close()



