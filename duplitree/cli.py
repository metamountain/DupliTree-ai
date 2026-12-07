"""Command line interface: ``scan``, ``validate``, ``tree``,
``export-dupes``, ``view``, and ``gui`` subcommands.

Standard library only (``argparse``, ``os``, ``sqlite3``, ``sys``,
``time``); the heavy lifting lives in :mod:`duplitree.snapshot`,
:mod:`duplitree.plan`, :mod:`duplitree.vtree`, and
:mod:`duplitree.export`.  Exit codes:

* ``0`` - success (``validate``: no conflicts),
* ``1`` - ``validate`` found plan conflicts,
* ``2`` - input problem (missing directory/plan/database, unreadable
  plan, unwritable output file).
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
import zlib

from duplitree import __version__
from duplitree.export import duplicate_rows, write_csv, write_json
from duplitree.plan import Plan
from duplitree.snapshot import Snapshot, scan
from duplitree.vtree import Node, build

__all__ = ["main", "human_size"]


def human_size(nbytes: int) -> str:
    """Format a byte count with the units ``B``, ``KB``, ``MB``, ``GB``.

    Bytes are integral; from ``KB`` up one decimal digit is used, capping at
    ``GB`` (larger values are shown as ``GB``).
    """
    if nbytes < 1024:
        return f"{nbytes} B"
    value = nbytes / 1024
    for unit in ("KB", "MB"):
        if value < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def default_db_path(root: str) -> str:
    """Default snapshot database for ``root``.

    Development builds keep it in ``tmp/<basename of root>.sqlite`` relative to
    the current directory.  Frozen builds persist it in the user's profile
    (``%LOCALAPPDATA%/Duplitree/snapshots``) instead: a genuine Windows drive
    root uses ``drive_<letter>.sqlite``. Other names include an 8-hex path
    digest after the UNC share name, POSIX root label or folder basename.
    """
    if not getattr(sys, "frozen", False):
        name = os.path.basename(os.path.abspath(root)) or "root"
        return os.path.join("tmp", f"{name}.sqlite")
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    if not base:
        base = "tmp"
    snap_dir = os.path.join(base, "Duplitree", "snapshots")
    # Trailing separators stay through os.path.abspath on UNC paths, so strip
    # them once and use the clean form for both the name and the digest.
    abs_root = os.path.abspath(root).rstrip(os.sep)
    drive, tail = os.path.splitdrive(abs_root)
    if not tail and drive.startswith("\\\\?\\"):
        volume = drive[4:]
        if volume[:4].upper() == "UNC\\":
            abs_root = drive = "\\\\" + volume[4:]
        elif len(volume) == 2 and volume[1] == ":":
            drive = volume
    if not tail and len(drive) == 2 and drive[0].isalpha() and drive[1] == ":":
        return os.path.join(snap_dir, f"drive_{drive[0].lower()}.sqlite")
    if not tail and drive.startswith(("\\\\", "//")):
        # A UNC share is identified by server and share together, with any
        # trailing separators normalized away: ``//server/share`` and
        # ``//server/share/`` share one database, ``//other/share/`` does not.
        name = "unc_" + abs_root.lstrip("\\/").replace("\\", "_").replace("/", "_")
    elif os.path.basename(abs_root) == "":
        # The POSIX root ``/`` has no basename of its own (a Windows ``/``
        # resolves to a drive root above).
        name = "root"
    else:
        name = os.path.basename(abs_root)
    name = "".join("_" if ch in '<>:"/\\|?*' else ch for ch in name).strip() or "root"
    # Leave room for the digest, extension and SQLite sidecar suffixes.
    name = name.encode("utf-8", "replace")[:220].decode("utf-8", "ignore")
    digest = f"{zlib.crc32(os.fsencode(os.path.normcase(abs_root))):08x}"
    return os.path.join(snap_dir, f"{name}-{digest}.sqlite")


# ---------------------------------------------------------------------- #
# scan                                                                   #
# ---------------------------------------------------------------------- #


def cmd_scan(args: argparse.Namespace) -> int:
    """``duplitree scan ROOT [--db PATH]``"""
    if not os.path.isdir(args.root):
        print(f"scan error: not a directory: {args.root}", file=sys.stderr)
        return 2
    if args.db is not None:
        db_path = args.db
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    else:
        db_path = default_db_path(args.root)
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

    # The scanner reports at most one line per 200 entries; overwrite it
    # with \r and end the line only if it was ever printed.
    reported = False

    def progress(n: int, _path: str) -> None:
        nonlocal reported
        reported = True
        print(f"\rscan: {n} entries", end="", file=sys.stderr, flush=True)

    started = time.perf_counter()
    try:
        snapshot = scan(args.root, db_path, progress=progress)
    except NotADirectoryError as exc:
        print(f"scan error: {exc}", file=sys.stderr)
        return 2
    elapsed = time.perf_counter() - started
    if reported:
        print(file=sys.stderr)
    with snapshot:
        root_path = snapshot.root
        root_stats = snapshot.stats(snapshot.root_id)
        errors = snapshot.errors()

    print(f"root: {root_path}")
    print(f"db: {db_path}")
    print(f"files: {root_stats.files}")
    print(f"folders: {root_stats.subfolders}")
    print(f"bytes: {root_stats.bytes}")
    print(f"errors: {len(errors)}")
    print(f"seconds: {elapsed:.1f}")
    for path, message in errors[:20]:
        print(f"error: {path}: {message}")
    return 0


# ---------------------------------------------------------------------- #
# validate / tree                                                        #
# ---------------------------------------------------------------------- #


def _load_plan(path: str) -> Plan | None:
    """Load a plan file; on failure print a message and return ``None``."""
    if not os.path.isfile(path):
        print(f"plan error: file not found: {path}", file=sys.stderr)
        return None
    try:
        return Plan.load(path)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        # ValueError covers a wrong plan version, malformed operations, and
        # bad JSON (json.JSONDecodeError is a subclass); TypeError and
        # AttributeError cover unknown or missing operation fields and a
        # document that is not a JSON object.
        print(f"plan error: cannot load {path}: {exc}", file=sys.stderr)
        return None


def _open_snapshot(db_path: str) -> Snapshot | None:
    """Open a snapshot database; on failure print a message and return ``None``."""
    if not os.path.isfile(db_path):
        print(f"database error: file not found: {db_path}", file=sys.stderr)
        return None
    try:
        return Snapshot(db_path)
    except sqlite3.Error as exc:
        print(f"database error: cannot open {db_path}: {exc}", file=sys.stderr)
        return None


def cmd_validate(args: argparse.Namespace) -> int:
    """``duplitree validate PLAN --db PATH [--accepted-only]``"""
    plan = _load_plan(args.plan)
    if plan is None:
        return 2
    snapshot = _open_snapshot(args.db)
    if snapshot is None:
        return 2
    include_proposed = not args.accepted_only
    try:
        vt = build(snapshot, plan, include_proposed=include_proposed)
    except sqlite3.Error as exc:
        print(f"database error: cannot read {args.db}: {exc}", file=sys.stderr)
        return 2
    finally:
        snapshot.close()

    applied = plan.ops(status=("accepted", "proposed") if include_proposed else "accepted")
    print(f"ops: {len(applied)}")
    print(f"conflicts: {len(vt.conflicts)}")
    for conflict in vt.conflicts:
        print(f"conflict: {conflict.op_id} {conflict.path}: {conflict.message}")
    print(
        f"new tree: files {vt.new.files}, "
        f"folders {vt.new.subfolders}, bytes {vt.new.bytes}"
    )
    return 0 if not vt.conflicts else 1


def _format_node(node: Node) -> str:
    if node.is_dir:
        line = f"{node.name}  [{node.files} files, {human_size(node.bytes)}]"
    else:
        line = f"{node.name}  {human_size(node.size)}"
    if node.marks:
        line += " {" + ", ".join(sorted(node.marks)) + "}"
    return line


def _tree_lines(node: Node, level: int, depth: int, lines: list[str]) -> None:
    """Append the lines for ``node`` and its descendants down to ``depth``.

    ``level`` is the node's distance below the root (0 for the root); two
    spaces of indentation per level, the root is always printed.
    """
    lines.append("  " * level + _format_node(node))
    if level < depth:
        for child in node.sorted_children():
            _tree_lines(child, level + 1, depth, lines)


def cmd_tree(args: argparse.Namespace) -> int:
    """``duplitree tree --db PATH [--depth N] [--plan PLAN]``"""
    plan = Plan()
    if args.plan is not None:
        plan = _load_plan(args.plan)
        if plan is None:
            return 2
    snapshot = _open_snapshot(args.db)
    if snapshot is None:
        return 2
    try:
        vt = build(snapshot, plan)
    except sqlite3.Error as exc:
        print(f"database error: cannot read {args.db}: {exc}", file=sys.stderr)
        return 2
    finally:
        snapshot.close()

    root = vt.new if args.plan is not None else vt.old
    lines: list[str] = []
    _tree_lines(root, 0, args.depth, lines)
    print("\n".join(lines))
    return 0


# ---------------------------------------------------------------------- #
# export-dupes                                                           #
# ---------------------------------------------------------------------- #


def cmd_export_dupes(args: argparse.Namespace) -> int:
    """``duplitree export-dupes --db PATH [--out FILE] [--format csv|json]
    [--min-size BYTES]``"""
    if not os.path.isfile(args.db):
        print(f"database error: file not found: {args.db}", file=sys.stderr)
        return 2
    if args.min_size < 0:
        print(
            f"export error: --min-size must be >= 0: {args.min_size}",
            file=sys.stderr,
        )
        return 2
    try:
        rows = duplicate_rows(args.db, min_size=args.min_size)
    except sqlite3.Error as exc:
        print(f"database error: cannot read {args.db}: {exc}", file=sys.stderr)
        return 2

    writer = write_csv if args.format == "csv" else write_json
    if args.out is None:
        if sys.stdout is None:
            if sys.stderr is not None:
                print("export error: --out is required without stdout", file=sys.stderr)
            return 2
        writer(rows, sys.stdout)
        return 0
    try:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="") as fh:
            writer(rows, fh)
    except OSError as exc:
        print(f"export error: cannot write {args.out}: {exc}", file=sys.stderr)
        return 2
    return 0


# ---------------------------------------------------------------------- #
# entry point                                                            #
# ---------------------------------------------------------------------- #


def cmd_view(args: argparse.Namespace) -> int:
    if args.db is not None and not os.path.isfile(args.db):
        if sys.stderr is not None:
            print(f"file not found: {args.db}", file=sys.stderr)
        return 2
    from duplitree.ui.app import run_gui

    if args.open_folder is not None:
        return run_gui(folder_path=args.open_folder)
    return run_gui(args.db, None)


def main(argv: list[str] | None = None) -> int:
    # File names may hold characters the Windows console code page cannot
    # encode; replace them instead of aborting the output.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="duplitree", description="Duplitree AI")
    parser.add_argument(
        "--version", action="version", version=f"duplitree {__version__}"
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p_scan = sub.add_parser("scan", help="scan a directory tree into a snapshot database")
    p_scan.add_argument("root", help="root directory to scan")
    p_scan.add_argument(
        "--db",
        default=None,
        help="snapshot database path (default: tmp/<basename of root>.sqlite)",
    )
    p_scan.set_defaults(func=cmd_scan)

    p_validate = sub.add_parser("validate", help="validate a plan against a snapshot")
    p_validate.add_argument("plan", help="plan file (JSON)")
    p_validate.add_argument("--db", required=True, help="snapshot database path")
    p_validate.add_argument(
        "--accepted-only", action="store_true", help="ignore proposed operations"
    )
    p_validate.set_defaults(func=cmd_validate)

    p_tree = sub.add_parser("tree", help="print the old tree, or the new tree with --plan")
    p_tree.add_argument("--db", required=True, help="snapshot database path")
    p_tree.add_argument(
        "--depth", type=int, default=2,
        help="levels below the root to print (default: 2)",
    )
    p_tree.add_argument(
        "--plan", default=None, help="plan file to apply (prints the new tree)"
    )
    p_tree.set_defaults(func=cmd_tree)

    p_export = sub.add_parser(
        "export-dupes",
        help="export the snapshot's duplicate groups as csv or json",
    )
    p_export.add_argument("--db", required=True, help="snapshot database path")
    p_export.add_argument(
        "--out", default=None, help="output file (default: stdout)"
    )
    p_export.add_argument(
        "--format", choices=("csv", "json"), default="csv",
        help="output format (default: csv)",
    )
    p_export.add_argument(
        "--min-size", type=int, default=1,
        help="smallest file size in bytes to consider "
        "(default: 1; 0 also groups empty files)",
    )
    p_export.set_defaults(func=cmd_export_dupes)

    for name in ("view", "gui"):
        p_view = sub.add_parser(name, help="open the desktop app (folder clouds)")
        input_path = p_view.add_mutually_exclusive_group()
        input_path.add_argument("--db", default=None, help="snapshot database path")
        input_path.add_argument("--open", dest="open_folder", help=argparse.SUPPRESS)
        p_view.set_defaults(func=cmd_view)

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
