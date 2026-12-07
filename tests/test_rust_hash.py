"""Differential parity tests: the native ``_duplitree_scan.hash_files``
versus Python's ``hashlib.blake2b(digest_size=16)``.

The native pool must produce byte-identical digests, the same byte
counts (prefix pass: at most 64 KiB per file, whole pass: the full file
size) and the same per-path error behaviour as the hashing the duplicate
finder performs, with the results aligned with the input path order.
Windows-only: the native scanner is a Win32 extension module.
"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import pytest

import _duplitree_scan as rust

pytestmark = pytest.mark.skipif(os.name != "nt", reason="native scanner is Windows-only")

PARTIAL_SIZE = 64 * 1024


def blake(data: bytes) -> str:
    """The same blake2b(digest_size=16) hex digest the finder uses."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def write_files(tmp_path: Path, spec: dict[str, bytes]) -> list[Path]:
    paths = []
    for name, data in spec.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        paths.append(path)
    return paths


def test_digests_match_python_for_all_size_classes(tmp_path):
    # Empty, below the prefix, exactly the prefix and well above 1 MiB.
    prefix = bytes(range(256)) * 256  # exactly 64 KiB
    big = prefix + b"A" * (1024 * 1024 + 12345)
    spec = {"empty.bin": b"", "small.txt": b"hello world",
            "exact.bin": prefix, "big.bin": big}
    paths = write_files(tmp_path, spec)

    whole, raised = rust.hash_files([str(p) for p in paths], False, 4)
    assert raised is None
    for path, data, (digest, read, error) in zip(paths, spec.values(), whole):
        assert error is None
        assert digest == blake(data)
        assert read == len(data)

    prefix_rows, raised = rust.hash_files([str(p) for p in paths], True, 4)
    assert raised is None
    for path, data, (digest, read, error) in zip(paths, spec.values(), prefix_rows):
        assert error is None
        assert digest == blake(data[:PARTIAL_SIZE])
        assert read == min(len(data), PARTIAL_SIZE)


def test_unreadable_path_reports_the_python_open_error(tmp_path):
    path = tmp_path / "absent.bin"
    with pytest.raises(OSError) as exc:
        path.open("rb")
    rows, raised = rust.hash_files([str(path)], False, 1)
    assert raised is None
    digest, read, error = rows[0]
    assert digest is None and read == 0
    assert error == str(exc.value)


def test_order_is_preserved_across_the_pool(tmp_path):
    # Distinct content per file so any reordering would break the
    # digest-to-path alignment.
    spec = {f"f{i:02d}.bin": bytes([i]) * (100 + 7 * i) for i in range(37)}
    paths = write_files(tmp_path, spec)
    rows, raised = rust.hash_files([str(p) for p in paths], False, 4)
    assert raised is None
    assert len(rows) == len(paths)
    for path, data, (digest, read, error) in zip(paths, spec.values(), rows):
        assert error is None
        assert digest == blake(data)
        assert read == len(data)


def test_preset_stop_cancels_every_file(tmp_path):
    paths = write_files(tmp_path, {f"f{i}.bin": b"x" * 100 for i in range(10)})
    stop = threading.Event()
    stop.set()
    rows, raised = rust.hash_files([str(p) for p in paths], False, 4, stop_event=stop)
    assert raised is None
    assert rows == [(None, 0, None)] * len(paths)


def test_raising_stop_probe_returns_the_original_exception(tmp_path):
    class BrokenStop:
        def is_set(self):
            raise ValueError("stop probe failed")

    rows, raised = rust.hash_files([str(tmp_path / "file")], True, 1, stop_event=BrokenStop())
    assert rows == [(None, 0, None)]
    assert isinstance(raised, ValueError)
    assert str(raised) == "stop probe failed"


def test_stop_mid_run_keeps_exactly_the_files_before_the_boundary(tmp_path):
    # 100 files, progress sets the stop event once 50 are done: exactly
    # 50 hashed rows and 50 cancelled ones, one progress emission (at
    # 50) and none past the boundary.
    paths = write_files(tmp_path, {f"f{i:03d}.bin": b"y" * 200 for i in range(100)})
    stop = threading.Event()
    marks = []

    def progress(done, total):
        marks.append((done, total))
        if done >= 50:
            stop.set()

    rows, raised = rust.hash_files([str(p) for p in paths], False, 4,
                           stop_event=stop, progress_cb=progress)
    assert raised is None
    kept = [row for row in rows if row[0] is not None]
    cancelled = [row for row in rows if row[0] is None and row[2] is None]
    assert len(kept) == 50, "exactly the files hashed before the stop"
    assert len(cancelled) == 50
    assert marks == [(50, 100)], "no emission past the boundary"
    for path, (digest, read, error) in zip(paths, rows):
        if digest is not None:
            assert error is None and read == 200
            assert digest == blake(path.read_bytes())


def test_empty_input_returns_no_rows(tmp_path):
    rows, raised = rust.hash_files([], False, 4)
    assert raised is None
    assert rows == []
