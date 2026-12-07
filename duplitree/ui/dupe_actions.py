"""Read-only fingerprinting and comparison for duplicate candidates."""
from __future__ import annotations

import hashlib
import os
from collections.abc import Callable

CHUNK = 4 << 20
SAMPLE = 1 << 20


def sample_print(path: str) -> bytes:
    """Quick fingerprint: hash of the first, middle and last MB.

    Files of equal size with different prints are certainly different. Equal prints make a
    strong candidate; only same_content() proves it.
    """
    h = hashlib.blake2b(digest_size=16)
    size = os.path.getsize(path)
    h.update(size.to_bytes(8, "little"))
    with open(path, "rb") as f:
        for off in sorted({0, max(0, size // 2 - SAMPLE // 2), max(0, size - SAMPLE)}):
            f.seek(off)
            h.update(f.read(SAMPLE))
    return h.digest()


def same_content(a: str, b: str, progress: Callable[[float], None] | None = None,
                 cancel: Callable[[], bool] | None = None) -> bool:
    """Byte-by-byte comparison; stops at the first difference."""
    if os.path.samefile(a, b):
        return True
    size = os.path.getsize(a)
    if size != os.path.getsize(b):
        return False
    done = 0
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            if cancel is not None and cancel():
                raise InterruptedError("cancelled")
            ca, cb = fa.read(CHUNK), fb.read(CHUNK)
            if ca != cb:
                return False
            if not ca:
                return True
            done += len(ca)
            if progress is not None:
                progress(done / max(size, 1))


