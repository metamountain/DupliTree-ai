"""Debounced, read-only snapshot searches."""
from __future__ import annotations

import queue
import sqlite3
import threading
import time
from dataclasses import dataclass

from duplitree.snapshot import ro_uri


@dataclass(frozen=True)
class SearchHit:
    """One hit of the name search: a file or a folder of the snapshot."""

    id: int
    parent_id: int | None
    name: str
    path: str          # relative to the scan root, "/"-separated, "" for the root
    size: int          # the file's own size; for folders the scanned size
    is_dir: bool


class _SearchWorker(threading.Thread):
    """Runs the name queries off the UI thread, on its own read-only connection.

    The UI enqueues one term per keystroke; the thread coalesces them in a
    debounce window and publishes ``(gen, term, rows, total)`` for the
    newest completed query - the rows capped at ``LIMIT`` and sorted by
    size descending, ``total`` counting every hit.  A generation the view
    no longer asked for, or a term that was typed over, is dropped on the
    view's side, so a stale result can never land on screen.
    """

    LIMIT = 30
    DEBOUNCE_S = 0.08

    def __init__(self, db: str, out: "queue.Queue"):
        super().__init__(daemon=True, name="search")
        self._out = out
        self._db = db
        self._lock = threading.Lock()
        self._req: "queue.Queue" = queue.Queue()
        self._stopped = threading.Event()
        self._gen = 0

    def request(self, term: str) -> int:
        """Queue one term (the UI sends one per keystroke); its generation."""
        with self._lock:
            self._gen += 1
            gen = self._gen
        self._req.put((gen, term))
        return gen

    def rebind(self, db: str) -> None:
        """Point the next query at a different snapshot (the view rebased)."""
        with self._lock:
            self._gen += 1
            self._db = db

    def stop(self) -> None:
        self._stopped.set()
        self._req.put(None)

    @staticmethod
    def _like(term: str) -> str:
        """The term as a ``%term%`` pattern with the LIKE wildcards escaped,
        so a search for ``100% x_1`` matches that literal name, not every
        name containing "100" and "x"."""
        esc = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        return f"%{esc}%"

    @staticmethod
    def _drop(con: sqlite3.Connection | None) -> None:
        if con is not None:
            try:
                con.close()
            except sqlite3.Error:
                pass

    def run(self) -> None:
        con, con_db = None, ""
        try:
            while not self._stopped.is_set():
                job = self._req.get()
                if job is None:
                    break
                gen, term = job
                # The debounce window: coalesce the keystrokes of one word;
                # whatever is newest when it closes is what gets queried.
                deadline = time.monotonic() + self.DEBOUNCE_S
                while not self._stopped.is_set():
                    try:
                        nxt = self._req.get(timeout=max(0.0, deadline - time.monotonic()))
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._stopped.set()
                        break
                    gen, term = nxt
                    deadline = time.monotonic() + self.DEBOUNCE_S
                if self._stopped.is_set():
                    break
                with self._lock:
                    if gen != self._gen:
                        continue
                    db = self._db
                if not term:
                    continue
                try:
                    if con is None or con_db != db:
                        self._drop(con)
                        con = None
                        con = sqlite3.connect(ro_uri(db), uri=True)
                        con.create_function("casefold", 1, str.casefold, deterministic=True)
                        con_db = db
                    con.set_progress_handler(lambda: gen != self._gen or self._stopped.is_set(), 4096)
                    pattern = self._like(term.casefold())
                    total = con.execute(
                        "SELECT COUNT(*) FROM entries WHERE casefold(name) LIKE ? ESCAPE '\\'",
                        (pattern,)).fetchone()[0]
                    rows = [SearchHit(i, p, n, path, size, d == 1) for
                            i, p, n, path, size, d in con.execute(
                                "SELECT e.id, e.parent_id, e.name, e.path, "
                                "COALESCE(s.bytes, e.size), e.is_dir "
                                "FROM entries e LEFT JOIN stats s ON s.entry_id = e.id "
                                "WHERE casefold(e.name) LIKE ? ESCAPE '\\' "
                                "ORDER BY COALESCE(s.bytes, e.size) DESC, e.name "
                                "LIMIT ?", (pattern, self.LIMIT))]
                except sqlite3.Error:
                    total, rows = 0, []      # the DB was swapped or closed under us
                    self._drop(con)
                    con, con_db = None, ""   # a fresh connection next time
                if gen == self._gen and not self._stopped.is_set():
                    self._out.put((gen, term, rows, total))
        finally:
            self._drop(con)
