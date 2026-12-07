"""The Duplitree bin view: what is in the bins and what to do with it
(the "Open Duplitree bin…" button of the settings dialog and of the bin
size warning toast; see duplitree.ui.settings_dialog, duplitree.ui.clouds).

One table row per binned item, over the bin folders the dialog shows
(``bin_root`` limits the view to one - the scanned folder's bin - and
``None`` lists every local volume's bin): the volume, the original path
the item had before the executor run moved it into ``.duplitree-bin``,
its size and its last modification date.  The items are read from the
run journals on a worker thread (a large bin can be slow to measure);
the table fills once the load lands on the UI thread.

Actions on the selected rows:

* "Restore" moves the items back to their original places through the
  executor's undo path (``duplitree.execute.restore_item``: same
  identity checks, the move journaled in the run's ``undo.jsonl``);
* "Open in Explorer" reveals the item in the file manager;
* "Empty bin…" asks for a confirmation naming the count and the size,
  then moves the selected items' run folders to the OS trash
  (Recycle Bin / Trash) - the items stay restorable there, nothing is
  ever deleted permanently, and the Duplitree-level undo of the emptied
  runs is given up.

The disk work of an action runs on a worker thread; only the string
result crosses to the UI thread, which then refreshes the table from
disk again (every bin the dialog shows, in a background thread - the
table and the status update on the result, even when the bin ends up
empty).  While a worker runs the action buttons stay disabled (a
click must not act on a half-refreshed table or start a second
worker), and a close or Escape is deferred until the worker and its
reload finish: the dialog is never destroyed while a QThread lives,
and the UI thread is never blocked.
"""
from __future__ import annotations

import os

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QMessageBox,
                               QPushButton, QTableWidgetItem, QVBoxLayout)

from duplitree import platform
from duplitree.execute.binview import (BinItem, bin_roots, list_bin_items,
                                       _size_of)
from duplitree.execute.migration import _is_redirect
from duplitree.execute.paths import BIN_NAME, _within_abs
from duplitree.ui import style, theme
from duplitree.ui.cloud_loader import human
from duplitree.ui.proposal_dialog import _make_readonly_table, fmt_dt

__all__ = ["BinDialog"]


def _bin_root_of(path: str) -> str:
    """The ``.duplitree-bin`` folder that holds ``path``: the nearest
    ancestor named :data:`BIN_NAME` (an in-tree bin of a volume-root
    scan), else the bin of the volume the path lies on."""
    current = os.path.abspath(os.path.dirname(path))
    while True:
        if os.path.basename(current) == BIN_NAME:
            return current
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    drive, _rest = os.path.splitdrive(os.path.abspath(path))
    return os.path.join(drive + os.sep if drive else os.sep, BIN_NAME)


def _volume_of(path: str) -> str:
    return os.path.splitdrive(os.path.abspath(path))[0] or os.sep


def _date_of(item: BinItem) -> str:
    return fmt_dt(item.mtime)


class _Loader(QThread):
    """Worker: every item of every listed bin (bin size walks included)."""

    done = Signal(object)

    def __init__(self, bin_roots_: list[str]):
        super().__init__()
        self._bin_roots = bin_roots_

    def run(self):
        items: list[BinItem] = []
        for bin_root in self._bin_roots:
            try:
                items.extend(list_bin_items(bin_root))
            except OSError:
                continue
        self.done.emit(items)


class _Action(QThread):
    """Worker for one Restore / Empty-bin run; ``work`` (disk only, no Qt)
    returns ``(note, bin roots to reload)``."""

    done = Signal(object)

    def __init__(self, work):
        super().__init__()
        self._work = work

    def run(self):
        try:
            outcome = self._work()
        except Exception as exc:
            outcome = (f"failed: {exc}", None)
        if outcome is None:
            outcome = ("", None)
        self.done.emit(outcome)


class BinDialog(QDialog):
    """The bin view; see the module docstring.

    ``bin_root`` (a path on the volume, or one of the bin folders) limits
    the view to that volume's bin (the warning toast of the cloud view);
    ``None`` lists every volume's bin.  ``items`` pre-fills the table
    without a load thread (tests).
    """

    def __init__(self, bin_root: str | None = None,
                 parent=None, items: list[BinItem] | None = None):
        super().__init__(parent)
        self.setWindowTitle("Duplitree bin")
        style.use_font(self, 12)                      # the app's Spleen font
        self._bin_roots: list[str] = bin_roots(bin_root)
        # the same bin folders as absolute paths: a run folder is a
        # direct child of one of them (the containment checks)
        self._bin_root_set = {os.path.abspath(r) for r in self._bin_roots}
        self._items: list[BinItem] = []
        self._busy = False
        self._thread: QThread | None = None
        # every worker this dialog started, kept owned until its
        # ``finished`` signal lands: the objects must never be dropped
        # while a thread can still run (Qt aborts on a live QThread)
        self._threads: set[QThread] = set()
        # a close requested while a worker runs: completed in the
        # finished handler of the last worker
        self._close_pending = False

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        self._table = _make_readonly_table(
            ["Volume", "Original path", "Size", "Date"], 1)
        root.addWidget(self._table, 1)

        self._status = QLabel("")
        self._status.setStyleSheet(f"color: {theme.color('text_dim')};")
        root.addWidget(self._status)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self._restore_btn = QPushButton("Restore")
        self._open_btn = QPushButton("Open in Explorer")
        self._empty_btn = QPushButton("Empty bin…")
        self._restore_btn.clicked.connect(self._restore_selected)
        self._open_btn.clicked.connect(self._open_selected)
        self._empty_btn.clicked.connect(self._empty_selected)
        for button in (self._restore_btn, self._open_btn, self._empty_btn):
            buttons.addWidget(button)
        root.addLayout(buttons)
        self.resize(760, 420)

        if items is not None:
            self._items = list(items)
            self._fill_table()
            self._set_status_from_items()
        else:
            # the actions stay disabled until the load lands: acting on
            # a half-filled table would replace the loader the status
            # and the table still belong to
            self._set_busy(True, "loading the bins…")
            self._launch(_Loader(self._bin_roots), self._on_loaded)

    def _launch(self, thread: QThread, slot) -> None:
        """Hand over a worker: it is owned through its ``finished``
        signal (the object is never dropped while the thread can still
        run) and becomes the active thread the actions and the close
        guard look at.  A close deferred while workers run completes in
        the last worker's ``finished`` handler - never in a ``done``
        handler, which runs while the QThread is still alive."""
        self._thread = thread
        self._threads.add(thread)
        thread.finished.connect(lambda t=thread: self._thread_ended(t))
        thread.done.connect(slot)
        thread.start()

    def _finish_close(self) -> None:
        """Complete a close or Escape deferred while a worker ran, once
        neither a worker nor the busy flag remains: the dialog is safe
        to destroy (no live QThread)."""
        if self._close_pending and not self._busy and not self._threads:
            self._close_pending = False
            self.close()

    def _thread_ended(self, thread: QThread) -> None:
        """The worker's ``finished`` signal landed: the QThread is over
        and the object can be dropped.  A close or Escape that was
        deferred while workers ran completes only once the last one of
        them is gone, so the dialog is never destroyed while a QThread
        can still run."""
        self._threads.discard(thread)
        self._finish_close()

    def closeEvent(self, event) -> None:
        """Close without ever blocking the UI thread.

        While a worker (a load or an action) is still running the close
        - also the Escape key, which reaches this same handler - is
        only remembered and the event ignored; the close completes when
        the last condition it waited for clears, in the last worker's
        ``finished`` handler (:meth:`_thread_ended`) or in
        :meth:`_settle` once a settled action leaves no worker behind,
        so the dialog is never destroyed while a QThread lives.  The
        gate covers the whole span of a worker, not just ``_busy``: a
        worker's ``done`` handler clears ``_busy`` while its QThread is
        still finishing, and a close in that window must be deferred
        too.
        """
        if self._busy or self._threads:
            self._close_pending = True
            event.ignore()
            return
        event.accept()

    def reject(self) -> None:
        """Escape: like a close - deferred, not blocked, while a worker
        runs (the default handler would finish the dialog while its
        QThread is still alive)."""
        if self._busy or self._threads:
            self._close_pending = True
            return
        super().reject()

    # -- loading -----------------------------------------------------------------

    def _settle(self, note: str = "") -> None:
        """A worker of a chain has delivered: re-enable the actions.
        The deferred-close check is retried here, too: settling can be
        the last thing that clears ``_busy`` (a confirmation declined
        without starting a new worker), and that may be the last
        condition a deferred close waited for.  While the settling
        worker's QThread is still alive it is still in ``_threads``, so
        the check acts only when no worker remains."""
        self._set_busy(False, note)
        self._finish_close()

    def _on_loaded(self, items: object) -> None:
        self._thread = None
        self._items = list(items) if items else []
        self._fill_table()
        self._set_status_from_items()
        self._settle()

    def _set_status_from_items(self) -> None:
        if self._items:
            self._status.setText(
                f"{len(self._items)} item{'s' if len(self._items) != 1 else ''} "
                f"({human(sum(i.size for i in self._items))}) in the bin")
        else:
            self._status.setText("the bin is empty")

    def _fill_table(self) -> None:
        self._table.setRowCount(len(self._items))
        for row, item in enumerate(self._items):
            cells = (_volume_of(item.path), item.original,
                     human(item.size), _date_of(item))
            for column, text in enumerate(cells):
                cell = QTableWidgetItem(text)
                if column >= 2:
                    cell.setTextAlignment(Qt.AlignRight)
                cell.setForeground(QColor(theme.color("text")))
                self._table.setItem(row, column, cell)

    # -- selection -----------------------------------------------------------------

    def _selected(self) -> list[BinItem]:
        rows = sorted({index.row() for index in self._table.selectedIndexes()})
        return [self._items[row] for row in rows
                if 0 <= row < len(self._items)]

    def _set_busy(self, on: bool, note: str = "") -> None:
        self._busy = on
        for button in (self._restore_btn, self._open_btn, self._empty_btn):
            button.setEnabled(not on)
        if note:
            self._status.setText(note)

    # -- actions --------------------------------------------------------------------

    def _restore_selected(self) -> None:
        items = self._selected()
        if not items or self._busy:
            return
        self._set_busy(True, f"restoring {len(items)} item(s)…")
        self._launch(_Action(lambda: self._restore(items)), self._after_action)

    def _restore(self, items: list[BinItem]) -> tuple[str, object]:
        """The disk work of one Restore run, without any Qt call.

        Every item goes back through the executor's undo path; the note
        counts the restored items and names the first refusal, and the
        result names the bins to reload afterwards.
        """
        from duplitree.execute import restore_item
        restored, first_skip = 0, ""
        for item in items:
            result = restore_item(item.journal, item.original)
            if result.done:
                restored += 1
            elif result.skipped and not first_skip:
                first_skip = result.skipped[0][1]
        note = f"restored {restored} of {len(items)} item(s)"
        if first_skip:
            note += f" · skipped: {first_skip}"
        roots = {_bin_root_of(item.path) for item in items}
        return note, roots

    def _on_reloaded(self, items: object, note: str) -> None:
        self._thread = None
        self._items = list(items) if items else []
        self._fill_table()
        self._set_status_from_items()
        if note:
            self._status.setText(note)
        # the action buttons stay disabled until this reload lands:
        # they must not act on a table the action's result has not
        # yet been reflected in
        self._settle()

    def _after_action(self, outcome: object) -> None:
        self._thread = None
        note, _roots = (outcome or ("", None))
        if note:
            self._status.setText(note)
        # refresh the table from disk in a background thread (never on
        # the UI thread), over every bin the dialog shows - a partial
        # reload would drop the other volumes' rows.  The buttons stay
        # disabled until the load lands (_on_reloaded settles).
        self._launch(_Loader(self._bin_roots),
                     lambda items: self._on_reloaded(items, note or ""))

    def _open_selected(self) -> None:
        if self._busy:
            return
        for item in self._selected():
            platform.reveal_path(item.path)

    def _run_of(self, item: BinItem) -> str:
        """The run folder that holds an item's journal - the folder an
        Empty bin moves to the trash.  Empty when the journal does not
        sit in a direct, non-redirect child of one of the bins the
        dialog shows (a journal outside the view is not emptyable)."""
        run_dir = os.path.dirname(os.path.abspath(item.journal))
        if _is_redirect(run_dir):
            return ""
        if not os.path.isfile(os.path.join(run_dir, "journal.jsonl")):
            return ""
        if os.path.dirname(run_dir) not in self._bin_root_set:
            return ""
        return run_dir

    def _empty_selected(self) -> None:
        if self._busy:
            return
        source = self._selected() or self._items
        if not source:
            return
        runs_of = {id(item): self._run_of(item) for item in self._items}
        # the run folders that hold the selection's (or, with no
        # selection, every) journal go to the trash
        target_runs = {runs_of[id(item)] for item in source}
        target_runs.discard("")
        if not target_runs:
            self._status.setText("no run folder in the bin to empty")
            return
        # every item whose journal sits in one of those run folders:
        # a folder may hold more items than the selection, and the
        # confirmation must name exactly what the trash receives
        items = [i for i in self._items if runs_of[id(i)] in target_runs]
        # the trash moves the whole run folder, so the confirmed size
        # walks the folders themselves (unlisted payloads such as the
        # run's ``undo/`` folder count, not just the listed bin
        # records): on a large bin that walk is a UI-thread blocker, so
        # it runs on a worker and only then is the confirmation shown
        runs = sorted(target_runs)
        self._set_busy(True, "measuring the bin…")
        self._launch(_Action(lambda: self._empty_size(runs)),
                     lambda outcome: self._empty_confirm(
                         outcome, runs, len(items),
                         sorted({os.path.dirname(run) for run in runs})))

    def _empty_size(self, runs: list[str]) -> tuple[int, object]:
        """The worker-side size of the run folders an Empty bin moves
        (the folders themselves, see :meth:`_empty_selected`)."""
        return sum(_size_of(run) for run in runs), None

    def _empty_confirm(self, outcome: object, runs: list[str],
                       count: int, roots: list[str]) -> None:
        """The confirmation of an Empty bin, shown on the UI thread once
        the worker's size measurement has landed."""
        self._thread = None
        # a close or Escape was deferred while the measurement worker ran:
        # the dialog is going away, so no confirmation opens on top of it
        # (its modal loop would outlive the dialog); settling clears the
        # busy flag and completes the deferred close
        if self._close_pending:
            self._settle()
            return
        size = outcome[0] if outcome else 0
        if not isinstance(size, int):
            # the measurement worker failed: report it, no confirmation
            self._settle(str(size))
            return
        where = ", ".join(roots)
        text = (f"Move the Duplitree bin on {where} "
                f"({count} item{'s' if count != 1 else ''}, "
                f"{human(size)}) to the Recycle Bin?  The Duplitree undo "
                "of these items is given up; they stay restorable in the "
                "Recycle Bin.")
        if (QMessageBox.question(self, "Empty bin…", text,
                                  QMessageBox.Yes | QMessageBox.No)
                != QMessageBox.Yes):
            self._settle()
            return
        self._set_busy(True, "emptying the bin…")
        self._launch(_Action(lambda: self._empty(runs)),
                     self._after_action)

    def _empty(self, runs: list[str]) -> tuple[str, object]:
        """The disk work of one Empty-bin run, without any Qt call.

        Exactly the given run folders go to the OS trash; the bin
        folders themselves stay.  Every folder is re-checked on the
        worker thread (a folder that stopped being a plain run folder
        of one of the shown bins between the confirmation and now -
        renamed, redirected, moved - is never sent to the trash): the
        displayed bin root must still be a plain folder (a junction
        replacing it would redirect the trash to an external run), and
        the run folder must still resolve inside it.  Nothing is
        deleted permanently.
        """
        from duplitree import trash
        moved, failed = 0, ""
        for run_dir in sorted(runs):
            if not os.path.isdir(run_dir) or _is_redirect(run_dir):
                continue
            bin_root = os.path.dirname(run_dir)
            if bin_root not in self._bin_root_set:
                continue
            # the displayed bin root must not have been replaced by a
            # link or junction, and the run folder must still resolve
            # inside it (a redirected run folder would send the trash
            # outside the shown bin)
            if _is_redirect(bin_root) \
                    or not _within_abs(os.path.realpath(run_dir),
                                       os.path.realpath(bin_root)):
                continue
            if not os.path.isfile(os.path.join(run_dir, "journal.jsonl")):
                continue
            try:
                trash.send_to_trash([run_dir])
                moved += 1
            except Exception as exc:
                if not failed:
                    failed = str(exc)
        note = (f"moved {moved} run folder"
                f"{'s' if moved != 1 else ''} to the Recycle Bin")
        if failed:
            note += f" · {failed}"
        return note, {os.path.dirname(run) for run in runs}
