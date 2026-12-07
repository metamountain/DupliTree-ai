"""Review dialog for analysis proposals (never auto-applied).

Every proposal set from :func:`duplitree.analysis.run_analysis` lands here
before anything touches the disk:

* operations are listed with checkboxes; only operations with
  ``confidence >= 0.9`` are checked by default, all others start unchecked;
* the summary line counts the checked operations and computes bytes freed
  through :func:`duplitree.proposals.summary` from pre-fetched (or
  worker-loaded) file sizes — SQLite is never touched on the UI thread;
* **Apply** confirms the checked operations (the caller runs them through
  the cloud view's bin executor so every run is journaled and undoable);
* **Export report…** writes an HTML report via
  :func:`duplitree.report.write_report` on a worker thread;
* **Cancel** closes without applying anything.

When precomputed :mod:`duplitree.stats` data is supplied (analysis runs),
a read-only **Folder info** tab displays ``folder_table``,
``age_histogram``, and ``top_files`` alongside the **Proposals** tab.
"""
from __future__ import annotations

import dataclasses
import time
from types import SimpleNamespace

from PySide6.QtCore import QObject, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from duplitree import proposals, report
from duplitree.plan import Operation, Plan
from duplitree.snapshot import Snapshot
from duplitree.ui import style, theme
from duplitree.ui.cloud_loader import human

__all__ = ["AUTO_CHECK_CONFIDENCE", "ProposalDialog"]

#: Minimum confidence required for an operation to be checked by default.
AUTO_CHECK_CONFIDENCE = 0.9


class _SizeLookup:
    """In-memory snapshot adapter for :func:`duplitree.proposals.summary`."""

    def __init__(self, sizes: dict[str, int]) -> None:
        self._sizes = dict(sizes)

    def by_path(self, path: str):
        size = self._sizes.get(path)
        return SimpleNamespace(size=size) if size is not None else None


class _SizeWorker(QObject):
    """Load file sizes for remove operations off the UI thread."""

    ready = Signal(object)  # dict[str, int]

    def __init__(self, db_path: str, paths: list[str], parent=None) -> None:
        super().__init__(parent)
        self._db_path = db_path
        self._paths = list(paths)

    def run(self) -> None:
        sizes: dict[str, int] = {}
        snap = None
        try:
            snap = Snapshot(self._db_path)
            for path in self._paths:
                entry = snap.by_path(path)
                if entry is not None:
                    sizes[path] = entry.size
        except Exception:
            pass
        finally:
            if snap is not None:
                snap.close()
        self.ready.emit(sizes)


class _ReportWorker(QObject):
    """Write the HTML report off the UI thread."""

    done = Signal(str, str)  # (written_path, error_text)

    def __init__(self, out_path: str, db_path: str, plan: Plan,
                 dupes, title: str, parent=None) -> None:
        super().__init__(parent)
        self._out_path = out_path
        self._db_path = db_path
        self._plan = plan
        self._dupes = dupes
        self._title = title

    def run(self) -> None:
        snap = None
        try:
            snap = Snapshot(self._db_path)
            written = report.write_report(
                self._out_path,
                snap,
                self._plan,
                dupes=self._dupes,
                title=self._title,
            )
            self.done.emit(written, "")
        except Exception as exc:
            self.done.emit("", f"{type(exc).__name__}: {exc}")
        finally:
            if snap is not None:
                snap.close()


def fmt_dt(ts: float) -> str:
    """Local ``YYYY-MM-DD HH:MM`` stamp of a timestamp; the bin table's date
    column and :func:`_fmt_date` share it."""
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _fmt_date(ts: float | None) -> str:
    if ts is None or ts <= 0:
        return "–"
    try:
        return fmt_dt(ts)[:10]               # the date part of the shared stamp
    except (OSError, OverflowError, ValueError):
        return "–"


def _make_readonly_table(headers: list[str], stretch_col: int) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    header = table.horizontalHeader()
    for idx in range(len(headers)):
        mode = (
            QHeaderView.ResizeMode.Stretch
            if idx == stretch_col
            else QHeaderView.ResizeMode.ResizeToContents
        )
        header.setSectionResizeMode(idx, mode)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    return table


class ProposalDialog(QDialog):
    """Explicit confirmation dialog for analysis and AI proposals."""

    def __init__(
        self,
        title: str,
        ops: list[Operation],
        *,
        db_path: str | None = None,
        op_sizes: dict[str, int] | None = None,
        dupes=None,
        notes: list[str] | tuple[str, ...] = (),
        folder_info: dict | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._title = title
        self._ops = list(ops)
        self._db_path = db_path
        self._dupes = dupes
        self._notes = [n for n in notes if n]
        self._folder_info = folder_info
        self._size_lookup = _SizeLookup(op_sizes or {})
        self._export_busy = False
        self.applied = False

        self.setWindowTitle(title)
        style.use_font(self, 12)
        self._build_ui()
        self._populate_ops()
        self._refresh_summary()
        self.resize(980, 620)

        if op_sizes is None and db_path:
            remove_paths = [op.src for op in self._ops if op.kind == "remove"]
            if remove_paths:
                worker = _SizeWorker(db_path, remove_paths)
                worker.ready.connect(self._on_sizes_loaded)
                QThreadPool.globalInstance().start(worker.run)

    # -- UI construction -------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        proposals_pane = self._build_proposals_pane()
        if self._folder_info is not None:
            self._tabs = QTabWidget()
            self._tabs.addTab(proposals_pane, "Proposals")
            self._tabs.addTab(self._build_folder_info_pane(self._folder_info),
                              "Folder info")
            root.addWidget(self._tabs, 1)
        else:
            self._tabs = None
            root.addWidget(proposals_pane, 1)

        self._summary_label = QLabel("")
        style.use_font(self._summary_label, 12)
        self._summary_label.setStyleSheet(
            f"color: {theme.color('text_bright').name()};"
        )
        root.addWidget(self._summary_label)

        self._status = QLabel("")
        style.use_font(self._status, 12)
        self._status.setStyleSheet(f"color: {theme.color('text_dim').name()};")
        root.addWidget(self._status)

        buttons = QHBoxLayout()
        self._export_btn = QPushButton("Export report…")
        self._export_btn.setEnabled(bool(self._db_path))
        self._export_btn.clicked.connect(self._export_report)
        buttons.addWidget(self._export_btn)
        buttons.addStretch(1)
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self.reject)
        self._apply_btn = QPushButton("Apply")
        self._apply_btn.clicked.connect(self._on_apply)
        buttons.addWidget(self._cancel_btn)
        buttons.addWidget(self._apply_btn)
        root.addLayout(buttons)

    def _build_proposals_pane(self) -> QWidget:
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(0, 0, 0, 0)

        self._table = _make_readonly_table(
            ["Action", "Source", "Target", "Stage", "Confidence", "Reason"],
            stretch_col=5,
        )
        self._table.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self._table, 1)

        if self._notes:
            note_label = QLabel(" · ".join(self._notes))
            note_label.setWordWrap(True)
            note_label.setStyleSheet(
                f"color: {theme.color('status_differ').name()};"
            )
            layout.addWidget(note_label)
        return pane

    def _build_folder_info_pane(self, info: dict) -> QWidget:
        pane = QWidget()
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(4, 4, 4, 4)

        scope = info.get("path") or "(root)"
        head = QLabel(f"Folder: {scope}")
        style.use_font(head, 16)
        head.setStyleSheet(f"color: {theme.color('text_bright').name()};")
        layout.addWidget(head)

        text_col = theme.color("text")

        # 1. Direct children table (stats.folder_table)
        ft_label = QLabel("Direct contents")
        ft_label.setStyleSheet(f"color: {theme.color('text_dim').name()};")
        layout.addWidget(ft_label)
        self._folder_table_widget = _make_readonly_table(
            ["Name", "Type", "Files", "Folders", "Size", "Share", "Oldest", "Newest"],
            stretch_col=0,
        )
        rows = info.get("folder_table") or []
        self._folder_table_widget.setRowCount(len(rows))
        for r, row in enumerate(rows):
            cells = (
                row.entry.name,
                "folder" if row.entry.is_dir else "file",
                f"{row.files:,}",
                f"{row.folders:,}",
                human(row.bytes),
                f"{row.share:.1f} %",
                _fmt_date(row.oldest),
                _fmt_date(row.newest),
            )
            for c, val in enumerate(cells):
                item = QTableWidgetItem(val)
                item.setForeground(text_col)
                if c >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self._folder_table_widget.setItem(r, c, item)
        layout.addWidget(self._folder_table_widget, 2)

        # 2. Age histogram (stats.age_histogram)
        age_label = QLabel("Age distribution")
        age_label.setStyleSheet(f"color: {theme.color('text_dim').name()};")
        layout.addWidget(age_label)
        self._age_table_widget = _make_readonly_table(
            ["Age", "Files", "Size"], stretch_col=0,
        )
        age_rows = info.get("age_histogram") or []
        self._age_table_widget.setRowCount(len(age_rows))
        for r, (label, files, nbytes) in enumerate(age_rows):
            for c, val in enumerate((label, f"{files:,}", human(nbytes))):
                item = QTableWidgetItem(val)
                item.setForeground(text_col)
                if c >= 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self._age_table_widget.setItem(r, c, item)
        layout.addWidget(self._age_table_widget, 1)

        # 3. Largest files (stats.top_files)
        top_label = QLabel("Largest files")
        top_label.setStyleSheet(f"color: {theme.color('text_dim').name()};")
        layout.addWidget(top_label)
        self._top_files_widget = _make_readonly_table(
            ["File", "Size", "Modified"], stretch_col=0,
        )
        top_rows = info.get("top_files") or []
        self._top_files_widget.setRowCount(len(top_rows))
        for r, entry in enumerate(top_rows):
            for c, val in enumerate((entry.path, human(entry.size), _fmt_date(entry.mtime))):
                item = QTableWidgetItem(val)
                item.setForeground(text_col)
                if c >= 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self._top_files_widget.setItem(r, c, item)
        layout.addWidget(self._top_files_widget, 2)
        return pane

    # -- operations & summary --------------------------------------------------

    def _populate_ops(self) -> None:
        self._table.blockSignals(True)
        try:
            self._table.setRowCount(len(self._ops))
            text_col = theme.color("text")
            high_col = theme.color("status_same")
            low_col = theme.color("status_differ")
            for row, op in enumerate(self._ops):
                action_item = QTableWidgetItem(op.kind)
                action_item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                )
                checked = op.confidence >= AUTO_CHECK_CONFIDENCE
                action_item.setCheckState(
                    Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
                )
                action_item.setForeground(text_col)
                self._table.setItem(row, 0, action_item)

                cells = (
                    (1, op.src, text_col, False),
                    (2, op.dst or "–", text_col, False),
                    (3, op.stage, text_col, False),
                    (4, f"{op.confidence * 100:.0f} %",
                     high_col if checked else low_col, True),
                    (5, op.reason or "–", text_col, False),
                )
                for col, text, color, align_right in cells:
                    item = QTableWidgetItem(text)
                    item.setForeground(color)
                    if align_right:
                        item.setTextAlignment(
                            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                        )
                    self._table.setItem(row, col, item)
        finally:
            self._table.blockSignals(False)

    def _is_checked(self, row: int) -> bool:
        item = self._table.item(row, 0)
        return item is not None and item.checkState() == Qt.CheckState.Checked

    def selected_ops(self) -> list[Operation]:
        """The operations currently checked by the user."""
        return [op for row, op in enumerate(self._ops) if self._is_checked(row)]

    def current_summary(self) -> dict:
        """``proposals.summary`` over the currently checked operations."""
        return proposals.summary(self.selected_ops(), self._size_lookup)

    def _refresh_summary(self) -> None:
        info = self.current_summary()
        count = info["count"]
        total = len(self._ops)
        freed = info["bytes_freed"]
        if total == 0:
            self._summary_label.setText("No operations proposed.")
        else:
            self._summary_label.setText(
                f"{count} of {total} operation{'s' if total != 1 else ''} selected"
                f" · {human(freed)} freed"
            )
        self._apply_btn.setEnabled(count > 0 and not self._export_busy)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._refresh_summary()

    def _on_sizes_loaded(self, sizes: object) -> None:
        if isinstance(sizes, dict):
            self._size_lookup = _SizeLookup(sizes)
            self._refresh_summary()

    # -- buttons & lifecycle ---------------------------------------------------

    def _on_apply(self) -> None:
        if self._export_busy or not self.selected_ops():
            return
        self.applied = True
        super().accept()

    def _choose_report_path(self) -> str:
        path, _flt = QFileDialog.getSaveFileName(
            self, "Export report", "duplitree-report.html", "HTML report (*.html)"
        )
        return path

    def _export_report(self) -> None:
        if self._export_busy or not self._db_path:
            return
        out_path = self._choose_report_path()
        if not out_path:
            return
        plan = Plan()
        checked_ids = {op.id for op in self.selected_ops()}
        plan.add_many([
            dataclasses.replace(
                op,
                status="accepted" if op.id in checked_ids else "proposed",
            )
            for op in self._ops
        ])
        self._export_busy = True
        self._export_btn.setEnabled(False)
        self._apply_btn.setEnabled(False)
        self._status.setText("Exporting report …")
        worker = _ReportWorker(out_path, self._db_path, plan, self._dupes, self._title)
        worker.done.connect(self._on_report_done)
        QThreadPool.globalInstance().start(worker.run)

    def _on_report_done(self, written: str, error: str) -> None:
        self._export_busy = False
        self._export_btn.setEnabled(bool(self._db_path))
        self._refresh_summary()
        if error:
            self._status.setText(f"Export failed: {error}")
        else:
            self._status.setText(f"Report written to {written}")
