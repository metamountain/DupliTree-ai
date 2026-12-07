"""Settings window of the cloud view: colours and view options (key F2, or the
"Settings…" entry of the right-click menu; see duplitree.ui.clouds).

"Colours" lists one row per field of :class:`duplitree.ui.theme.Theme`, grouped
by the section comments of the Theme class: the field name, a swatch button
(a ``QColorDialog`` with alpha) and a hex field, kept in sync.  "Look" holds
the nine float look values of the Theme ``# -- look`` section (membrane tint
and opacity, dirt strength/light/shadow, cell brightness/saturation/opacity/
gloss): one row per value - label, a horizontal slider with 0.01 steps and a
two-decimal value label - and a "Reset look" button back to the Theme field
defaults.  A slider move updates the working copy at once and previews it on
the view at most every ~100 ms (one single-shot QTimer debounce); closing
without Apply or Save restores the previous theme, and the colour rows never
list these float fields.  "View" lists
only options the cloud view already reads at runtime: motion (``self.motion``)
and the module constants ``DENSITY``, ``FILE_BUDGET``, ``MAX_CLOUDS`` and
``MIN_DUPE`` of ``duplitree.ui.clouds``, the display quality of the soft
particles and the scene look (Colour / Mono, key M; both persisted with the
other settings).  "Features" holds the display
toggles the cloud view applies live (duplicate links, file-type bar, subfolder
membranes, hover tooltips) and the strictly-linear-folder-hierarchy flag
(``unwrap_subfolders`` of ``duplitree.ui.shortcuts``).  "Shortcuts" is a
read-only table generated from the one binding table of
``duplitree.ui.shortcuts``.  "Bin" holds the removal settings:
whether "Delete…" moves items to the Duplitree bin (on, the default: journal,
undo, byte checks) or to the OS trash (Recycle Bin / Trash), the bin size
that triggers the non-blocking size warning, and the "Open Duplitree bin…"
button that opens the bin view (:mod:`duplitree.ui.bin_dialog`).

Every section sits under a flat checkable header button (a right/down arrow
and the section title) that collapses or expands that group's body; several
sections may be open at once.  A fresh dialog opens with only ``Colours``
expanded and at a compact height (headers plus the open sections, capped at
660 px; the scroll area takes over when many sections are open).  The open
set is remembered across dialog openings in one app run (a class-level set,
never persisted).

Apply hands the theme to ``view.apply_theme`` and mirrors the view options
(motion on the view, the constants on the clouds module); Save additionally
writes ``theme.json`` via ``theme.save``.  Apply and Save also persist the
settings store (startup rows, which apply next run, and the bin rows, which
the cloud view reads live).  Close discards the working copy.
"""
from __future__ import annotations

import dataclasses
import inspect
import math
import re

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QColorDialog, QDialog,
                               QDoubleSpinBox, QGroupBox, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QPushButton,
                               QScrollArea, QSlider, QSpinBox, QStyle,
                               QToolButton, QVBoxLayout, QWidget)

from duplitree.ui import shortcuts, style, theme

__all__ = ["SettingsDialog", "field_groups"]


_GROUP_RE = re.compile(r"^\s*#\s*--\s*(.+?)\s*-+\s*$")
_FIELD_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*str\s*=")

# The ten float look values of the Theme "# -- look" section: (field, label,
# maximum).  Each slider runs 0..maximum*100 with integer steps, so one step
# is 0.01.  The colour rows never list these fields (_FIELD_RE matches
# ": str =" only); the Look sliders edit them directly.
_LOOK_FIELDS = (
    ("memb_tint", "Membrane colour", 1.0),
    ("memb_opacity", "Membrane opacity", 8.0),
    ("dirt_strength", "Dirt strength", 2.0),
    ("dirt_light", "Overlay light", 1.0),
    ("dirt_shadow", "Overlay shadow", 1.0),
    ("cell_brightness", "Cell brightness", 2.0),
    ("cell_saturation", "Cell saturation", 2.0),
    ("cell_opacity", "Cell opacity", 3.0),
    ("cell_gloss", "Cell gloss", 3.0),
    ("mono_dirt", "Mono membrane dirt", 1.0),
)


def _slider_step(value: float, maximum: float) -> int:
    """Map a look float to a clamped 0.01-resolution slider position."""
    hi = round(maximum * 100)
    if not math.isfinite(value):
        return 0
    scaled = value * 100.0
    if scaled <= 0.0:
        return 0
    if scaled >= hi:
        return hi
    return round(scaled)


def field_groups() -> list[tuple[str, list[str]]]:
    """The (group name, field names) of the Theme class, in source order.

    The groups are the ``# -- name`` section comments of ``theme.py``, so a
    section added there shows up here without any change to this module.
    """
    names = {f.name for f in dataclasses.fields(theme.Theme)}
    groups: list[list] = []
    for line in inspect.getsource(theme.Theme).splitlines():
        m = _GROUP_RE.match(line)
        if m:
            groups.append([m.group(1), []])
            continue
        m = _FIELD_RE.match(line)
        if m and m.group(1) in names and groups:
            groups[-1][1].append(m.group(1))
    return [(name, fields) for name, fields in groups]


class SettingsDialog(QDialog):
    """Colours and view options of the cloud view; see the module docstring.

    ``view`` is the host :class:`~duplitree.ui.clouds.CloudView` (a stub with
    an ``apply_theme`` method stands in for it in tests).  With ``view=None``
    the dialog still works: Apply then only activates the theme.
    """

    # The view options as the code defines them; the startup setting
    # (scan_workers) is persisted in the shortcuts settings store, so the
    # code values are the other sensible defaults (keep in sync with
    # duplitree.ui.clouds: DENSITY, FILE_BUDGET, MAX_CLOUDS, MIN_DUPE,
    # motion).
    _VIEW_DEFAULTS = {"motion": True, "DENSITY": 0.75,
                      "FILE_BUDGET": 1600, "MAX_CLOUDS": 250, "MIN_DUPE_MB": 1}

    # The sections open across dialog openings in one app run (class-level,
    # never persisted): a header click adds or drops its key here, and the
    # next dialog starts from this set.  Only the first section is open by
    # default.
    _open_sections: set[str] = {"colours"}

    def __init__(self, view=None, parent=None):
        # a widget view doubles as the parent; a stub (tests) never does
        parent = parent if parent is not None else (view if isinstance(view, QWidget) else None)
        super().__init__(parent)
        self._view = view
        self._syncing = False                      # guard: rows must not feed back
        self._theme = dataclasses.replace(theme.current())   # the working copy
        self._committed_theme = dataclasses.replace(self._theme)
        self._previewed = False
        self._build_ui()
        self._refresh_theme_rows()
        self._set_view_values(self._current_view_values())
        self._set_feature_values()
        self._set_bin_values()
        self._set_startup_values()
        self._status.setText("")

    @property
    def theme(self) -> "theme.Theme":
        """The working copy the rows edit (a fresh ``Theme``, never the active one)."""
        return self._theme

    # -- construction ----------------------------------------------------------

    def _build_ui(self) -> None:
        self.setWindowTitle("Settings")

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        body = QVBoxLayout(content)
        body.setContentsMargins(4, 4, 4, 4)
        self._sections: dict[str, tuple[QToolButton, QGroupBox]] = {}
        for key, build in (("colours", self._build_colors),
                           ("look", self._build_look),
                           ("view", self._build_view),
                           ("features", self._build_features),
                           ("bin", self._build_bin),
                           ("startup", self._build_startup),
                           ("shortcuts", self._build_shortcuts)):
            self._add_section(body, key, build())
        body.addStretch(1)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        self._status = QLabel("")
        root.addWidget(self._status)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self._apply_btn = QPushButton("Apply")
        self._reset_btn = QPushButton("Reset to defaults")
        self._save_btn = QPushButton("Save")
        self._close_btn = QPushButton("Close")
        self._apply_btn.clicked.connect(self.apply)
        self._reset_btn.clicked.connect(self.reset)
        self._save_btn.clicked.connect(self.save)
        self._close_btn.clicked.connect(self.close)
        for button in (self._apply_btn, self._reset_btn, self._save_btn,
                       self._close_btn):
            buttons.addWidget(button)
        root.addLayout(buttons)
        # Compact opening: the headers plus the open sections (hidden bodies
        # contribute nothing to the size hint) plus the status row, the
        # button row and the margins, capped at the old 660 px; the scroll
        # area stays for when many sections are open.
        needed = (content.sizeHint().height()
                  + self._status.sizeHint().height()
                  + buttons.sizeHint().height() + 32)
        self.resize(600, min(660, needed))

    # -- collapsible sections ---------------------------------------------------

    def _add_section(self, body: QVBoxLayout, key: str, box: QGroupBox) -> None:
        """One collapsible section: a flat checkable header button (arrow +
        the group title beside it) above the group body.  Clicking the header
        shows or hides only that body; the open state goes into the
        class-level set, so the next dialog opening in this app run starts
        from it."""
        header = QToolButton()
        header.setCheckable(True)
        header.setAutoRaise(True)                # the flat look of a header button
        header.setText(box.title())
        box.setTitle("")                         # the header shows the title once
        header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        is_open = key in self._open_sections
        self._section_arrow(header, is_open)
        header.setChecked(is_open)               # before the connect: no toggle yet
        header.toggled.connect(lambda on, k=key: self._section_toggled(k, on))
        body.addWidget(header)
        body.addWidget(box)
        box.setVisible(is_open)
        self._sections[key] = (header, box)

    @staticmethod
    def _section_arrow(header: QToolButton, is_open: bool) -> None:
        """The header arrow: down when open, right when closed."""
        pixmap = (QStyle.StandardPixmap.SP_ArrowDown if is_open
                  else QStyle.StandardPixmap.SP_ArrowRight)
        header.setIcon(header.style().standardIcon(pixmap))

    def _section_toggled(self, key: str, is_open: bool) -> None:
        """A header clicked: its body follows, and the remembered open set
        (this app run only) gains or loses the section."""
        header, box = self._sections[key]
        box.setVisible(is_open)
        self._section_arrow(header, is_open)
        if is_open:
            self._open_sections.add(key)
        else:
            self._open_sections.discard(key)

    def _build_colors(self) -> QGroupBox:
        """One row per Theme field: name, swatch button, hex field."""
        box = QGroupBox("Colours")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(3, 1)
        self._swatches: dict[str, QPushButton] = {}
        self._hexes: dict[str, QLineEdit] = {}
        row = 0
        for group, names in field_groups():
            if not names:
                continue
            title = QLabel(group)
            style.use_font(title, 16)
            grid.addWidget(title, row, 0, 1, 3)
            row += 1
            for name in names:
                grid.addWidget(QLabel(name), row, 0)
                swatch = QPushButton()
                swatch.setFixedSize(28, 16)
                swatch.setToolTip(f"pick a colour for {name}")
                swatch.clicked.connect(lambda _on, n=name: self._pick_color(n))
                grid.addWidget(swatch, row, 1)
                hexedit = QLineEdit()
                hexedit.setFixedWidth(110)
                hexedit.setPlaceholderText("#rrggbb")
                hexedit.editingFinished.connect(lambda n=name: self._commit_hex(n))
                grid.addWidget(hexedit, row, 2)
                self._swatches[name] = swatch
                self._hexes[name] = hexedit
                row += 1
            row += 1                               # blank line between groups
        return box

    def _build_look(self) -> QGroupBox:
        """The nine float look values of the Theme ``# -- look`` section: one
        row per value with label, horizontal slider (0.01 steps) and a
        two-decimal value label, plus "Reset look" back to the Theme field
        defaults.  A move updates the working copy at once and previews it on
        the view at most every ~100 ms (one single-shot QTimer debounce)."""
        box = QGroupBox("Look")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        self._look_sliders: dict[str, QSlider] = {}
        self._look_values: dict[str, QLabel] = {}
        row = 0
        for name, label, maximum in _LOOK_FIELDS:
            grid.addWidget(QLabel(label), row, 0)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, round(maximum * 100))
            current = getattr(self._theme, name)
            # set before the connect: building must not fire a preview
            slider.setValue(_slider_step(current, maximum))
            slider.valueChanged.connect(lambda _v, n=name: self._look_changed(n))
            grid.addWidget(slider, row, 1)
            value = QLabel(f"{current:.2f}")
            value.setMinimumWidth(40)
            grid.addWidget(value, row, 2)
            self._look_sliders[name] = slider
            self._look_values[name] = value
            row += 1
        self._look_reset_btn = QPushButton("Reset look")
        self._look_reset_btn.clicked.connect(
            lambda _on=False: self._reset_look(preview=True))
        grid.addWidget(self._look_reset_btn, row, 0, 1, 3)
        self._look_timer = QTimer(self)
        self._look_timer.setSingleShot(True)
        self._look_timer.setInterval(100)
        self._look_timer.timeout.connect(self._look_preview)
        return box

    def _build_view(self) -> QGroupBox:
        """The options the cloud view already reads at runtime, nothing else."""
        box = QGroupBox("View")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(2, 1)
        self._quality = QComboBox()
        self._quality.addItems(["High", "Medium", "Low"])
        grid.addWidget(QLabel("Display quality (soft particles)"), 0, 0)
        grid.addWidget(self._quality, 0, 1)
        self._scene_look = QComboBox()
        self._scene_look.addItems(["Colour", "Mono"])
        self._scene_look.setToolTip(
            "The scene look: colour (the default) or mono (black and white, "
            "the file category shown only by the density of fine dots inside "
            "the cell; key M toggles it).")
        grid.addWidget(QLabel("Look"), 1, 0)
        grid.addWidget(self._scene_look, 1, 1)
        self._motion = QCheckBox("Motion (key W)")
        grid.addWidget(self._motion, 2, 0, 1, 3)
        self._density = QDoubleSpinBox()
        self._density.setRange(0.10, 1.00)
        self._density.setSingleStep(0.05)
        self._density.setDecimals(2)
        grid.addWidget(QLabel("Folder density (membrane spread)"), 3, 0)
        grid.addWidget(self._density, 3, 1)
        self._budget = QSpinBox()
        self._budget.setRange(100, 10000)
        self._budget.setSingleStep(100)
        grid.addWidget(QLabel("File budget (shown files per level)"), 4, 0)
        grid.addWidget(self._budget, 4, 1)
        self._cloud_cap = QSpinBox()
        self._cloud_cap.setRange(8, 500)
        self._cloud_cap.setSingleStep(10)
        grid.addWidget(QLabel("Cloud cap (subfolders per level)"), 5, 0)
        grid.addWidget(self._cloud_cap, 5, 1)
        self._min_dupe = QSpinBox()
        self._min_dupe.setRange(1, 64)
        self._min_dupe.setSuffix(" MB")
        grid.addWidget(QLabel("Duplicate threshold (minimum file size)"), 6, 0)
        grid.addWidget(self._min_dupe, 6, 1)
        return box

    def _build_features(self) -> QGroupBox:
        """The display toggles the cloud view applies live (persisted with the
        other settings in the shortcuts store; see duplitree.ui.shortcuts)."""
        box = QGroupBox("Features")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(2, 1)
        self._show_dupes = QCheckBox("Duplicate links (key D)")
        self._show_dupes.setToolTip(
            "Draw the lines that connect files of equal size and sampled "
            "content, and run the background fingerprinting that finds them.  "
            "Off: the links, the duplicate summary in the header and the "
            "links' dust are hidden until they are switched on again.")
        grid.addWidget(self._show_dupes, 0, 0, 1, 3)
        self._show_type_bar = QCheckBox("File-type bar (key T)")
        self._show_type_bar.setToolTip(
            "The bar at the bottom of the view: the byte share of every file "
            "type of the current folder, clickable to fly to its files.")
        grid.addWidget(self._show_type_bar, 1, 0, 1, 3)
        self._show_subfolders = QCheckBox("Subfolder membranes")
        self._show_subfolders.setToolTip(
            "Draw the nested level-2 subfolders: the small membranes with "
            "their labels inside the folders that hold them.")
        grid.addWidget(self._show_subfolders, 2, 0, 1, 3)
        self._show_tooltips = QCheckBox("Hover tooltips")
        self._show_tooltips.setToolTip(
            "The hover card with the name, size and file type of the cell "
            "under the cursor.")
        grid.addWidget(self._show_tooltips, 3, 0, 1, 3)
        self._unwrap = QCheckBox("Open up the big subfolders")
        self._unwrap.setToolTip(
            "Off (default): a folder always shows its direct subfolders - a "
            "strictly linear hierarchy.  On: a subfolder that holds most "
            "(>= 80 %) of its parent is opened up into its own subfolders.")
        grid.addWidget(self._unwrap, 4, 0, 1, 3)
        return box

    def _build_bin(self) -> QGroupBox:
        """The removal settings of the cloud view, read live by it.

        "Use the Duplitree bin" (on, the default): "Delete…" moves items
        to the ``.duplitree-bin`` folder on the same volume - journaled,
        undoable, byte-verified.  Off: they go to the OS trash (the
        Windows Recycle Bin on Windows, the Trash on macOS), restorable
        there.  The warning row names the bin size that triggers the
        non-blocking toast (10 % of the volume as well - whichever limit
        is lower).  "Open Duplitree bin…" opens the bin view.
        """
        box = QGroupBox("Bin")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(2, 1)
        self._bin_use = QCheckBox("Use the Duplitree bin")
        self._bin_use.setToolTip(
            "On: \"Delete…\" moves items to the Duplitree bin "
            "(.duplitree-bin on the same volume) - journaled, undoable, "
            "byte-verified.  Off: they go to the Windows Recycle Bin "
            "(macOS Trash) instead; restore them from there.  Nothing is "
            "ever deleted permanently.")
        grid.addWidget(self._bin_use, 0, 0, 1, 3)
        self._bin_warn = QDoubleSpinBox()
        self._bin_warn.setRange(1.0, 10000.0)
        self._bin_warn.setSingleStep(1.0)
        self._bin_warn.setDecimals(1)
        self._bin_warn.setSuffix(" GB")
        grid.addWidget(QLabel("Warn when the bin is larger than"), 1, 0)
        grid.addWidget(self._bin_warn, 1, 1)
        self._open_bin_btn = QPushButton("Open Duplitree bin…")
        self._open_bin_btn.clicked.connect(self._open_bin)
        grid.addWidget(self._open_bin_btn, 2, 0, 1, 3)
        return box

    def _build_startup(self) -> QGroupBox:
        """The progressive-intro options, read at the next start-up scan.

        The row persists to the shortcuts settings store; the value applies
        on the next run, so the dialog says so in the group title rather
        than re-scanning live.
        """
        box = QGroupBox("Startup (applies next run)")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(2, 1)
        self._workers = QSpinBox()
        self._workers.setRange(0, 64)
        grid.addWidget(QLabel("Scan threads (0 = auto)"), 0, 0)
        grid.addWidget(self._workers, 0, 1)
        return box

    def _build_shortcuts(self) -> QGroupBox:
        """The read-only shortcut table, generated from the one binding table
        (duplitree.ui.shortcuts.BINDINGS), so it can never list a key the view
        does not handle - or miss one it does."""
        box = QGroupBox("Shortcuts")
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(2)
        grid.setColumnStretch(1, 1)
        row = 0
        for binding in shortcuts.BINDINGS:
            key = QLabel(binding.key)
            style.use_font(key, 12)
            key.setStyleSheet(f"color: {theme.color('text_dim').name()};")
            grid.addWidget(key, row, 0)
            grid.addWidget(QLabel(binding.action), row, 1)
            row += 1
        return box

    # -- rows -------------------------------------------------------------------

    def _swatch_css(self, value: str) -> str:
        return (f"QPushButton {{ background: {value}; "
                f"border: 1px solid {theme.color('line').name()}; }}")

    def _refresh_theme_rows(self) -> None:
        """Swatch and hex of every row follow the working theme."""
        self._syncing = True
        try:
            for name, swatch in self._swatches.items():
                value = getattr(self._theme, name)
                swatch.setStyleSheet(self._swatch_css(value))
                self._hexes[name].setText(value)
        finally:
            self._syncing = False

    def _detach_theme(self) -> None:
        """Keep working-copy edits from mutating the active theme in place."""
        if theme.current() is self._theme:
            self._theme = dataclasses.replace(self._theme)

    def _set_field(self, name: str, value: str) -> None:
        """Take one colour into the working theme and sync its row."""
        self._detach_theme()
        setattr(self._theme, name, value)
        self._syncing = True
        try:
            self._swatches[name].setStyleSheet(self._swatch_css(value))
            self._hexes[name].setText(value)
        finally:
            self._syncing = False

    def _pick_color(self, name: str) -> None:
        """Swatch button: a colour dialog with alpha; the pick takes over the row."""
        picked = QColorDialog.getColor(
            QColor(getattr(self._theme, name)), self, f"Colour: {name}",
            QColorDialog.ColorDialogOption.ShowAlphaChannel)
        if picked.isValid():
            self._set_field(name, picked.name())

    def _commit_hex(self, name: str) -> None:
        """Hex field: a valid colour (with or without the leading #) takes
        over the row; anything else is reverted to the current value."""
        if self._syncing:
            return
        text = self._hexes[name].text().strip().lower()
        if text and not text.startswith("#"):
            text = "#" + text
        if text and QColor(text).isValid():
            self._set_field(name, QColor(text).name())
        else:
            self._hexes[name].setText(getattr(self._theme, name))

    # -- look rows ---------------------------------------------------------------

    def _look_changed(self, name: str) -> None:
        """A look slider moved: the working copy and the value label follow at
        once, and the single-shot timer previews on the view at most every
        ~100 ms while dragging."""
        if self._syncing:
            return
        self._detach_theme()
        value = self._look_sliders[name].value() / 100.0
        setattr(self._theme, name, value)
        self._look_values[name].setText(f"{value:.2f}")
        if not self._look_timer.isActive():
            self._look_timer.start()

    def _look_preview(self) -> None:
        """The debounced preview: a copy of the working theme goes to the view
        (``apply_theme`` only clears caches, so the UI thread never stalls)."""
        if self._view is not None:
            self._previewed = True
            self._view.apply_theme(dataclasses.replace(self._theme))

    def _reset_look(self, *, preview: bool = False) -> None:
        """"Reset look" (and the dialog Reset): the sliders, the value labels
        and the working copy back to the Theme field defaults; a pending
        preview is dropped, and an already-previewed view refreshes to match."""
        self._look_timer.stop()
        self._detach_theme()
        self._syncing = True
        try:
            for name, _label, maximum in _LOOK_FIELDS:
                value = getattr(theme.DEFAULT, name)
                setattr(self._theme, name, value)
                self._look_sliders[name].setValue(_slider_step(value, maximum))
                self._look_values[name].setText(f"{value:.2f}")
        finally:
            self._syncing = False
        if preview and self._previewed:
            self._look_preview()

    # -- view options ------------------------------------------------------------

    def _current_view_values(self) -> dict:
        """The view options as they stand: on the view when given, otherwise on
        the clouds module (the code values when neither is available)."""
        values = dict(self._VIEW_DEFAULTS)
        try:
            from duplitree.ui import clouds
            values["DENSITY"] = clouds.DENSITY
            values["FILE_BUDGET"] = clouds.FILE_BUDGET
            values["MAX_CLOUDS"] = clouds.MAX_CLOUDS
            values["MIN_DUPE_MB"] = max(1, min(64, round(clouds.MIN_DUPE / (1 << 20))))
        except Exception:
            pass
        if self._view is not None and hasattr(self._view, "motion"):
            values["motion"] = bool(self._view.motion)
        return values

    def _set_view_values(self, values: dict) -> None:
        self._motion.setChecked(bool(values["motion"]))
        self._density.setValue(float(values["DENSITY"]))
        self._budget.setValue(int(values["FILE_BUDGET"]))
        self._cloud_cap.setValue(int(values["MAX_CLOUDS"]))
        self._min_dupe.setValue(int(values["MIN_DUPE_MB"]))

    def _view_values(self) -> dict:
        return {"motion": self._motion.isChecked(),
                "DENSITY": self._density.value(),
                "FILE_BUDGET": self._budget.value(),
                "MAX_CLOUDS": self._cloud_cap.value(),
                "MIN_DUPE_MB": self._min_dupe.value()}

    def _apply_view_options(self) -> None:
        """Motion on the view, the constants on the module the view reads them
        from; the next folder open or duplicate rebuild picks them up."""
        view = self._view
        if view is None:
            return
        if hasattr(view, "motion"):
            view.motion = self._motion.isChecked()
        if hasattr(view, "_apply_features"):
            view._apply_features(
                show_dupes=self._show_dupes.isChecked(),
                show_type_bar=self._show_type_bar.isChecked(),
                show_subfolders=self._show_subfolders.isChecked(),
                show_tooltips=self._show_tooltips.isChecked(),
                unwrap_subfolders=self._unwrap.isChecked(),
                display_quality=shortcuts.DISPLAY_QUALITIES[self._quality.currentIndex()],
                look=shortcuts.LOOKS[self._scene_look.currentIndex()])
        from duplitree.ui import clouds
        v = self._view_values()
        clouds.DENSITY = v["DENSITY"]
        clouds.FILE_BUDGET = v["FILE_BUDGET"]
        clouds.MAX_CLOUDS = v["MAX_CLOUDS"]
        clouds.MIN_DUPE = int(v["MIN_DUPE_MB"]) * (1 << 20)

    # -- persisted settings (the startup rows apply next run, the bin rows live) --

    def _set_feature_values(self) -> None:
        """The persisted feature toggles (display quality included), falling
        back to the code defaults."""
        self._quality.setCurrentIndex(
            shortcuts.DISPLAY_QUALITIES.index(shortcuts.display_quality()))
        self._scene_look.setCurrentIndex(shortcuts.LOOKS.index(shortcuts.look()))
        self._show_dupes.setChecked(shortcuts.show_dupes())
        self._show_type_bar.setChecked(shortcuts.show_type_bar())
        self._show_subfolders.setChecked(shortcuts.show_subfolders())
        self._show_tooltips.setChecked(shortcuts.show_tooltips())
        self._unwrap.setChecked(shortcuts.unwrap_subfolders())

    def _set_bin_values(self) -> None:
        """The persisted bin settings, falling back to the code defaults."""
        self._bin_use.setChecked(shortcuts.bin_use())
        self._bin_warn.setValue(shortcuts.bin_warn_gb())

    def _set_startup_values(self) -> None:
        """The persisted value, falling back to the code default."""
        stored = shortcuts.load_settings()
        try:
            value = int(stored.get(shortcuts.SCAN_WORKERS_KEY,
                                   shortcuts.SCAN_WORKERS_DEFAULT))
            self._workers.setValue(min(64, max(0, value)))
        except (TypeError, ValueError):
            self._workers.setValue(shortcuts.SCAN_WORKERS_DEFAULT)

    def _save_settings(self) -> None:
        """The persisted rows into the settings store.

        The startup row applies on the next run; the bin and feature rows
        are read live by the cloud view, so they take effect on the next
        rebuild or removal.
        """
        data = shortcuts.load_settings()
        data[shortcuts.SCAN_WORKERS_KEY] = self._workers.value()
        data[shortcuts.BIN_USE_KEY] = self._bin_use.isChecked()
        data[shortcuts.BIN_WARN_GB_KEY] = self._bin_warn.value()
        data[shortcuts.SHOW_DUPES_KEY] = self._show_dupes.isChecked()
        data[shortcuts.SHOW_TYPE_BAR_KEY] = self._show_type_bar.isChecked()
        data[shortcuts.SHOW_SUBFOLDERS_KEY] = self._show_subfolders.isChecked()
        data[shortcuts.SHOW_TOOLTIPS_KEY] = self._show_tooltips.isChecked()
        data[shortcuts.UNWRAP_SUBFOLDERS_KEY] = self._unwrap.isChecked()
        data[shortcuts.DISPLAY_QUALITY_KEY] = shortcuts.DISPLAY_QUALITIES[self._quality.currentIndex()]
        data[shortcuts.LOOK_KEY] = shortcuts.LOOKS[self._scene_look.currentIndex()]
        shortcuts.save_settings(None, data)

    # -- buttons -----------------------------------------------------------------

    def apply(self) -> None:
        """Make the working theme active in the view (or globally), mirror the
        view options and persist the startup settings; the dialog stays open
        for further tweaking."""
        self._look_timer.stop()
        if self._view is not None:
            self._apply_view_options()
            self._view.apply_theme(self._theme)
        else:
            theme.set(self._theme)
        self._committed_theme = dataclasses.replace(self._theme)
        self._previewed = False
        self._save_settings()
        self._status.setText("applied")

    def reset(self) -> None:
        """Colours and the Look sliders back to theme.DEFAULT, the view
        options, the bin rows and the startup rows back to the code values
        (not written, until Apply or Save)."""
        self._theme = dataclasses.replace(theme.DEFAULT)
        self._reset_look()
        self._set_view_values(self._VIEW_DEFAULTS)
        self._quality.setCurrentIndex(
            shortcuts.DISPLAY_QUALITIES.index(shortcuts.DISPLAY_QUALITY_DEFAULT))
        self._scene_look.setCurrentIndex(
            shortcuts.LOOKS.index(shortcuts.LOOK_DEFAULT))
        self._show_dupes.setChecked(shortcuts.SHOW_DUPES_DEFAULT)
        self._show_type_bar.setChecked(shortcuts.SHOW_TYPE_BAR_DEFAULT)
        self._show_subfolders.setChecked(shortcuts.SHOW_SUBFOLDERS_DEFAULT)
        self._show_tooltips.setChecked(shortcuts.SHOW_TOOLTIPS_DEFAULT)
        self._unwrap.setChecked(shortcuts.UNWRAP_SUBFOLDERS_DEFAULT)
        self._bin_use.setChecked(shortcuts.BIN_USE_DEFAULT)
        self._bin_warn.setValue(shortcuts.BIN_WARN_GB_DEFAULT)
        self._workers.setValue(shortcuts.SCAN_WORKERS_DEFAULT)
        self._refresh_theme_rows()
        self._status.setText("reset to the defaults")

    def save(self) -> None:
        """Apply everything, persist the startup settings and write theme.json;
        the dialog stays open."""
        self._look_timer.stop()
        if self._view is not None:
            self._apply_view_options()
            self._view.apply_theme(self._theme)
        else:
            theme.set(self._theme)
        self._committed_theme = dataclasses.replace(self._theme)
        self._previewed = False
        self._save_settings()
        path = theme.save(theme=self._theme)
        self._status.setText(f"saved to {path}")

    def _open_bin(self) -> None:
        """The "Open Duplitree bin…" button: the bin view of every volume."""
        from duplitree.ui.bin_dialog import BinDialog
        BinDialog(parent=self).exec()

    def _discard_preview(self) -> None:
        self._look_timer.stop()
        if self._previewed and self._view is not None:
            self._previewed = False
            self._view.apply_theme(dataclasses.replace(self._committed_theme))

    def done(self, result: int) -> None:
        self._discard_preview()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._discard_preview()
        super().closeEvent(event)
