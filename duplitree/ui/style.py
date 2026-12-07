"""Visual style: minimal black theme with the Spleen bitmap font.

Every widget takes its colours from `COLORS` (a live view over the central
theme in duplitree.ui.theme) and its fonts from `font()`, so the look lives
in one place. Spleen is a bitmap-style font: it is drawn at its native pixel
sizes (12, 16, 24) without antialiasing to stay crisp.
"""

from __future__ import annotations

from importlib import resources

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from duplitree.ui import theme

# Native Spleen pixel heights and their font files.
SIZES = {12: "spleen-6x12.otf", 16: "spleen-8x16.otf", 24: "spleen-12x24.otf"}

# Theme colour keys mapped to the theme fields that hold them.
_COLOR_FIELDS = {
    "bg": "bg",
    "panel": "panel",
    "line": "line",
    "text": "text",
    "dim": "text_dim",
    "select": "select",
    "accent": "hot",
}


class _ThemeColors:
    """Dict-style live view of the theme colours of the active theme."""

    def __getitem__(self, key: str) -> str:
        return getattr(theme.current(), _COLOR_FIELDS[key])


COLORS = _ThemeColors()

_families: dict[int, str] = {}


def load_fonts() -> None:
    """Register the bundled Spleen fonts once (needs a QGuiApplication)."""
    if _families:
        return
    base = resources.files("duplitree") / "assets" / "fonts"
    for px, filename in SIZES.items():
        data = (base / filename).read_bytes()
        font_id = QFontDatabase.addApplicationFontFromData(data)
        families = QFontDatabase.applicationFontFamilies(font_id)
        if not families:
            raise RuntimeError(f"cannot load font {filename}")
        _families[px] = families[0]


def font(px: int = 12) -> QFont:
    """Spleen at a native pixel size, without antialiasing."""
    if px not in SIZES:
        raise ValueError(f"Spleen size must be one of {sorted(SIZES)}, not {px}")
    load_fonts()
    f = QFont(_families[px])
    f.setPixelSize(px)
    f.setStyleStrategy(QFont.StyleStrategy.NoAntialias)
    f.setHintingPreference(QFont.HintingPreference.PreferFullHinting)
    return f


def use_font(widget, px: int) -> None:
    """Give a widget a larger Spleen size that survives the stylesheet."""
    widget.setFont(font(px))
    widget.setProperty("spleen", str(px))


def stylesheet() -> str:
    c = COLORS
    load_fonts()
    # Item views and headers ignore the application font once a stylesheet
    # is set, so the font is named here explicitly.
    return f"""
    * {{ font-family: "{_families[12]}"; font-size: 12px; font-weight: normal; }}
    QWidget {{ background: {c['bg']}; color: {c['text']}; }}
    *[spleen="16"] {{ font-family: "{_families[16]}"; font-size: 16px; }}
    *[spleen="24"] {{ font-family: "{_families[24]}"; font-size: 24px; }}
    QHeaderView::section {{ background: {c['panel']}; color: {c['dim']};
        border: 0; border-right: 1px solid {c['line']}; padding: 2px 4px;
        font-weight: normal; }}
    QSplitter::handle {{ background: {c['line']}; }}
    QToolBar {{ background: {c['panel']}; border: 0; spacing: 4px; }}
    QToolButton, QPushButton {{ background: {c['panel']}; border: 1px solid {c['line']};
        padding: 2px 6px; }}
    QToolButton:checked, QPushButton:checked {{ border-color: {c['accent']}; color: {c['accent']}; }}
    QToolButton:hover, QPushButton:hover {{ border-color: {c['dim']}; }}
    QStatusBar {{ background: {c['panel']}; color: {c['dim']}; }}
    QScrollBar {{ background: {c['bg']}; width: 8px; height: 8px; }}
    QScrollBar::handle {{ background: {c['line']}; min-height: 16px; min-width: 16px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
    QToolTip {{ background: {c['panel']}; color: {c['text']}; border: 1px solid {c['line']}; }}
    """


def apply(app: QApplication) -> None:
    """Install fonts, palette, and stylesheet on the application."""
    load_fonts()
    app.setFont(font(12))
    # Header views default to a bold font on Windows; synthetic bold smears
    # a pixel font, so headers get the plain Spleen font explicitly.
    app.setFont(font(12), "QHeaderView")
    pal = QPalette()
    for role, key in ((QPalette.Window, "bg"), (QPalette.Base, "bg"),
                      (QPalette.AlternateBase, "panel"), (QPalette.Text, "text"),
                      (QPalette.WindowText, "text"), (QPalette.Button, "panel"),
                      (QPalette.ButtonText, "text"), (QPalette.Highlight, "select"),
                      (QPalette.HighlightedText, "text")):
        pal.setColor(role, QColor(COLORS[key]))
    app.setPalette(pal)
    app.setStyleSheet(stylesheet())
