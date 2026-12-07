import os

import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_OPENGL"] = "software"

from PySide6.QtWidgets import QApplication


def pytest_addoption(parser):
    parser.addoption("--all", action="store_true", help="also run the slow and service tests")


def pytest_collection_modifyitems(config, items):
    # Skip slow and service tests here instead of with `-m`: pytest-testmon turns its
    # test selection off whenever `-m` is given.
    if config.getoption("--all") or config.option.markexpr:
        return
    drop = [i for i in items if i.get_closest_marker("slow") or i.get_closest_marker("service")]
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = [i for i in items if i not in drop]


@pytest.fixture(scope="session", autouse=True)
def _isolate_diagnostic_log(tmp_path_factory):
    """Redirect DupliTree's diagnostic log away from the user's real AppData directory."""
    from duplitree.ui import app as app_module

    isolated = tmp_path_factory.mktemp("duplitree-appdata")
    previous = os.environ.get("LOCALAPPDATA")
    os.environ["LOCALAPPDATA"] = str(isolated)
    old_handler = app_module._diagnostic_handler
    if old_handler is not None:
        app_module._log.removeHandler(old_handler)
        old_handler.close()
        app_module._diagnostic_handler = None
    yield isolated
    handler = app_module._diagnostic_handler
    if handler is not None:
        app_module._log.removeHandler(handler)
        handler.close()
        app_module._diagnostic_handler = None
    if previous is None:
        os.environ.pop("LOCALAPPDATA", None)
    else:
        os.environ["LOCALAPPDATA"] = previous


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _close_top_level_windows():
    """Close and destroy every top-level window after each test.

    The offscreen platform delivers QTest mouse moves to the widget
    that last received one (a sticky mouse receiver), not to the
    widget the test names.  A window left open by an earlier test
    keeps that receiver alive and steals the moves a later test aims
    at its own view, so each test must start with a clean window set:
    once the stale windows are destroyed, the first move re-targets
    to the test's own window.
    """
    yield
    app = QApplication.instance()
    if app is None:
        return
    for window in app.topLevelWidgets():
        window.close()
    app.processEvents()
    for window in app.topLevelWidgets():
        window.deleteLater()
    app.processEvents()
