"""Entry point of the Windows executable: no arguments opens the start screen,
otherwise the normal command line (`Duplitree.exe scan ...`) runs."""

import sys

if __name__ == "__main__":
    if len(sys.argv) > 1:
        from duplitree.cli import main
        sys.exit(main())
    from duplitree.ui.app import run_gui
    sys.exit(run_gui())
