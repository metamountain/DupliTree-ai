import pytest

import duplitree
from duplitree.cli import main


def test_version(capsys):
    # The package version and the CLI --version output carry the same
    # full string (the help output itself is covered by test_cli.py).
    assert duplitree.__version__ == "0.0.1"
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert out.strip() == f"duplitree {duplitree.__version__}"
