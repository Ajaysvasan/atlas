"""The trusted local command that grants a projects folder to one account."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import coding_grant_root  # noqa: E402

from coding_layer.settings import CodingSettings  # noqa: E402
from coding_layer.store import CodingStore  # noqa: E402

from .conftest import ALICE  # noqa: E402


def test_grant_list_and_revoke(projects, capsys):
    assert coding_grant_root.main(["--user", ALICE, str(projects)]) == 0
    assert "Granted" in capsys.readouterr().out
    assert coding_grant_root.main(["--user", ALICE, "--list"]) == 0
    listed = capsys.readouterr().out
    root_id = listed.split()[0]
    assert str(projects) in listed
    store = CodingStore(CodingSettings.from_environment().database)
    assert store.one("SELECT user_id FROM coding_roots WHERE root_id = ?", (root_id,))["user_id"] == ALICE
    store.close()
    assert coding_grant_root.main(["--user", ALICE, "--revoke", root_id]) == 0


def test_refusals(tmp_path, capsys):
    assert coding_grant_root.main(["--user", "not a user!", str(tmp_path)]) == 2
    assert coding_grant_root.main(["--user", ALICE, str(Path.home())]) == 1
    assert coding_grant_root.main(["--user", ALICE, str(tmp_path / "missing")]) == 1
