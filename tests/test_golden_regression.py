"""DOCS_C2.md section 6 test 1 / DOCS_B2.md section 5 test 14: Models B and C's
stdout must stay byte-identical to the golden files captured in
``tests/golden/`` before any C2/B2 code landed. C2/B2 are additive (new
modules, new CLI branches) and must never touch ``model_pure.py`` or the
existing B/C CLI code paths -- this test is the tripwire if they ever do.
"""

from pathlib import Path

import pytest

from wc2026.cli import main

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


@pytest.mark.parametrize("match", ["FRA-ESP", "ENG-ARG"])
@pytest.mark.parametrize("model", ["b", "c"])
def test_predict_stdout_matches_golden_file(
    match: str, model: str, repo_root: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(repo_root)
    assert main(["predict", "--match", match, "--model", model]) == 0
    actual = capsys.readouterr().out

    golden_path = GOLDEN_DIR / f"predict_{match}_{model}.txt"
    expected = golden_path.read_text(encoding="utf-8")

    assert actual.encode("utf-8") == expected.encode("utf-8")
