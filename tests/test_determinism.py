"""Section-8 test 9: two consecutive predict runs are byte-identical.

Everything is closed-form (zeros init, deterministic L-BFGS-B, no RNG), so
the full stdout of `wc2026 predict` must not vary between runs.
"""

from pathlib import Path

import pytest

from wc2026.cli import main


@pytest.mark.parametrize("match", ["FRA-ESP", "ENG-ARG"])
def test_predict_twice_byte_identical(
    match: str, repo_root: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    monkeypatch.chdir(repo_root)
    argv = ["predict", "--match", match, "--model", "c"]

    assert main(argv) == 0
    first = capsys.readouterr().out
    assert main(argv) == 0
    second = capsys.readouterr().out

    assert first  # a real prediction block was printed
    assert "[model: C/pure-goals]" in first
    assert first.encode("utf-8") == second.encode("utf-8")
