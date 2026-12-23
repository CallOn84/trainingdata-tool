"""Command-line checks for the lc0-bindings and stockfish adapters (they stop before any engine starts)."""

import pytest

from evallabel.cli import main


def fails(tmp_path, capsys, *args):
    with pytest.raises(SystemExit):
        main(["label", "--pgn", "x", "--out", str(tmp_path), *args])
    return capsys.readouterr().err


def test_bindings_adapter_needs_weights_and_takes_no_engine_options(tmp_path, capsys):
    assert "--weights is required" in fails(tmp_path, capsys, "--adapter", "lc0-bindings")
    assert "--engine-option applies to" in fails(tmp_path, capsys, "--adapter", "lc0-bindings", "--weights", "w", "--engine-option", "A=b")


def test_stockfish_adapter_checks_its_numbers_and_refuses_elo_options(tmp_path, capsys):
    assert "--depth must be at least 1" in fails(tmp_path, capsys, "--adapter", "stockfish", "--depth", "0")
    assert "--temperature must be positive" in fails(tmp_path, capsys, "--adapter", "stockfish", "--temperature", "0")
    assert "maia3 adapter only" in fails(tmp_path, capsys, "--adapter", "stockfish", "--elo-mode", "game-avg")
