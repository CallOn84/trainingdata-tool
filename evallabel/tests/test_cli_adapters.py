"""Command-line checks for the lc0-bindings and stockfish adapters (they stop before any engine starts)."""

import chess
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


def test_selfcheck_positions_carry_the_history_they_claim():
    from evallabel.adapters.selfcheck import basic_positions, played_position
    assert [p.board.turn for p in basic_positions()] == [True, False, True, True]
    full = played_position("e4 e5 Nf3".split())
    assert len(full.history) == 4 and len(full.moves) == 3 and full.history[0].fen() == chess.STARTING_FEN
    tail = played_position("e4 e5 Nf3 Nc6 Bb5".split(), history_plies=2)
    assert len(tail.history) == 3 and [m.uci() for m in tail.moves] == ["b8c6", "f1b5"]
    assert tail.history[-1].fen() == tail.board.fen()


def test_options_cannot_be_abbreviated(tmp_path, capsys):
    """trainingdata-tool refuses --workers and friends after `--` by their full names, so an abbreviation must not slip through."""
    assert "unrecognized arguments: --work" in fails(tmp_path, capsys, "--adapter", "stockfish", "--work", "2")


def test_an_engine_that_cannot_be_used_ends_with_a_message_not_a_traceback(tmp_path, capsys, monkeypatch):
    from evallabel import cli
    from evallabel.adapters.uci import EngineOutputError

    def refuse(name, **options):
        raise EngineOutputError("this is a stock Stockfish")
    monkeypatch.setattr(cli, "make_adapter", refuse)
    pgn = tmp_path / "g.pgn"
    pgn.write_text("1. e4 e5 *\n")
    assert main(["label", "--adapter", "stockfish", "--pgn", str(pgn), "--out", str(tmp_path / "o")]) == 1
    assert capsys.readouterr().err.strip() == "error: this is a stock Stockfish"
