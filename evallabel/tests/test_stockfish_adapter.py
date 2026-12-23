"""Stockfish adapter. The parsing tests are pure; the engine tests need a Stockfish built with stockfish/sf-nolearn.patch
(set EVALLABEL_FROZEN_STOCKFISH to its path) and, for the rejection test, any stock Stockfish (EVALLABEL_STOCK_STOCKFISH,
or one found on PATH)."""

import glob
import json
import math
import os
import shutil

import chess
import pytest

from evallabel.adapters.base import Position
from evallabel.adapters.stockfish import (FROZEN_BUILDS_URL, IncompleteSearch, RESET, StockfishAdapter, build_evaluation as sf_build,
                                          main as sf_main, parse_line)
from evallabel.adapters.uci import EngineOutputError
from evallabel.driver import Config, run
from evallabel.shards import read_shard, valid_wdl
from tests.test_driver import make_pgn
from tests.test_uci_adapters import random_positions

FROZEN = os.environ.get("EVALLABEL_FROZEN_STOCKFISH")
STOCK = os.environ.get("EVALLABEL_STOCK_STOCKFISH") or shutil.which("stockfish") or (
    "/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
needs_frozen = pytest.mark.skipif(not FROZEN, reason="set EVALLABEL_FROZEN_STOCKFISH to a Stockfish built with sf-nolearn.patch")
needs_stock = pytest.mark.skipif(not STOCK, reason="no stock stockfish binary installed")


def _line(depth, multipv, w, d, l, move, extra="", cp=10, score=None):
    score = score or f"cp {cp}"
    return f"info depth {depth} seldepth {depth + 2} multipv {multipv} score {score}{extra} wdl {w} {d} {l} nodes 4000 nps 500000 hashfull 0 tbhits 0 time 8 pv {move} e7e5"


def test_stockfish_parse_line_skips_bounds_and_reads_wdl():
    assert parse_line(_line(7, 3, 100, 800, 100, "e2e4")) == (7, 3, (100, 800, 100), "e2e4", 0.1)
    assert parse_line(_line(7, 1, 1000, 0, 0, "d1d8", score="mate 1"))[4] == pytest.approx(9.99)
    assert parse_line(_line(7, 1, 0, 0, 1000, "d1d8", score="mate -3"))[4] == pytest.approx(-9.97)
    assert parse_line(_line(7, 1, 1000, 0, 0, "d1d8", cp=4500))[4] == 10.0      # clamped
    assert parse_line(_line(7, 1, 100, 800, 100, "e2e4", " lowerbound")) is None
    assert parse_line("info string whatever") is None
    assert parse_line("info depth 3 currmove e2e4 currmovenumber 1") is None


def test_stockfish_uses_the_last_block_that_has_a_line_for_every_move():
    board = chess.Board()
    legal = [m.uci() for m in board.legal_moves]
    lines = []
    for k, m in enumerate(legal):
        lines.append(_line(5, k + 1, 100, 800, 100 + k, m))          # complete depth 5, losses differ by move
    for k, m in enumerate(legal[:7]):
        lines.append(_line(6, k + 1, 900, 50, 50, m))                # depth 6 stopped partway: ignored
    lines.append("bestmove " + legal[0])
    ev = sf_build(board, lines, 0.1)
    assert ev.wdl == (0.1, 0.8, 0.1)                                   # multipv 1 of depth 5
    assert set(ev.policy) == set(board.legal_moves)


def test_stockfish_skips_the_block_the_node_limit_cut_in_half():
    """Real Stockfish output at the node limit: the last block mixes depth 4 lines with stale depth 3 lines."""
    board = chess.Board()
    legal = [m.uci() for m in board.legal_moves]
    lines = [_line(3, k + 1, 100, 800, 100, m) for k, m in enumerate(legal)]            # finished depth 3
    cut = [_line(4, k + 1, 900, 50, 50, m) for k, m in enumerate(legal[:17])]           # moves reached at depth 4
    cut += [_line(3, k + 18, 100, 800, 100, m) for k, m in enumerate(legal[17:])]       # stale ones keep depth 3
    lines += cut + ["bestmove " + legal[0]]
    ev = sf_build(board, lines, 0.1)
    assert ev.wdl == (0.1, 0.8, 0.1)


def test_stockfish_softmax_follows_value_and_temperature():
    board = chess.Board()
    legal = [m.uci() for m in board.legal_moves]
    lines = [_line(4, k + 1, 500 - 20 * k, 400, 100 + 20 * k, m, cp=100 - 4 * k) for k, m in enumerate(legal)]
    cold = sf_build(board, lines, 0.05).policy
    warm = sf_build(board, lines, 0.5).policy
    first, last = chess.Move.from_uci(legal[0]), chess.Move.from_uci(legal[-1])
    assert cold[first] > warm[first] > warm[last] > cold[last]
    assert sum(cold.values()) == pytest.approx(1.0) and sum(warm.values()) == pytest.approx(1.0)
    second = chess.Move.from_uci(legal[1])
    assert cold[second] / cold[first] == pytest.approx(math.exp(-0.04 / 0.05), rel=1e-9)   # scores differ by 0.04 pawns


def test_stockfish_incomplete_search_is_reported_not_guessed():
    board = chess.Board()
    legal = [m.uci() for m in board.legal_moves]
    lines = [_line(3, k + 1, 100, 800, 100, m) for k, m in enumerate(legal[:5])]
    with pytest.raises(IncompleteSearch):
        sf_build(board, lines, 0.1)


@needs_frozen
def test_stockfish_depth_one_always_gives_a_full_block_even_for_crowded_and_forced_positions():
    boards = [chess.Board("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 1"),   # 38 moves
              chess.Board("Q1Q1Q1Q1/8/8/8/8/8/1k6/7K w - - 0 1"),                                  # many queen moves
              chess.Board("k7/8/8/8/8/8/6q1/7K w - - 0 1")]                                        # one legal move
    assert len(list(boards[2].legal_moves)) == 1
    ad = StockfishAdapter(depth=1, engine=FROZEN, selfcheck=False)
    try:
        evs = ad.evaluate([Position(b, [b], 0, 0) for b in boards])
        for b, ev in zip(boards, evs):
            assert set(ev.policy) == set(b.legal_moves) and valid_wdl(ev.wdl)
        assert ad.timing()["incomplete_positions"] == 0
        assert ad.identity()["go"] == "go depth 1"
    finally:
        ad.close()


@needs_frozen
def test_stockfish_real_engine_policy_value_and_repeatability():
    ad = StockfishAdapter(engine=FROZEN, engines=1)
    try:
        positions = random_positions(40, seed=21)
        first = ad.evaluate(positions)
        for pos, ev in zip(positions, first):
            assert set(ev.policy) == set(pos.board.legal_moves)
            assert sum(ev.policy.values()) == pytest.approx(1.0, abs=1e-9)
            assert valid_wdl(ev.wdl)
        again = ad.evaluate(positions)
        assert [e.wdl for e in again] == [e.wdl for e in first]
        assert [e.policy for e in again] == [e.policy for e in first]
        assert ad.identity()["engine"].startswith("Stockfish")
    finally:
        ad.close()


@needs_frozen
def test_stockfish_real_engine_two_processes_match_one():
    positions = random_positions(24, seed=33)
    results = []
    for n in (1, 2):
        ad = StockfishAdapter(engine=FROZEN, engines=n, selfcheck=False)
        try:
            results.append([(ev.wdl, sorted((m.uci(), p) for m, p in ev.policy.items())) for ev in ad.evaluate(positions)])
        finally:
            ad.close()
    assert results[0] == results[1]


@needs_frozen
def test_stockfish_real_engine_finds_a_mate_in_one():
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")     # Rd8 is mate
    ad = StockfishAdapter(engine=FROZEN, temperature=0.1, selfcheck=False)
    try:
        ev = ad.evaluate([Position(board, [board], 0, 0)])[0]
    finally:
        ad.close()
    best = max(ev.policy, key=ev.policy.get)
    assert best == chess.Move.from_uci("d1d8")
    assert ev.policy[best] > 0.9          # a mate is not tied with the other winning moves, as it would be on WDL alone
    assert ev.wdl[0] > 0.99


@needs_frozen
def test_stockfish_through_the_driver(tmp_path):
    total = make_pgn(tmp_path / "t.pgn", n_games=6)
    ad = StockfishAdapter(engine=FROZEN, engines=2)
    out = str(tmp_path / "out")
    cfg = Config(pgn=str(tmp_path / "t.pgn"), out=out, shard_games=4, chunk_games=2, batch_size=11, min_free_gb=0.0,
                 quiet=True, elo_mode="fixed:0")
    try:
        assert run(cfg, ad) == 0
    finally:
        ad.close()
    labelled = {}
    for shard in sorted(glob.glob(out + "/eval_*.bin")):
        for g in read_shard(shard):
            labelled[g.ordinal] = g
    assert len(labelled) == total - 1
    for g in labelled.values():
        for p in g.plies:
            assert p.policy and p.root and p.played and p.best_idx in {e[0] for e in p.policy}
    manifest = json.load(open(out + "/manifest.json"))
    assert manifest["identity"]["temperature"] == 0.5 and manifest["identity"]["go"] == "go depth 1"


def test_stockfish_parameters_are_checked():
    with pytest.raises(ValueError):
        StockfishAdapter(depth=0)
    with pytest.raises(ValueError):
        StockfishAdapter(temperature=0)
    with pytest.raises(ValueError, match="fixed by the profile"):
        StockfishAdapter(extra_options={"MultiPV": "1"})
    with pytest.raises(ValueError, match="fixed by the profile"):
        StockfishAdapter(extra_options={"Threads": "4"})
    with pytest.raises(ValueError, match="fixed by the profile"):
        StockfishAdapter(extra_options={"Hash": "64"})


# ---- frozen tables --------------------------------------------------------------------------------------

@needs_frozen
def test_frozen_engine_does_not_depend_on_what_it_searched_before():
    """The point of the build: after any number of other searches (and no ucinewgame) a position gives the labels of a fresh engine."""
    positions = random_positions(60, seed=8)
    probe = positions[7]
    ad = StockfishAdapter(engine=FROZEN, engines=1, selfcheck=False)
    try:
        alone = ad.evaluate([probe])[0]
        ad.evaluate(positions)
        after = ad.evaluate([probe])[0]
    finally:
        ad.close()
    assert alone.policy == after.policy and alone.wdl == after.wdl


@needs_frozen
def test_frozen_engine_matches_a_full_reset_on_every_position():
    from evallabel.adapters.uci import UciEngine, position_command
    positions = random_positions(40, seed=9)
    ad = StockfishAdapter(engine=FROZEN, engines=2, selfcheck=False)
    ref = UciEngine([FROZEN], dict(ad._options), env={"SF_NOLEARN": "1"})
    try:
        got = ad.evaluate(positions)
        for pos, ev in zip(positions, got):
            lines = ref.search(position_command(pos), ad._go, fresh=True)      # full ucinewgame every time
            want = sf_build(pos.board, lines, ad.temperature)
            assert ev.policy == want.policy and ev.wdl == want.wdl
    finally:
        ref.close()
        ad.close()


@needs_stock
def test_a_stock_stockfish_is_rejected_by_the_selfcheck():
    with pytest.raises(EngineOutputError, match="sf-nolearn.patch") as err:
        StockfishAdapter(engine=STOCK, engines=1)
    assert FROZEN_BUILDS_URL in str(err.value)      # a user with a stock engine is told where to download the right one


@needs_frozen
def test_frozen_selfcheck_passes_and_identity_records_the_binary():
    ad = StockfishAdapter(engine=FROZEN, engines=2)
    try:
        ident = ad.identity()
        assert ident["engine"].startswith("Stockfish") and len(ident["engine_sha256"]) == 64
        assert ident["options"]["Threads"] == "1" and ident["options"]["Hash"] == "1"
        assert ident["tables"].startswith("frozen")
    finally:
        ad.close()


@needs_frozen
def test_frozen_labels_do_not_depend_on_the_number_of_processes():
    positions = random_positions(30, seed=12)
    results = []
    for n in (1, 3):
        ad = StockfishAdapter(engine=FROZEN, engines=n, selfcheck=False)
        try:
            results.append([(ev.wdl, sorted((m.uci(), p) for m, p in ev.policy.items())) for ev in ad.evaluate(positions)])
        finally:
            ad.close()
    assert results[0] == results[1]


def test_reset_command_is_the_hash_option():
    assert RESET == "setoption name Hash value 1"


def test_the_check_command_rejects_a_missing_file(capsys):
    assert sf_main(["/nonexistent/stockfish"]) == 2
    assert "REJECTED /nonexistent/stockfish" in capsys.readouterr().err


@needs_stock
def test_the_check_command_rejects_a_stock_build_and_names_the_download(capsys):
    assert sf_main([STOCK]) == 2
    err = capsys.readouterr().err
    assert err.startswith("REJECTED") and FROZEN_BUILDS_URL in err and "stockfish-frozen-" in err


@needs_frozen
def test_the_check_command_accepts_a_frozen_build(capsys):
    assert sf_main([FROZEN]) == 0
    out = capsys.readouterr().out
    assert out.startswith("OK") and "Stockfish" in out and "frozen" in out
