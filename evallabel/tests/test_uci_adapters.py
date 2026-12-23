"""lc0 and Stockfish adapters. lc0 runs against tests/fake_uci_engine.py; Stockfish against the real engine when one is installed."""

import glob
import json
import math
import os
import random
import shutil
import sys

import chess
import pytest

from evallabel.adapters.base import Position
from evallabel.adapters.lc0 import Lc0Adapter, build_evaluation as lc0_build, parse_output
from evallabel.adapters.stockfish import IncompleteSearch, StockfishAdapter, build_evaluation as sf_build, parse_line
from evallabel.adapters.uci import EngineOutputError
from evallabel.driver import Config, run
from evallabel.shards import read_shard, valid_wdl
from tests.test_driver import make_pgn

FAKE = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_uci_engine.py")]
STOCKFISH = shutil.which("stockfish") or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
needs_stockfish = pytest.mark.skipif(STOCKFISH is None, reason="no stockfish binary installed")


@pytest.fixture
def weights(tmp_path):
    path = tmp_path / "net.pb.gz"
    path.write_bytes(b"not a real net")
    return str(path)


def random_positions(n, seed=3, with_moves=True):
    """Positions from random games: both colours, castling, promotions and en passant turn up."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        board = chess.Board()
        boards, moves = [board.copy(stack=False)], []
        for _ in range(rng.randint(10, 160)):
            legal = list(board.legal_moves)
            if not legal:
                break
            # prefer castling and promotions when available so the mapping gets exercised
            special = [m for m in legal if board.is_castling(m) or m.promotion]
            move = rng.choice(special) if special and rng.random() < 0.7 else rng.choice(legal)
            history = boards[-8:]
            out.append(Position(board.copy(stack=False), list(history), 0, 0, list(moves[-(len(history) - 1):]) if len(history) > 1 and with_moves else ()))
            board.push(move)
            moves.append(move)
            boards.append(board.copy(stack=False))
            if len(out) >= n:
                break
    return out


# ---- lc0 ------------------------------------------------------------------------------------------------

def test_lc0_policy_covers_exactly_the_legal_moves(weights):
    ad = Lc0Adapter(weights, engine=FAKE, engines=1)
    try:
        positions = random_positions(150)
        assert any(p.board.turn == chess.BLACK for p in positions)
        assert any(any(ad_m.promotion for ad_m in p.board.legal_moves) for p in positions)
        assert any(any(p.board.is_castling(m) for m in p.board.legal_moves) for p in positions)
        for pos, ev in zip(positions, ad.evaluate(positions)):
            assert set(ev.policy) == set(pos.board.legal_moves)
            assert sum(ev.policy.values()) == pytest.approx(1.0, abs=1e-9)
            assert valid_wdl(ev.wdl)
    finally:
        ad.close()


def test_lc0_history_reaches_the_engine(weights):
    """The fake engine's WL grows with the number of moves in `position ... moves`, so it shows what was sent."""
    ad = Lc0Adapter(weights, engine=FAKE, selfcheck=False)
    try:
        pos = random_positions(40, seed=8)[30]
        assert len(pos.moves) == len(pos.history) - 1 >= 3
        with_moves = ad.evaluate([pos])[0].wdl
        without = ad.evaluate([Position(pos.board, pos.history, 0, 0)])[0].wdl
        k = len(pos.moves)
        want_wl = max(-0.9, min(0.9, 0.05 * k - 0.2))
        assert with_moves[0] - with_moves[2] == pytest.approx(want_wl, abs=1e-9)
        want_wl0 = max(-0.9, min(0.9, -0.2))
        assert without[0] - without[2] == pytest.approx(want_wl0, abs=1e-9)
    finally:
        ad.close()


def test_lc0_two_engines_give_the_same_answers_in_the_same_order(weights):
    positions = random_positions(60, seed=11)
    results = []
    for n in (1, 3):
        ad = Lc0Adapter(weights, engine=FAKE, engines=n, selfcheck=False)
        try:
            results.append([(sorted((m.uci(), p) for m, p in ev.policy.items()), ev.wdl) for ev in ad.evaluate(positions)])
        finally:
            ad.close()
    assert results[0] == results[1]


def test_lc0_selfcheck_catches_state_carried_between_searches(weights):
    with pytest.raises(EngineOutputError, match="carrying state"):
        Lc0Adapter(weights, engine=FAKE + ["--bug", "state"], engines=1).close()


def test_lc0_wrong_policy_indices_stop_the_run(weights):
    with pytest.raises(EngineOutputError, match="classic input"):
        Lc0Adapter(weights, engine=FAKE + ["--bug", "index"]).close()


def test_lc0_build_without_verbose_stats_option_is_refused(weights):
    with pytest.raises(EngineOutputError, match="no UCI option 'VerboseMoveStats'"):
        Lc0Adapter(weights, engine=FAKE + ["--bug", "nooption"]).close()


def test_lc0_profile_options_cannot_be_overridden(weights):
    with pytest.raises(ValueError, match="fixed by the lc0 profile"):
        Lc0Adapter(weights, engine=FAKE, extra_options={"policytemperature": "1.3"})


def test_lc0_identity_records_weights_and_options(weights):
    ad = Lc0Adapter(weights, engine=FAKE, selfcheck=False)
    try:
        ident = ad.identity()
        json.dumps(ident)
        assert ident["adapter"] == "lc0" and ident["engine"] == "FakeLc0 v0.0" and len(ident["weights_sha256"]) == 64
        assert ident["options"]["PolicyTemperature"] == "1.0" and ident["go"] == "go nodes 1"
    finally:
        ad.close()


def test_lc0_engine_that_dies_is_restarted_and_the_position_retried(weights):
    ad = Lc0Adapter(weights, engine=FAKE + ["--crash-after", "3"], selfcheck=False)
    try:
        positions = random_positions(20, seed=5)
        evals = ad.evaluate(positions)
        assert all(ev.policy is not None and set(ev.policy) == set(p.board.legal_moves) for ev, p in zip(evals, positions))
        t = ad.timing()
        assert t["restarts"] >= 5 and t["failed_positions"] == 0
    finally:
        ad.close()


def test_lc0_engine_that_always_dies_gives_empty_evaluations_not_an_exception(weights):
    ad = Lc0Adapter(weights, engine=FAKE + ["--crash-after", "0"], selfcheck=False, timeout=5)
    try:
        evals = ad.evaluate(random_positions(3, seed=2))
        assert all(ev.policy is None and ev.wdl is None for ev in evals)
        assert ad.timing()["failed_positions"] == 3
    finally:
        ad.close()


def test_lc0_engine_that_hangs_is_killed_after_the_timeout(weights):
    ad = Lc0Adapter(weights, engine=FAKE + ["--hang-after", "1"], selfcheck=False, timeout=1.0)
    try:
        evals = ad.evaluate(random_positions(2, seed=4))   # the second search never answers; the restart does
        assert all(ev.policy is not None for ev in evals)
        assert ad.timing()["restarts"] == 1
    finally:
        ad.close()


def test_lc0_parse_ignores_unvisited_values_and_the_node_line():
    lines = [
        "info string e2e4  (322 ) N:       0 (+ 0) (P: 20.34%) (WL:  -.-----) (D: -.---) (M:  -.-) (Q:  -.-----)",
        "info string d2d4  (293 ) N:       0 (+ 0) (P: 79.64%) (WL:  -.-----) (D: -.---) (M:  -.-) (Q:  -.-----)",
        "info string node  (       1) N:       1 (+ 0) (P: 100.00%) (WL:  0.14259) (D: 0.144) (M: 80.0) (Q:  0.14259) (V:  0.1408)",
        "bestmove d2d4",
    ]
    percent, root = parse_output(lines)
    assert percent == {322: 20.34, 293: 79.64}
    assert root == (0.14259, 0.144)


def test_lc0_single_legal_move_without_statistics_gets_probability_one():
    board = chess.Board("7k/8/8/8/8/8/5q2/7K w - - 0 1")   # Kh1 has one legal move: Kxg... check below
    legal = list(board.legal_moves)
    if len(legal) != 1:
        board = chess.Board("k7/8/8/8/8/8/6q1/7K w - - 0 1")
        legal = list(board.legal_moves)
    assert len(legal) == 1
    ev = lc0_build(board, ["bestmove " + legal[0].uci()])
    assert ev.policy == {legal[0]: 1.0} and ev.wdl is None


def test_lc0_through_the_driver(weights, tmp_path):
    total = make_pgn(tmp_path / "t.pgn", n_games=10)
    ad = Lc0Adapter(weights, engine=FAKE, engines=2)
    out = str(tmp_path / "out")
    cfg = Config(pgn=str(tmp_path / "t.pgn"), out=out, shard_games=6, chunk_games=3, batch_size=17, min_free_gb=0.0,
                 quiet=True, elo_mode="fixed:0")
    try:
        assert run(cfg, ad) == 0
    finally:
        ad.close()
    labelled = {}
    for shard in sorted(glob.glob(out + "/eval_*.bin")):
        for g in read_shard(shard):
            labelled[g.ordinal] = g
    assert len(labelled) == total - 1          # only the game with an illegal move is skipped; missing Elo is fine here
    assert 4 in labelled
    g = labelled[0]
    assert all(p.policy and p.root and p.played and p.best_idx is not None for p in g.plies)
    manifest = json.load(open(out + "/manifest.json"))
    assert manifest["adapter"] == "lc0" and manifest["identity"]["engine"] == "FakeLc0 v0.0"


# ---- Stockfish ------------------------------------------------------------------------------------------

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


@needs_stockfish
def test_stockfish_depth_one_always_gives_a_full_block_even_for_crowded_and_forced_positions():
    boards = [chess.Board("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 1"),   # 38 moves
              chess.Board("QQQQQQQQ/8/8/8/8/8/6k1/K7 w - - 0 1"),                                  # many queen moves
              chess.Board("k7/8/8/8/8/8/6q1/7K w - - 0 1")]                                        # one legal move
    assert len(list(boards[2].legal_moves)) == 1
    ad = StockfishAdapter(depth=1, engine=STOCKFISH, selfcheck=False)
    try:
        evs = ad.evaluate([Position(b, [b], 0, 0) for b in boards])
        for b, ev in zip(boards, evs):
            assert set(ev.policy) == set(b.legal_moves) and valid_wdl(ev.wdl)
        assert ad.timing()["incomplete_positions"] == 0
        assert ad.identity()["go"] == "go depth 1"
    finally:
        ad.close()


@needs_stockfish
def test_stockfish_real_engine_policy_value_and_repeatability():
    ad = StockfishAdapter(engine=STOCKFISH, engines=1)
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


@needs_stockfish
def test_stockfish_real_engine_two_processes_match_one():
    positions = random_positions(24, seed=33)
    results = []
    for n in (1, 2):
        ad = StockfishAdapter(engine=STOCKFISH, engines=n, selfcheck=False)
        try:
            results.append([(ev.wdl, sorted((m.uci(), p) for m, p in ev.policy.items())) for ev in ad.evaluate(positions)])
        finally:
            ad.close()
    assert results[0] == results[1]


@needs_stockfish
def test_stockfish_real_engine_finds_a_mate_in_one():
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")     # Rd8 is mate
    ad = StockfishAdapter(engine=STOCKFISH, temperature=0.1, selfcheck=False)
    try:
        ev = ad.evaluate([Position(board, [board], 0, 0)])[0]
    finally:
        ad.close()
    best = max(ev.policy, key=ev.policy.get)
    assert best == chess.Move.from_uci("d1d8")
    assert ev.policy[best] > 0.9          # a mate is not tied with the other winning moves, as it would be on WDL alone
    assert ev.wdl[0] > 0.99


@needs_stockfish
def test_stockfish_through_the_driver(tmp_path):
    total = make_pgn(tmp_path / "t.pgn", n_games=6)
    ad = StockfishAdapter(engine=STOCKFISH, engines=2)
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
