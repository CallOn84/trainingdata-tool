"""lc0 bindings adapter, run against tests/fake_lczero.py (the real bindings need a GPU build; see the README)."""

import glob
import json
import math
import sys

import chess
import pytest

from evallabel.adapters.base import Position
from evallabel.adapters.lc0_bindings import BATCH, Lc0BindingsAdapter, wdl_from_q_d
from evallabel.adapters.uci import EngineOutputError
from evallabel.driver import Config, run
from evallabel.shards import read_shard, valid_wdl
from tests.fake_lczero import FakeBackends, logits_for
from tests.test_driver import make_pgn
from tests.positions import random_positions


@pytest.fixture
def weights(tmp_path):
    path = tmp_path / "net.pb.gz"
    path.write_bytes(b"not a real net")
    return str(path)


def make(weights, fake=None, **kw):
    fake = fake or FakeBackends()
    return Lc0BindingsAdapter(weights, module=fake, **kw), fake


def test_policy_and_value_follow_the_network_output(weights):
    ad, fake = make(weights)
    positions = random_positions(25, seed=4)
    for pos, ev in zip(positions, ad.evaluate(positions)):
        assert set(ev.policy) == set(pos.board.legal_moves)
        assert sum(ev.policy.values()) == pytest.approx(1.0, abs=1e-9)
        assert valid_wdl(ev.wdl) and sum(ev.wdl) == pytest.approx(1.0, abs=1e-9)
        # the fake's own softmax over the legal moves' logits
        moves = list(pos.board.legal_moves)
        from evallabel.moves import lc0_index
        logits = logits_for(pos.board.fen(), [lc0_index(pos.board, m) for m in moves])
        top = max(logits)
        total = sum(math.exp(x - top) for x in logits)
        for m, x in zip(moves, logits):
            assert ev.policy[m] == pytest.approx(math.exp(x - top) / total, rel=1e-9)


def test_every_call_to_the_network_has_the_same_size(weights):
    ad, fake = make(weights)
    fake.batches.clear()
    positions = random_positions(600, seed=6)
    out = ad.evaluate(positions[:3]) + ad.evaluate(positions[3:300]) + ad.evaluate(positions[300:])
    assert len(out) == 600
    assert set(fake.batches) == {BATCH} and BATCH == 256
    assert len(fake.batches) == 1 + 2 + 2          # 3 -> 1 call, 297 -> 2 calls, 300 -> 2 calls (256 + 44 padded)


def test_padding_does_not_change_a_position_s_answer(weights):
    ad, fake = make(weights)
    positions = random_positions(20, seed=7)
    alone = ad.evaluate(positions[5:6])[0]
    with_others = ad.evaluate(positions)[5]
    reordered = ad.evaluate(positions[::-1])[::-1][5]
    assert alone.policy == with_others.policy == reordered.policy
    assert alone.wdl == with_others.wdl == reordered.wdl


def test_the_history_is_sent_like_the_uci_adapter_sends_it(weights):
    ad, fake = make(weights, selfcheck=False)
    walk = chess.Board()
    boards, moves = [walk.copy(stack=False)], []
    for san in ("e4", "e5", "Nf3", "Nc6"):
        moves.append(walk.push_san(san))
        boards.append(walk.copy(stack=False))
    pos = Position(boards[-1], boards, 0, 0, moves)
    plain = Position(boards[-1], [boards[-1]], 0, 0)
    ad.evaluate([pos, plain])
    assert fake.states[-2] == (chess.STARTING_FEN, ["e2e4", "e7e5", "g1f3", "b8c6"])
    assert fake.states[-1] == (boards[-1].fen(), [])


def test_wrong_policy_indices_stop_the_run(weights):
    with pytest.raises(EngineOutputError, match="canonicalises"):
        make(weights, FakeBackends(index_shift=1))


def test_missing_bindings_say_how_to_build_them(weights, monkeypatch):
    monkeypatch.setitem(sys.modules, "lczero", None)
    monkeypatch.setitem(sys.modules, "lczero.backends", None)
    with pytest.raises(EngineOutputError, match="python_bindings=true"):
        Lc0BindingsAdapter(weights)


def test_backend_and_options_are_passed_and_recorded(weights):
    ad, fake = make(weights, backend="cuda")
    _, backend, options = fake.backend_args
    assert backend == "cuda" and "max_batch=256" in options and "policy_head=vanilla" in options
    ident = ad.identity()
    assert ident["backend"] == "cuda" and ident["batch"] == 256 and len(ident["weights_sha256"]) == 64
    assert make(weights)[0].identity()["backend"] == "cuda-fp16"


def test_value_is_clamped_to_a_probability():
    assert wdl_from_q_d(0.0, 1.0) == (0.0, 1.0, 0.0)
    w, d, l = wdl_from_q_d(1.0, 0.02)       # w would be 0.99, l -0.01 before the clamp
    assert l == 0.0 and w + d + l == pytest.approx(1.0)
    assert wdl_from_q_d(0.5, 0.3) == pytest.approx((0.6, 0.3, 0.1))


def _label(tmp_path, weights, name, batch_size, chunk_games):
    ad, _ = make(weights)
    out = str(tmp_path / name)
    cfg = Config(pgn=str(tmp_path / "t.pgn"), out=out, shard_games=4, chunk_games=chunk_games, batch_size=batch_size,
                 min_free_gb=0.0, quiet=True, elo_mode="fixed:0")
    assert run(cfg, ad) == 0
    return out


def test_labels_do_not_depend_on_the_driver_batch_size(tmp_path, weights):
    total = make_pgn(tmp_path / "t.pgn", n_games=6)
    a = _label(tmp_path, weights, "a", 11, 2)
    b = _label(tmp_path, weights, "b", 300, 5)
    names = sorted(p.rsplit("/", 1)[1] for p in glob.glob(a + "/eval_*.bin"))
    assert names == sorted(p.rsplit("/", 1)[1] for p in glob.glob(b + "/eval_*.bin")) and names
    for n in names:
        assert open(f"{a}/{n}", "rb").read() == open(f"{b}/{n}", "rb").read()
    manifest = json.load(open(a + "/manifest.json"))
    assert manifest["adapter"] == "lc0-bindings" and manifest["identity"]["batch"] == 256
    labelled = [g for n in names for g in read_shard(f"{a}/{n}")]
    assert len(labelled) == total - 1
    assert all(p.policy and p.root and p.played and p.best_idx is not None for g in labelled for p in g.plies)


@pytest.mark.parametrize("api", ["v0.32", "v0.33"])
def test_both_generations_of_the_lc0_bindings_give_the_same_labels(weights, api):
    """lc0 v0.32 takes evaluate(*inputs) and p_softmax(*indices); v0.33 takes lists. The adapter accepts either."""
    positions = random_positions(40, seed=9)
    old, _ = make(weights, FakeBackends(api="v0.32"))
    new, new_fake = make(weights, FakeBackends(api=api))
    a, b = old.evaluate(positions), new.evaluate(positions)
    assert [e.policy for e in a] == [e.policy for e in b] and [e.wdl for e in a] == [e.wdl for e in b]
    assert set(new_fake.batches) == {BATCH}
