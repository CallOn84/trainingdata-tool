import glob
import os
import random

import chess
import chess.pgn
import pytest

from tests.dummy_layer import DummyLayer
from annotate.driver import Config, run
from annotate.moves import fnv1a64, lc0_index
from annotate.shards import read_shard


def make_pgn(path, n_games=23, seed=5):
    rng = random.Random(seed)
    lines = []
    for g in range(n_games):
        board = chess.Board()
        san = []
        for _ in range(rng.randint(6, 90)):
            moves = list(board.legal_moves)
            if not moves:
                break
            m = rng.choice(moves)
            san.append(board.san(m))
            board.push(m)
        result = board.result() if board.is_game_over() else rng.choice(["1-0", "0-1", "1/2-1/2"])
        w, b = 2300 + rng.randint(0, 400), 2300 + rng.randint(0, 400)
        hdr = [f'[Event "t{g}"]', f'[Result "{result}"]']
        if g != 4:
            hdr += [f'[WhiteElo "{w}"]', f'[BlackElo "{b}"]']   # game 4 has no Elo
        text = " ".join(f"{i // 2 + 1}. {s}" if i % 2 == 0 else s for i, s in enumerate(san))
        lines.append("\n".join(hdr) + "\n\n" + text + f" {result}\n")
    # game with an illegal move, counted in the ordinals but not annotated
    lines.insert(9, '[Event "bad"]\n[Result "1-0"]\n[WhiteElo "2400"]\n[BlackElo "2400"]\n\n1. e4 e5 2. Qxf7 1-0\n')
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return n_games + 1


def games_from(path):
    with open(path) as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                return
            yield g


def run_cfg(tmp, name, layer=None, **kw):
    out = str(tmp / name)
    cfg = Config(pgn=str(tmp / "t.pgn"), out=out, shard_games=8, chunk_games=3, batch_size=17,
                 min_free_gb=0.0, quiet=True, **kw)
    code = run(cfg, layer or DummyLayer())
    return out, code


def swap(w):
    return (w[2], w[1], w[0])


def test_full_pipeline(tmp_path):
    total = make_pgn(tmp_path / "t.pgn")
    out, code = run_cfg(tmp_path, "a")
    assert code == 0
    shards = sorted(glob.glob(out + "/annotate_*.bin"))
    assert [os.path.basename(s) for s in shards] == [
        "annotate_000000000.bin", "annotate_000000008.bin", "annotate_000000016.bin"]
    annotated = {}
    for s in shards:
        for g in read_shard(s):
            annotated[g.ordinal] = g
    parsed = list(games_from(tmp_path / "t.pgn"))
    assert len(parsed) == total
    assert 4 not in annotated and 9 not in annotated   # no Elo, illegal move
    assert len(annotated) == total - 2
    for ordinal, g in annotated.items():
        game = parsed[ordinal]
        board = game.board()
        moves = list(game.mainline_moves())
        assert len(g.plies) == len(moves)
        idxs = []
        for i, mv in enumerate(moves):
            p = g.plies[i]
            legal_idx = sorted(lc0_index(board, m) for m in board.legal_moves)
            assert [e[0] for e in p.policy] == legal_idx
            assert abs(sum(e[1] for e in p.policy) - 1.0) < 2e-3
            top = max(p.policy, key=lambda e: (e[1], -e[0]))
            assert p.best_idx in {e[0] for e in p.policy}
            assert abs(dict(p.policy)[p.best_idx] - top[1]) < 1e-3
            assert p.root is not None and abs(sum(p.root) - 1) < 1e-5
            if i + 1 < len(moves):
                assert p.played == pytest.approx(swap(g.plies[i + 1].root), abs=1e-6)
            else:
                res = game.headers["Result"]
                white = board.turn == chess.WHITE
                want = {"1-0": (1, 0, 0) if white else (0, 0, 1), "0-1": (0, 0, 1) if white else (1, 0, 0),
                        "1/2-1/2": (0, 1, 0)}[res]
                assert p.played == want
            if p.best_idx == lc0_index(board, mv):
                assert p.best == p.played
            else:
                assert p.best is not None
            idxs.append(lc0_index(board, mv))
            board.push(mv)
        assert g.move_hash == fnv1a64(idxs)


def test_best_value_comes_from_child_position(tmp_path):
    make_pgn(tmp_path / "t.pgn", n_games=3)
    out, _ = run_cfg(tmp_path, "a")
    layer = DummyLayer()
    from annotate.layers.base import Position
    for g in read_shard(out + "/annotate_000000000.bin"):
        game = list(games_from(tmp_path / "t.pgn"))[g.ordinal]
        board = game.board()
        for i, mv in enumerate(game.mainline_moves()):
            p = g.plies[i]
            best = next(m for m in board.legal_moves if lc0_index(board, m) == p.best_idx)
            if best != mv:
                child = board.copy()
                child.push(best)
                if not child.is_game_over():
                    ev = layer.evaluate([Position(child, [child], 2400, 2400)])[0]
                    assert p.best == pytest.approx(swap(ev.wdl), abs=1e-6)
            board.push(mv)


def test_resume_and_determinism(tmp_path):
    make_pgn(tmp_path / "t.pgn")
    out, _ = run_cfg(tmp_path, "a")
    shards = sorted(glob.glob(out + "/annotate_*.bin"))
    before = {s: open(s, "rb").read() for s in shards}
    os.remove(shards[1])
    run_cfg(tmp_path, "a")           # same folder: shard 1 is rebuilt, the others are skipped
    assert open(shards[1], "rb").read() == before[shards[1]]
    mtimes = {s: open(s, "rb").read() for s in shards}
    assert mtimes == before
    out2, _ = run_cfg(tmp_path, "b")
    for s in shards:
        assert open(os.path.join(out2, os.path.basename(s)), "rb").read() == before[s]


def test_capability_fallback(tmp_path):
    make_pgn(tmp_path / "t.pgn", n_games=6)
    out, _ = run_cfg(tmp_path, "v", layer=DummyLayer(policy=False))
    for g in read_shard(out + "/annotate_000000000.bin"):
        for p in g.plies:
            assert p.policy is None and p.best_idx is None and p.best is None
            assert p.root is not None and p.played is not None
    out, _ = run_cfg(tmp_path, "p", layer=DummyLayer(value=False))
    for g in read_shard(out + "/annotate_000000000.bin"):
        for p in g.plies:
            assert p.policy and p.best_idx is not None
            assert p.root is None and p.played is None and p.best is None


def test_no_best_eval(tmp_path):
    make_pgn(tmp_path / "t.pgn", n_games=4)
    out, _ = run_cfg(tmp_path, "n", best_eval=False)
    for g in read_shard(out + "/annotate_000000000.bin"):
        assert all(p.best is None for p in g.plies)
        assert all(p.best_idx is not None for p in g.plies)


def test_disk_guard_and_max_games(tmp_path):
    make_pgn(tmp_path / "t.pgn", n_games=10)
    out = str(tmp_path / "g")
    code = run(Config(pgn=str(tmp_path / "t.pgn"), out=out, min_free_gb=1e9, quiet=True), DummyLayer())
    assert code == 3 and glob.glob(out + "/annotate_*.bin") == []
    out, code = run_cfg(tmp_path, "m", max_games=5)
    games = [g for s in sorted(glob.glob(out + "/annotate_*.bin")) for g in read_shard(s)]
    assert code == 0 and all(g.ordinal < 5 for g in games) and games


def test_workers_cover_all_shards_and_match_single_run(tmp_path):
    make_pgn(tmp_path / "t.pgn")
    single, _ = run_cfg(tmp_path, "single")
    for w in range(2):
        run_cfg(tmp_path, "split", worker=w, workers=2)
    names = sorted(os.path.basename(p) for p in glob.glob(single + "/annotate_*.bin"))
    assert names == sorted(os.path.basename(p) for p in glob.glob(str(tmp_path / "split") + "/annotate_*.bin"))
    for n in names:
        assert open(os.path.join(single, n), "rb").read() == open(str(tmp_path / "split" / n), "rb").read()


def test_wrong_policy_keys_are_caught(tmp_path):
    class Bad(DummyLayer):
        def evaluate(self, batch):
            out = super().evaluate(batch)
            for ev in out:
                if ev.policy:
                    ev.policy.pop(next(iter(ev.policy)))   # drop one legal move
            return out

    make_pgn(tmp_path / "t.pgn", n_games=3)
    with pytest.raises(RuntimeError):
        run_cfg(tmp_path, "bad", layer=Bad())


def test_cli_best_value_modes(tmp_path):
    from annotate import cli
    from annotate.shards import read_shard
    make_pgn(tmp_path / "t.pgn", n_games=6)

    def annotations(mode_args, out):
        cli.main(["--pgn", str(tmp_path / "t.pgn"), "--out", str(tmp_path / out),
                  "--shard-games", "100", "--min-free-gb", "0"] + mode_args, layer=DummyLayer())
        shard = sorted(glob.glob(str(tmp_path / out / "annotate_*.bin")))[0]
        return [ply for game in read_shard(shard) for ply in game.plies]

    root_plies = annotations([], "root")                       # default is root
    exact_plies = annotations(["--best-value", "exact"], "exact")
    assert root_plies and all(p.best is None and p.root is not None for p in root_plies)
    assert any(p.best is not None for p in exact_plies)
    assert [p.best_idx for p in root_plies] == [p.best_idx for p in exact_plies]
    assert [p.root for p in root_plies] == [p.root for p in exact_plies]


class AsyncDummy(DummyLayer):
    """Dummy engine with a real submit/collect split that checks the order and counts calls in flight."""

    def __init__(self):
        super().__init__()
        self.open = 0
        self.peak = 0
        self.submitted = 0
        self.collected = 0

    def submit(self, batch):
        self.open += 1
        self.peak = max(self.peak, self.open)
        self.submitted += 1
        return self.submitted, [self._one(p) for p in batch]

    def collect(self, handle):
        number, out = handle
        self.collected += 1
        assert number == self.collected, "batches must be collected in the order they were submitted"
        self.open -= 1
        return out


def read_all(out):
    return {os.path.basename(s): open(s, "rb").read() for s in sorted(glob.glob(out + "/annotate_*.bin"))}


@pytest.mark.parametrize("inflight", [1, 2, 8, 50])
def test_inflight_does_not_change_output(tmp_path, inflight):
    make_pgn(tmp_path / "t.pgn")
    base, _ = run_cfg(tmp_path, "base", inflight=1)
    out, _ = run_cfg(tmp_path, f"f{inflight}", inflight=inflight)
    assert read_all(out) == read_all(base)


def test_async_layer_keeps_batches_in_flight_and_matches(tmp_path):
    make_pgn(tmp_path / "t.pgn")
    ref, _ = run_cfg(tmp_path, "ref", best_eval=False)
    for inflight in (1, 3, 8):
        layer = AsyncDummy()
        out, _ = run_cfg(tmp_path, f"a{inflight}", layer=layer, inflight=inflight, best_eval=False)
        assert read_all(out) == read_all(ref)
        assert layer.submitted == layer.collected and layer.open == 0
        assert layer.peak == inflight       # the pipeline fills up to the limit and never beyond


def test_cli_help_renders(capsys):
    """argparse treats % in help strings as a format character; --help crashed once on '26%'."""
    import pytest
    from annotate import cli
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--slow-tokens" in out and "--no-graph" in out
    assert "dummy" not in out and "--graph " not in out


def test_compare_shards(tmp_path, capsys):
    from annotate import compare_shards
    from annotate.shards import ShardWriter, read_shard
    make_pgn(tmp_path / "t.pgn")
    out, _ = run_cfg(tmp_path, "cmp_a", best_eval=False)
    shard = sorted(p for p in __import__("os").listdir(out) if p.endswith(".bin"))[0]
    path = str(out / shard) if hasattr(out, "joinpath") else f"{out}/{shard}"
    assert compare_shards.main([path, path]) == 0
    assert "byte-identical" in capsys.readouterr().out
    # a copy with one probability nudged by 0.001 must show up as a policy difference and no structure mismatch
    games = list(read_shard(path))
    first = games[0].plies[0]
    idx, p = first.policy[0]
    first.policy[0] = (idx, p + 0.001)
    nudged = str(tmp_path / "nudged.bin")
    writer = ShardWriter(nudged, games[0].ordinal)
    for g in games:
        writer.write_game(g)
    writer.close()
    result = compare_shards.compare(path, nudged)
    assert result["structure_mismatch"] == 0
    assert 0.0005 < result["max_policy_diff"] < 0.002
