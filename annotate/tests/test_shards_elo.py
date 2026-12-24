import os

import pytest

from annotate.elo import elo_pair, parse_elo
from annotate.shards import GameAnnotations, PlyAnnotation, ShardWriter, read_shard, valid_wdl


def test_roundtrip(tmp_path):
    path = str(tmp_path / "annotate_000000000.bin")
    w = ShardWriter(path, 0)
    full = PlyAnnotation(policy=[(5, 0.25), (9, 0.75)], root=(0.5, 0.25, 0.25), played=(0.25, 0.25, 0.5),
                    best_idx=9, best=(0.5, 0.5, 0.0))
    partial = PlyAnnotation(root=(1.0, 0.0, 0.0))
    empty = PlyAnnotation()
    w.write_game(GameAnnotations(0, 123456789012345, [full, partial, empty]))
    w.write_game(GameAnnotations(7, 42, [empty]))
    assert not os.path.exists(path)           # not visible until close
    w.close()
    games = list(read_shard(path))
    assert [g.ordinal for g in games] == [0, 7]
    assert games[0].move_hash == 123456789012345
    a, b, c = games[0].plies
    assert a.policy == [(5, 0.25), (9, 0.75)] and a.best_idx == 9
    assert a.root == (0.5, 0.25, 0.25) and a.played == (0.25, 0.25, 0.5) and a.best == (0.5, 0.5, 0.0)
    assert b.root == (1.0, 0.0, 0.0) and b.policy is None and b.best_idx is None
    assert c.groups == 0


def test_abort_leaves_nothing(tmp_path):
    path = str(tmp_path / "x.bin")
    w = ShardWriter(path, 0)
    w.abort()
    assert not os.path.exists(path) and not os.path.exists(path + ".tmp")


def test_valid_wdl():
    assert valid_wdl((0.2, 0.3, 0.5))
    assert not valid_wdl((0.2, 0.3, 0.6))
    assert not valid_wdl((-0.1, 0.6, 0.5))
    assert not valid_wdl(None)


def test_parse_elo():
    assert parse_elo("2451") == 2451
    assert parse_elo("?") is None and parse_elo("") is None and parse_elo(None) is None and parse_elo("0") is None


def test_elo_modes():
    assert elo_pair(2400, 2500, True, "game-avg") == (2450, 2450)
    assert elo_pair(2400, 2500, False, "game-avg") == (2450, 2450)
    assert elo_pair(2400, 2500, True, "side") == (2400, 2500)
    assert elo_pair(2400, 2500, False, "side") == (2500, 2400)
    assert elo_pair(None, 2500, True, "game-avg") is None
    assert elo_pair(None, None, True, "fixed:2454") == (2454, 2454)
    assert elo_pair(2900, 3000, True, "game-avg", elo_max=2600) == (2600, 2600)
    with pytest.raises(ValueError):
        elo_pair(1, 1, True, "nonsense")
