import json
import os
import re

import pytest

from evallabel import cli, driver, manifest
from evallabel.driver import Config, run
from evallabel.shards import list_shards, read_shard, shard_name
from tests.dummy_adapter import DummyAdapter
from tests.test_driver import make_pgn


def cfg_for(tmp, out, **kw):
    kw.setdefault("shard_games", 8)
    return Config(pgn=str(tmp / "t.pgn"), out=str(tmp / out), chunk_games=3, batch_size=17, min_free_gb=0.0,
                  quiet=True, best_eval=False, **kw)


def test_shard_names_and_manifest(tmp_path):
    make_pgn(tmp_path / "t.pgn")
    assert shard_name(16) == "eval_000000016.bin"
    out = str(tmp_path / "a")
    assert run(cfg_for(tmp_path, "a"), DummyAdapter()) == 0
    names = [os.path.basename(p) for p in list_shards(out)]
    assert names == ["eval_000000000.bin", "eval_000000008.bin", "eval_000000016.bin"]
    m = json.load(open(out + "/manifest.json"))
    assert m["adapter"] == "dummy" and m["best_value"] == "root" and m["shard_games"] == 8
    assert m["pgn_size"] == os.path.getsize(tmp_path / "t.pgn") and m["elo_mode"] == "game-avg"


def test_rerun_same_settings_resumes(tmp_path):
    make_pgn(tmp_path / "t.pgn")
    assert run(cfg_for(tmp_path, "a"), DummyAdapter()) == 0
    before = {p: open(p, "rb").read() for p in list_shards(str(tmp_path / "a"))}
    assert run(cfg_for(tmp_path, "a"), DummyAdapter()) == 0
    assert before == {p: open(p, "rb").read() for p in list_shards(str(tmp_path / "a"))}


@pytest.mark.parametrize("change", [dict(elo_mode="side"), dict(elo_max=2600), dict(best_eval=True),
                                    dict(shard_games=4), dict(max_games=5)])
def test_manifest_mismatch_stops_before_writing(tmp_path, capsys, change):
    make_pgn(tmp_path / "t.pgn")
    assert run(cfg_for(tmp_path, "a"), DummyAdapter()) == 0
    first = {p: open(p, "rb").read() for p in list_shards(str(tmp_path / "a"))}
    cfg = cfg_for(tmp_path, "a")
    for k, v in change.items():
        setattr(cfg, k, v)
    cfg.quiet = False
    assert run(cfg, DummyAdapter()) == 4
    err = capsys.readouterr().err
    assert "different settings" in err and "Use a new --out folder" in err
    assert first == {p: open(p, "rb").read() for p in list_shards(str(tmp_path / "a"))}


def test_manifest_mismatch_on_pgn_size_and_model(tmp_path, capsys):
    make_pgn(tmp_path / "t.pgn")
    assert run(cfg_for(tmp_path, "a"), DummyAdapter()) == 0
    other = DummyAdapter()
    other.identity = lambda: {"adapter": "dummy", "checkpoint_sha256": "x"}
    assert run(cfg_for(tmp_path, "a"), other) == 4
    with open(tmp_path / "t.pgn", "a") as f:
        f.write("\n[Event \"more\"]\n\n1. e4 *\n")
    cfg = cfg_for(tmp_path, "a")
    cfg.quiet = False
    capsys.readouterr()
    assert run(cfg, DummyAdapter()) == 4
    assert "pgn_size" in capsys.readouterr().err


def test_folder_with_shards_but_no_manifest_is_refused(tmp_path, capsys):
    make_pgn(tmp_path / "t.pgn")
    run(cfg_for(tmp_path, "src"), DummyAdapter())
    old = tmp_path / "old"
    old.mkdir()
    for p in list_shards(str(tmp_path / "src")):
        (old / os.path.basename(p)).write_bytes(open(p, "rb").read())
    shards = list_shards(str(old))
    assert sum(len(list(read_shard(p))) for p in shards) > 0
    assert open(shards[0], "rb").read(4) == b"TSC1"
    # a new run into that folder stops and writes nothing
    before = sorted(os.listdir(old))
    cfg = cfg_for(tmp_path, "old")
    cfg.quiet = False
    assert run(cfg, DummyAdapter()) == 4
    assert "older run" in capsys.readouterr().err
    assert sorted(os.listdir(old)) == before and not (old / "manifest.json").exists()


def test_partial_unfinished_files_are_not_shards(tmp_path):
    (tmp_path / "eval_000000000.bin.tmp").write_bytes(b"x")
    (tmp_path / "eval_000000000.bin.stats.json").write_text("{}")
    assert list_shards(str(tmp_path)) == []


def test_progress_is_time_based_and_fixed(tmp_path, capsys, monkeypatch):
    make_pgn(tmp_path / "t.pgn")
    cfg = cfg_for(tmp_path, "quiet_run")
    cfg.quiet = False
    run(cfg, DummyAdapter())
    err = capsys.readouterr().err
    assert not re.search(r"shard \d+: \d+/\d+ games", err)   # a fast run prints no mid-shard line (under 10 s)
    assert err.count("written:") == 3 and "done:" in err      # one line per finished shard
    monkeypatch.setattr(driver, "PROGRESS_SECONDS", 0.0)
    cfg = cfg_for(tmp_path, "chatty")
    cfg.quiet = False
    run(cfg, DummyAdapter())
    assert len(re.findall(r"shard \d+: \d+/\d+ games", capsys.readouterr().err)) > 3   # interval 0: every chunk logs


def test_cli_has_no_progress_option_and_no_dummy(tmp_path):
    make_pgn(tmp_path / "t.pgn")
    with pytest.raises(SystemExit):
        cli.main(["label", "--pgn", str(tmp_path / "t.pgn"), "--out", str(tmp_path / "x"), "--adapter", "dummy"])
    with pytest.raises(SystemExit):
        cli.main(["label", "--pgn", str(tmp_path / "t.pgn"), "--out", str(tmp_path / "x"), "--progress-seconds", "5"])


def test_graph_flags(monkeypatch, tmp_path):
    """The graph is on unless --no-graph; the old --graph still parses."""
    seen = {}

    def fake_make(name, **options):
        seen.update(options)
        return DummyAdapter()

    monkeypatch.setattr(cli, "make_adapter", fake_make)
    make_pgn(tmp_path / "t.pgn", n_games=2)
    base = ["label", "--pgn", str(tmp_path / "t.pgn"), "--min-free-gb", "0", "--batch-size", "32"]
    cli.main(base + ["--out", str(tmp_path / "g1")])
    assert seen["graph"] is True and seen["graph_batch"] == 32
    cli.main(base + ["--out", str(tmp_path / "g2"), "--no-graph"])
    assert seen["graph"] is False
    cli.main(base + ["--out", str(tmp_path / "g3"), "--graph"])
    assert seen["graph"] is True


def test_maia3_identity_hashes_the_checkpoint(tmp_path):
    from evallabel.adapters.maia3 import Maia3Adapter
    ckpt = tmp_path / "m.pt"
    ckpt.write_bytes(b"weights")
    adapter = Maia3Adapter.__new__(Maia3Adapter)          # no torch here, so skip __init__
    adapter._model_alias = "maia3-79m"
    adapter.cfg = type("C", (), {"checkpoint_path": str(ckpt)})()
    ident = adapter.identity()
    assert ident == {"adapter": "maia3", "model": "maia3-79m", "checkpoint_sha256": manifest.file_sha256(str(ckpt))}
    assert adapter.identity() is ident                    # hashed once


def test_two_workers_starting_together_share_one_manifest(tmp_path):
    import threading
    make_pgn(tmp_path / "t.pgn")
    codes = {}

    def go(i):
        codes[i] = run(cfg_for(tmp_path, "w", worker=i, workers=2), DummyAdapter())

    threads = [threading.Thread(target=go, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == {0: 0, 1: 0}
    assert [os.path.basename(p) for p in list_shards(str(tmp_path / "w"))] == [
        "eval_000000000.bin", "eval_000000008.bin", "eval_000000016.bin"]
