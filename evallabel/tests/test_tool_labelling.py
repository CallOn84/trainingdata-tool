"""trainingdata-tool -eval <model file>: the tool starts the labeller itself, then converts.

Needs the built tool: set TRAININGDATA_TOOL to its path (the test is skipped otherwise). The labeller runs with the fake
lczero module of these tests, so no GPU or lc0 build is needed; everything else (process start, adapter choice, worker
split, resume, conversion) is the real thing."""

import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path

import chess.pgn
import pytest

TOOL = os.environ.get("TRAININGDATA_TOOL")
SAMPLE_PGN = Path(__file__).resolve().parents[2] / "test" / "2008_SCT_LadiesOpen.pgn"
pytestmark = pytest.mark.skipif(not TOOL, reason="set TRAININGDATA_TOOL to the built trainingdata-tool")


@pytest.fixture
def work(tmp_path):
    shim = tmp_path / "shim" / "lczero"
    shim.mkdir(parents=True)
    (shim / "__init__.py").write_text("")
    (shim / "backends.py").write_text(
        "from tests.fake_lczero import FakeBackends\n_f = FakeBackends()\nWeights, Backend, GameState = _f.Weights, _f.Backend, _f.GameState\n")
    run = tmp_path / "run"
    run.mkdir()
    with open(SAMPLE_PGN) as src, open(run / "games.pgn", "w") as out:
        for _ in range(40):
            game = chess.pgn.read_game(src)
            print(game, file=out, end="\n\n")
    (run / "net.pb.gz").write_bytes(gzip.compress(b"not a real net"))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path / "shim"), str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env["PATH"]
    return run, env


def tool(run, env, *args):
    return subprocess.run([TOOL, *args], cwd=run, env=env, capture_output=True, text=True, timeout=300)


def test_model_file_is_labelled_then_converted_and_a_second_run_carries_on(work):
    run, env = work
    args = ["-eval", "net.pb.gz", "-eval-workers", "2", "-threads", "2", "-files-per-dir", "100", "games.pgn", "--", "--shard-games", "10"]
    first = tool(run, env, *args)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "lc0-bindings adapter (from the file)" in first.stdout
    shards = sorted(p.name for p in (run / "eval-games-lc0-bindings").glob("eval_*.bin"))
    assert len(shards) == 4
    assert len(list((run / "supervised-0").glob("game_*.gz"))) == 40
    second = tool(run, env, *args)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "Carrying on" in second.stdout


def test_workers_make_the_same_shards_as_one_process(work):
    run, env = work
    for workers, folder in (("1", "one"), ("3", "three")):
        done = tool(run, env, "-eval", "net.pb.gz", "-eval-workers", workers, "-eval-work", folder, "-files-per-dir", "100", "games.pgn",
                    "--", "--shard-games", "10")
        assert done.returncode == 0, done.stdout + done.stderr
        for stale in run.glob("supervised-*"):   # the second run converts into a clean folder
            shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
    for shard in (run / "one").glob("eval_*.bin"):
        assert shard.read_bytes() == (run / "three" / shard.name).read_bytes()


def test_wrong_options_are_refused_before_anything_starts(work):
    run, env = work
    refused = tool(run, env, "-eval", "net.pb.gz", "games.pgn", "--", "--workers", "9")
    assert refused.returncode == 1 and "cannot be given after '--'" in refused.stderr
    refused = tool(run, env, "-eval", "net.pb.gz", "-follow", "games.pgn")
    assert refused.returncode == 1 and "-follow is for shards" in refused.stderr
    assert not (run / "eval-games-lc0-bindings").exists()
    missing = tool(run, env, "-eval", "nothing.pb.gz", "games.pgn")
    assert missing.returncode == 1 and "was not found" in missing.stderr


def test_a_failing_labeller_stops_the_run_and_names_the_process(work):
    run, env = work
    failed = tool(run, env, "-eval", "net.pb.gz", "-eval-adapter", "stockfish", "-eval-workers", "2", "games.pgn")
    assert failed.returncode == 1
    assert "Labelling stopped" in failed.stderr and "Traceback" not in failed.stderr
    assert "Fix the cause" in failed.stderr      # running it again would fail the same way
    assert not (run / "supervised-0").exists()
