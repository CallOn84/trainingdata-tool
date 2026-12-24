"""trainingdata-tool --annotate <model file>: the tool starts the annotator itself, then converts.

Needs the built tool: set TRAININGDATA_TOOL to its path (the test is skipped otherwise). The annotator runs with the fake
lczero module of these tests, so no GPU or lc0 build is needed; everything else (process start, layer choice, worker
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


def test_model_file_is_annotated_then_converted_and_a_second_run_carries_on(work):
    run, env = work
    args = ["--annotate", "net.pb.gz", "--annotate-workers", "2", "--threads", "2", "--files-per-dir", "100", "games.pgn", "--", "--shard-games", "10"]
    first = tool(run, env, *args)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "lc0 layer (auto-detected)" in first.stdout
    shards = sorted(p.name for p in (run / "annotate-games-net").glob("annotate_*.bin"))
    assert len(shards) == 4
    assert len(list((run / "supervised-0").glob("game_*.gz"))) == 40
    second = tool(run, env, *args)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "Carrying on" in second.stdout


def test_workers_make_the_same_shards_as_one_process(work):
    run, env = work
    shutil.copy(run / "net.pb.gz", run / "other.pb.gz")
    for net, workers, option in (("net.pb.gz", "1", "--annotate"), ("other.pb.gz", "3", "-a")):
        done = tool(run, env, option, net, "--annotate-layer", "auto-detect", "--annotate-workers", workers,
                    "--files-per-dir", "100", "-t", "2", "games.pgn", "--", "--shard-games", "10")
        assert done.returncode == 0, done.stdout + done.stderr
        for stale in run.glob("supervised-*"):   # the second run converts into a clean folder
            shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
    shards = sorted((run / "annotate-games-net").glob("annotate_*.bin"))
    assert len(shards) == 4
    for shard in shards:
        assert shard.read_bytes() == (run / "annotate-games-other" / shard.name).read_bytes()


def test_shards_of_earlier_versions_and_their_output_are_still_accepted(work):
    run, env = work
    first = tool(run, env, "--annotate", "net.pb.gz", "--files-per-dir", "100", "games.pgn", "--", "--shard-games", "10")
    assert first.returncode == 0, first.stdout + first.stderr
    folder = run / "annotate-games-net"
    for shard in folder.glob("annotate_*.bin"):
        shard.rename(folder / shard.name.replace("annotate_", "eval_"))
    run_file = run / "supervised-run.txt"
    run_file.write_text(run_file.read_text().replace("annotate-alpha", "eval-alpha"))
    again = tool(run, env, "-a", "annotate-games-net", "--files-per-dir", "100", "-l", "problems.log", "games.pgn")
    assert again.returncode == 0, again.stdout + again.stderr
    assert "4 shards" in again.stdout and "Carrying on" in again.stdout
    assert (run / "problems.log").exists()


def test_wrong_options_are_refused_before_anything_starts(work):
    run, env = work
    for old in ("-f", "--follow", "-eval", "-eval-adapter", "-eval-work", "-eval-python", "-follow", "-threads", "-error-log",
                "-files-per-dir", "-help", "--annotate-work", "--annotate-python"):
        gone = tool(run, env, old, "net.pb.gz", "games.pgn")
        assert gone.returncode == 1 and f"Unknown option '{old}'" in gone.stderr, old
    refused = tool(run, env, "--annotate", "net.pb.gz", "games.pgn", "--", "--workers", "9")
    assert refused.returncode == 1 and "cannot be given after '--'" in refused.stderr
    assert not (run / "annotate-games-net").exists()
    missing = tool(run, env, "--annotate", "nothing.pb.gz", "games.pgn")
    assert missing.returncode == 1 and "was not found" in missing.stderr


def test_a_failing_annotator_stops_the_run_and_names_the_process(work):
    run, env = work
    failed = tool(run, env, "--annotate", "net.pb.gz", "--annotate-layer", "stockfish", "--annotate-workers", "2", "games.pgn")
    assert failed.returncode == 1
    assert "Annotation stopped" in failed.stderr and "Traceback" not in failed.stderr
    assert "Fix the cause" in failed.stderr      # running it again would fail the same way
    assert not (run / "supervised-0").exists()


def test_games_wait_for_their_own_shard_when_workers_finish_out_of_order(work):
    run, env = work
    done = tool(run, env, "--annotate", "net.pb.gz", "--annotate-workers", "3", "--files-per-dir", "100", "-t", "2",
                "games.pgn", "--", "--shard-games", "4")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "40 games applied" in done.stdout


def test_a_new_folder_gets_small_shards_and_an_earlier_one_keeps_its_size(work):
    run, env = work
    folder = run / "annotate-games-net"
    args = ["--annotate", "net.pb.gz", "--files-per-dir", "100", "games.pgn"]
    first = tool(run, env, *args)
    assert first.returncode == 0, first.stdout + first.stderr
    assert '"shard_games": 1000,' in (folder / "manifest.json").read_text()
    shutil.rmtree(folder)
    shutil.rmtree(run / "supervised-0")
    (run / "supervised-run.txt").unlink()
    earlier = tool(run, env, *args, "--", "--shard-games", "10000")
    assert earlier.returncode == 0, earlier.stdout + earlier.stderr
    again = tool(run, env, *args)
    assert again.returncode == 0, again.stdout + again.stderr
    assert '"shard_games": 10000,' in (folder / "manifest.json").read_text()
