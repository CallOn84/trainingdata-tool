# Stage A: annotation

Writes shard files (`annotate_<first game, 9 digits>.bin`, plus `manifest.json`) holding per-position annotations for
`trainingdata-tool` to merge into V6 chunks. The shard format is engine independent; `annotate/shards.py` describes the layout.

## Run

`trainingdata-tool --annotate <engine> games.pgn` starts this program for you (one process per worker) and converts each shard of 1,000 games as soon as it is finished; see the README of the repository. The commands below run it by hand.

    pip install python-chess numpy        # plus torch and the maia3 package for the maia3 layer
    python -m annotate.cli --pgn kept_10pct.pgn --out annotations --layer maia3 --model maia3-79m \
        --elo-mode game-avg --max-games 2000        # pilot

### lc0

    python -m annotate.cli --pgn kept.pgn --out annotations_lc0 --layer lc0 --weights net.pb.gz
    # faster: several processes, each annotating every Nth shard (same command with --workers 4 --worker 0 to 3)

Annotations from an lc0 net (your own weights or a Maia-1 net): one node per position, the net's own policy and value, through
lc0's Python bindings, which hand the GPU 256 positions per call. The first lc0 layer ran the lc0 executable over UCI, one
round trip per position; it reached at most 407 positions per second with 8 processes and was removed. On an RTX 3070 and a
128x10 attention net the network alone now runs at about 23,900 positions per second in float16 (12,100 in float32).
lc0 uses no Elo, so `--elo-mode` and `--elo-max` are refused and games without an Elo header are annotated too.
The whole pipeline (game replay, annotations, shards) on 259,865 Elite positions: 1 process 5,116 positions per second, 3 processes
about 13,000, 4 about 15,300, 6 about 17,300 (19 hours for 1.19 billion); the rest of the time is Python in the driver, so
`--workers 4` to `6` pays off. Shards are byte-identical for 1 and 3 processes. Float16 against float32 and against lc0 over
UCI (100 games, 8,540 positions): the best move changes in 11 to 15 positions, policy up to 0.007 apart, value up to 0.005.
The bindings are not in lc0's releases, so this repository builds them: the `lc0-bindings` workflow
(`.github/workflows/lc0-bindings.yml` at the repository root) compiles the official lc0 source for Python 3.10 to 3.14
and publishes `lc0-bindings-<lc0 tag>` on the Releases page, as a `.zip` for Windows and a `.tar.gz` for Linux. Unpack it
anywhere and put the folder that CONTAINS `lczero/` on `PYTHONPATH`:

    # Windows (PowerShell). The zip holds the CUDA DLLs, so only the NVIDIA driver is needed.
    $env:PYTHONPATH = "C:\path\to\unzipped"
    # Linux (and WSL2 with Ubuntu 24.04 or newer). The CUDA 12 libraries must be on LD_LIBRARY_PATH.
    export PYTHONPATH=$HOME/lc0mod LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/lib/wsl/lib

The release is built for AVX2 CPUs and with nvcc's default GPU targets (sm_50 to sm_120, so the RTX 50 series is included).
To build the module yourself instead, build lc0 with `meson setup build -Dpython_bindings=true` (newer lc0 also needs
`pip install pybind11`), copy `build/backends.*` into a folder `lczero/` that also holds an empty `__init__.py`, and put
the parent folder on `PYTHONPATH`. The layer works with lc0 v0.32 and v0.33 (lc0 changed two calls between them; the
layer picks the form the module wants). It annotates the same on both: 60 positions with a Maia-1 net on the CPU backend,
policy at most 0.00001 apart, same top move everywhere.
`--backend` picks the lc0 backend (default `cuda-fp16`; `cuda` is float32). The backend options are fixed
(`policy_head=vanilla,value_head=winner,max_batch=256`). Policy is the softmax over the legal moves' logits at temperature 1;
value is the net's raw `q` and `d`. The removed UCI layer read a root value that lc0 had adjusted a little (rms 0.0017 apart), so value annotations from it differ by about that much. Float16 results depend slightly on the batch size, so every network call has
exactly 256 positions (a short batch is padded and the padding dropped): annotations do not depend on `--batch-size` or
`--chunk-games`, and a resumed run matches. There is no `ucinewgame` question, because the bindings keep no state between
calls. Tablebases are not used. The manifest records the weights' SHA-256, the backend, the options and the batch size.
`Weights.blocks()` and `Weights.filters()` are never called (they crash on a net with an attention body).

### stockfish

    # 6 processes with 2 engines each; run the same command with --worker 0 to 5 (each annotates every 6th shard)
    for i in 0 1 2 3 4 5; do
      python -m annotate.cli --pgn kept.pgn --out annotations_sf --layer stockfish --engine /path/to/frozen/stockfish \
          --engines 2 --workers 6 --worker $i &
    done; wait

One depth-1 MultiPV search per position over every legal move. Value: the win/draw/loss of the best line. Policy: softmax of
each move's score in pawns (`cp / 100`, mate = 10 pawns, clamped to +-10) at `--temperature` (default 0.5 pawns, provisional).
The score is used for the policy and not the WDL because Stockfish's WDL saturates at 1000-0-0 in any clearly won position,
which would give a mate and a blunder the same probability. Profile (fixed in `layers/stockfish.py`): `MultiPV 256`,
`UCI_ShowWDL true`, `Threads 1`, `Hash 1`, `go depth D` (`--depth`, default 1: each legal move played once plus capture
resolution, so an annotation describes the position and not a deeper line).

It needs a Stockfish with its learned tables frozen: download one from the releases of this repository (Linux and Windows,
built by `.github/workflows/stockfish-frozen.yml`), or build it from the official source with `stockfish/sf-nolearn.patch`
(3 lines; see `stockfish/README.md`). `python -m annotate.layers.stockfish PATH` checks any executable. A stock
Stockfish learns while it searches, so its answer depends on the searches before it and only `ucinewgame` makes annotations
repeatable, which costs 12 to 15 ms against about 2 ms of search. With the tables frozen, the layer clears only the
transposition table (`setoption name Hash value 1`) before each position and never sends `ucinewgame`. Measured on a 12-thread
Ryzen with 259,865 positions from Elite games: 6 processes with 2 engines each reach 4,480 positions per second (3.1 days for
1.19 billion; the engines alone reach 4,836), against 651 for 12 engines with a stock `ucinewgame` reset. One Python process
with 12 engines reaches only 1,740, because its reader threads share one interpreter lock, so use `--workers`. Annotations are
byte-identical for any number of engines and processes (checked with 12 and 5 engines). At start-up the layer checks the executable (44
positions of one game in a row against 44 fresh processes) and stops on a stock build.
The annotations are those of "Stockfish (the version used), depth 1, learned tables frozen" (measured on 18): against a stock reset the best move's score changed in
3 of 559 positions and 504 positions had at least one move scored differently (policy distance 0.012 on average at 1 pawn).
Several search threads per process are not offered. The answer then depends on thread timing, so a resumed shard would not match,
and at depth 1 there is little to split: one process with 10 threads reached 503 positions per second against 949 with one.
The manifest records the engine's version string and the SHA-256 of the executable, which contains its networks.

### maia3

Speed: run ONE process (the default). It keeps up to `--inflight` model calls (default 8) in flight, so input
preparation, annotation building and game replay run while the GPU works. This needs one change to the maia3 package:
`maia3/models.py` indexes a GPU tensor with a Python list (`sq_to[:, rank8_indices, :]`), which makes every model call
wait for the GPU. `python -m annotate.patch_maia3` replaces it with the plain slice `sq_to[:, 56:64, :]` (same result,
`--revert` undoes it), and the layer prints a warning at start-up while the line is still there.
Measured on an RTX 3070: one patched process with overlap reached 2,485 positions per second on the annotation pipeline
alone, against about 1,750 for three unpatched processes.
Board tokens come from `annotate/tokens.py`, a bitboard version of `maia3.dataset.tokenize_board` (about 4 microseconds
per board against about 100). Before the first batch the layer compares it with the official function on 24 real
positions and stops on any difference; `--slow-tokens` switches back to the official loop.
The CUDA graph is on by default (`--no-graph` turns it off): it captures the model call at the batch size (`--batch-size`, default 256). Launching the model
from Python took about 70 ms of CPU per batch on the RTX 3070 against about 100 ms of GPU time, which left the GPU
idle a quarter of the time; a replay costs about 1 ms. Short batches are padded to the full size (about 2% extra GPU
work). The first batch runs both ways and the run continues without the graph if the two differ or capture fails.
Padding can move float16 results in the last digits, so shards may differ from an eager run by a few parts in a
thousand: `python -m annotate.compare_shards OLD.bin NEW.bin` shows how much. `--compile` adds kernel fusion on top (about 5 to 7% faster after a one-time compile of about 26 s; not used for the full run).

Several processes (`--worker I --workers N`, I = 0 to N-1, each annotates every Nth shard) still work, but several model
copies time-slice one GPU and lose about 26% of the throughput of one process.

`--best-value root` (default) writes no separate best-move value; Stage B then uses the root value for
`best_q` and `best_d`. `--best-value exact` runs the model once more on the position after the model's top move
whenever that move differs from the played one (about 28% more model calls).

Run by hand, shards hold 10,000 games unless `--shard-games` says otherwise.

Re-running the same command resumes: finished shards are skipped, an interrupted shard is redone. The run stops
cleanly below `--min-free-gb` (default 50).

Progress prints at most once every 10 s (fixed) and once when a shard is written.

## Shard folder and manifest

Shards are named `annotate_<first game, 9 digits>.bin` (format magic `TSC1`, version 1). `shards.list_shards`, `read_shard`
and `compare_shards` read them. Shards named `eval_…`, written by earlier versions, are read too.

The first run into a folder writes `manifest.json`: PGN size, layer, model (for maia3 the alias and the SHA-256 of the
checkpoint file), `--elo-mode`, `--elo-max`, `--best-value`, `--shard-games` and `--max-games`. A later run into the same
folder must match all of them, otherwise it stops with exit code 4 before touching anything, because finished shards
would be mixed with annotations made under other settings. A folder that has shards and no manifest is refused the same way.
Settings that only move the last digits (`--precision`, graph, `--batch-size`, `--inflight`) are not compared.
Exit codes: 0 done, 3 stopped below `--min-free-gb`, 4 shard folder made under other settings.

## Test

    pip install pytest
    python -m pytest -q tests

## Files

- `annotate/moves.py`: python-chess move to lc0 policy index (castling is king-takes-rook, knight promotion has no suffix)
- `annotate/shards.py`: shard writer and reader, shard names (`annotate_<first game, 9 digits>.bin`)
- `annotate/manifest.py`: run manifest check
- `annotate/elo.py`: `--elo-mode game-avg | side | fixed:N`
- `annotate/driver.py`: replay, batching, played and best values, shards, resume, disk guard
- `annotate/layers/`: `base.py` (interface), `maia3.py` (official Maia-3 code path), `uci.py` (engine processes and pool),
  `lc0.py`, `stockfish.py`, `selfcheck.py` (the fixed positions the layers check at start-up)
- `stockfish/`: `sf-nolearn.patch` and the download, check and build steps for the frozen-tables Stockfish (the GitHub
  workflow that publishes the builds is `.github/workflows/stockfish-frozen.yml` at the repository root)
- `tests/fake_uci_engine.py`: fake UCI engine for the pool tests (can be told to crash or hang)
- `tests/fake_lczero.py`: fake `lczero.backends` for the bindings layer's tests
- `tests/dummy_layer.py`: deterministic fake engine for the tests (not on the command line)
- `tests/lc0_model.py`: independent Python model of lc0 `MoveToNNIndex`, used to cross-check `moves.py`

Add an engine by writing one layer class with `capabilities()` and `evaluate()` and registering it in
`annotate/layers/__init__.py`. A UCI engine only needs a profile (command, options, what to send, how to read the
lines) on top of `UciPool`; see `stockfish.py`.
