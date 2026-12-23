# Stage A: eval labelling

Writes shard files (`eval_<first game, 9 digits>.bin`, plus `manifest.json`) holding per-position labels for
`trainingdata-tool` to merge into V6 chunks. The shard format is engine independent; `evallabel/shards.py` describes the layout.

## Run

    pip install python-chess numpy        # plus torch and the maia3 package for the maia3 adapter
    python -m evallabel.cli label --pgn kept_10pct.pgn --out labels --adapter maia3 --model maia3-79m \
        --elo-mode game-avg --max-games 2000        # pilot

### lc0

    # an lc0 net: your own weights or a Maia-1 net (one node per position, the network's own policy and value)
    python -m evallabel.cli label --pgn kept.pgn --out labels_lc0 --adapter lc0 --weights maia-1900.pb.gz --engine /path/to/lc0 --engines 4

lc0 runs as child processes over UCI (`evallabel/adapters/uci.py`), one search per position, and is given the history the
driver holds (`position fen <oldest board> moves ...`). It uses no Elo, so `--elo-mode` and `--elo-max` are refused and games
without an Elo header are labelled too. An `lc0.config` next to the executable is read by lc0 as usual (backend, backend
options, tablebase paths); tablebases do not change the labels at one node and do not speed the run up.

lc0 profile (fixed in `adapters/lc0.py`): `go nodes 1`, `VerboseMoveStats true`, `PolicyTemperature 1.0`, `Threads 1`.
The adapter reads the printed `P:` per move and the root `WL` and `D` from the `info string node` line, and matches moves by
the printed policy index, so castling and Black's mirrored board need no special case. A net with a canonicalising input
format prints other indices; the adapter notices and stops. `--engines N` starts N processes, because a one-node search is
all round trip; how many pay off on your GPU is measured with `--max-games`.

Every search is preceded by `ucinewgame`, so a position's answer does not depend on what the process saw before
(needed for repeatable labels and for resuming). Skipping it was measured on 3,468 positions from 40 games with one
process: 911 of them got different labels (policy up to 0.69 apart, a different top move in 6), and the run was only
about 20% faster (222 against 179 positions per second). The reset stays.
An engine that dies or hangs past the timeout is restarted and the position retried once; a second failure leaves that
position without labels and counts it (`failed_positions`). An engine whose output does not match what the adapter
relies on (a missing option, a missing move, a wrong index) stops the run with a message.
`--engine-option NAME=VALUE` passes extra UCI options such as `Backend=cuda-fp16`; the ones the profile fixes are refused.
At start-up the adapter runs a self-check on a few fixed positions (Black to move, castling, promotion, a position with
history, and the same position twice).

### lc0-bindings

    python -m evallabel.cli label --pgn kept.pgn --out labels_lc0 --adapter lc0-bindings --weights net.pb.gz
    # faster: several processes, each labelling every Nth shard (same command with --workers 4 --worker 0 to 3)

The same labels as `lc0` (one node, the net's own policy and value) through lc0's Python bindings, which hand the GPU 256
positions per call instead of one UCI round trip each. On an RTX 3070 and a 128x10 attention net the network alone runs
at about 23,900 positions per second in float16 (12,100 in float32), against at most 407 for `lc0` over UCI with 8 processes.
The whole pipeline (game replay, labels, shards) on 259,865 Elite positions: 1 process 5,116 positions per second, 3 processes
about 13,000, 4 about 15,300, 6 about 17,300 (19 hours for 1.19 billion); the rest of the time is Python in the driver, so
`--workers 4` to `6` pays off. Shards are byte-identical for 1 and 3 processes. Float16 against float32 and against lc0 over
UCI (100 games, 8,540 positions): the best move changes in 11 to 15 positions, policy up to 0.007 apart, value up to 0.005.
The bindings are not in lc0's releases: build lc0 with `meson setup build -Dpython_bindings=true`, copy
`build/backends.*.so` into a folder `lczero/` that also holds an empty `__init__.py`, and put the parent folder on
`PYTHONPATH` (and the CUDA libraries on `LD_LIBRARY_PATH`).
`--backend` picks the lc0 backend (default `cuda-fp16`; `cuda` is float32). The backend options are fixed
(`policy_head=vanilla,value_head=winner,max_batch=256`). Policy is the softmax over the legal moves' logits at temperature 1;
value is the net's raw `q` and `d`. lc0 over UCI prints a root value it has adjusted a little (rms 0.0017 apart), so the two
adapters' value labels differ by about that much. Float16 results depend slightly on the batch size, so every network call has
exactly 256 positions (a short batch is padded and the padding dropped): labels do not depend on `--batch-size` or
`--chunk-games`, and a resumed run matches. There is no `ucinewgame` question, because the bindings keep no state between
calls. Tablebases are not used. The manifest records the weights' SHA-256, the backend, the options and the batch size.
`Weights.blocks()` and `Weights.filters()` are never called (they crash on a net with an attention body).

### stockfish

    # 6 processes with 2 engines each; run the same command with --worker 0 to 5 (each labels every 6th shard)
    for i in 0 1 2 3 4 5; do
      python -m evallabel.cli label --pgn kept.pgn --out labels_sf --adapter stockfish --engine /path/to/frozen/stockfish \
          --engines 2 --workers 6 --worker $i &
    done; wait

One depth-1 MultiPV search per position over every legal move. Value: the win/draw/loss of the best line. Policy: softmax of
each move's score in pawns (`cp / 100`, mate = 10 pawns, clamped to +-10) at `--temperature` (default 0.5 pawns, provisional).
The score is used for the policy and not the WDL because Stockfish's WDL saturates at 1000-0-0 in any clearly won position,
which would give a mate and a blunder the same probability. Profile (fixed in `adapters/stockfish.py`): `MultiPV 256`,
`UCI_ShowWDL true`, `Threads 1`, `Hash 1`, `go depth D` (`--depth`, default 1: each legal move played once plus capture
resolution, so a label describes the position and not a deeper line).

It needs a Stockfish with its learned tables frozen: download one from the releases of this repository (Linux and Windows,
built by `.github/workflows/stockfish-frozen.yml`), or build it from the official source with `stockfish/sf-nolearn.patch`
(3 lines; see `stockfish/README.md`). `python -m evallabel.adapters.stockfish PATH` checks any executable. A stock
Stockfish learns while it searches, so its answer depends on the searches before it and only `ucinewgame` makes labels
repeatable, which costs 12 to 15 ms against about 2 ms of search. With the tables frozen, the adapter clears only the
transposition table (`setoption name Hash value 1`) before each position and never sends `ucinewgame`. Measured on a 12-thread
Ryzen with 259,865 positions from Elite games: 6 processes with 2 engines each reach 4,480 positions per second (3.1 days for
1.19 billion; the engines alone reach 4,836), against 651 for 12 engines with a stock `ucinewgame` reset. One Python process
with 12 engines reaches only 1,740, because its reader threads share one interpreter lock, so use `--workers`. Labels are
byte-identical for any number of engines and processes (checked with 12 and 5 engines). At start-up the adapter checks the executable (44
positions of one game in a row against 44 fresh processes) and stops on a stock build.
The labels are those of "Stockfish (the version used), depth 1, learned tables frozen" (measured on 18): against a stock reset the best move's score changed in
3 of 559 positions and 504 positions had at least one move scored differently (policy distance 0.012 on average at 1 pawn).
Several search threads per process are not offered. The answer then depends on thread timing, so a resumed shard would not match,
and at depth 1 there is little to split: one process with 10 threads reached 503 positions per second against 949 with one.
The manifest records the engine's version string and the SHA-256 of the executable, which contains its networks.

### maia3

Speed: run ONE process (the default). It keeps up to `--inflight` model calls (default 8) in flight, so input
preparation, label building and game replay run while the GPU works. This needs one change to the maia3 package:
`maia3/models.py` indexes a GPU tensor with a Python list (`sq_to[:, rank8_indices, :]`), which makes every model call
wait for the GPU. `python -m evallabel.patch_maia3` replaces it with the plain slice `sq_to[:, 56:64, :]` (same result,
`--revert` undoes it), and the adapter prints a warning at start-up while the line is still there.
Measured on an RTX 3070: one patched process with overlap reached 2,485 positions per second on the labelling pipeline
alone, against about 1,750 for three unpatched processes.
Board tokens come from `evallabel/tokens.py`, a bitboard version of `maia3.dataset.tokenize_board` (about 4 microseconds
per board against about 100). Before the first batch the adapter compares it with the official function on 24 real
positions and stops on any difference; `--slow-tokens` switches back to the official loop.
The CUDA graph is on by default (`--no-graph` turns it off): it captures the model call at the batch size (`--batch-size`, default 256). Launching the model
from Python took about 70 ms of CPU per batch on the RTX 3070 against about 100 ms of GPU time, which left the GPU
idle a quarter of the time; a replay costs about 1 ms. Short batches are padded to the full size (about 2% extra GPU
work). The first batch runs both ways and the run continues without the graph if the two differ or capture fails.
Padding can move float16 results in the last digits, so shards may differ from an eager run by a few parts in a
thousand: `python -m evallabel.compare_shards OLD.bin NEW.bin` shows how much. `--compile` adds kernel fusion on top (about 5 to 7% faster after a one-time compile of about 26 s; not used for the full run).

Several processes (`--worker I --workers N`, I = 0 to N-1, each labels every Nth shard) still work, but several model
copies time-slice one GPU and lose about 26% of the throughput of one process.

`--best-value root` (default) writes no separate best-move value; Stage B then uses the root value for
`best_q` and `best_d`. `--best-value exact` runs the model once more on the position after the model's top move
whenever that move differs from the played one (about 28% more model calls).

Re-running the same command resumes: finished shards are skipped, an interrupted shard is redone. The run stops
cleanly below `--min-free-gb` (default 50).

Progress prints at most once every 10 s (fixed) and once when a shard is written.

## Shard folder and manifest

Shards are named `eval_<first game, 9 digits>.bin` (format magic `TSC1`, version 1). `shards.list_shards`, `read_shard`
and `compare_shards` read them.

The first run into a folder writes `manifest.json`: PGN size, adapter, model (for maia3 the alias and the SHA-256 of the
checkpoint file), `--elo-mode`, `--elo-max`, `--best-value`, `--shard-games` and `--max-games`. A later run into the same
folder must match all of them, otherwise it stops with exit code 4 before touching anything, because finished shards
would be mixed with labels made under other settings. A folder that has shards and no manifest is refused the same way.
Settings that only move the last digits (`--precision`, graph, `--batch-size`, `--inflight`) are not compared.
Exit codes: 0 done, 3 stopped below `--min-free-gb`, 4 shard folder made under other settings.

## Test

    pip install pytest
    python -m pytest -q tests

## Files

- `evallabel/moves.py`: python-chess move to lc0 policy index (castling is king-takes-rook, knight promotion has no suffix)
- `evallabel/shards.py`: shard writer and reader, shard names (`eval_<first game, 9 digits>.bin`)
- `evallabel/manifest.py`: run manifest check
- `evallabel/elo.py`: `--elo-mode game-avg | side | fixed:N`
- `evallabel/driver.py`: replay, batching, played and best values, shards, resume, disk guard
- `evallabel/adapters/`: `base.py` (interface), `maia3.py` (official Maia-3 code path), `uci.py` (engine processes and pool),
  `lc0.py`, `lc0_bindings.py`, `stockfish.py`, `selfcheck.py` (the fixed positions the adapters check at start-up)
- `stockfish/`: `sf-nolearn.patch` and the download, check and build steps for the frozen-tables Stockfish (the GitHub
  workflow that publishes the builds is `.github/workflows/stockfish-frozen.yml` at the repository root)
- `tests/fake_uci_engine.py`: fake lc0 for the tests (prints lc0's verbose move statistics, can be told to misbehave)
- `tests/fake_lczero.py`: fake `lczero.backends` for the bindings adapter's tests
- `tests/dummy_adapter.py`: deterministic fake engine for the tests (not on the command line)
- `tests/lc0_model.py`: independent Python model of lc0 `MoveToNNIndex`, used to cross-check `moves.py`

Add an engine by writing one adapter class with `capabilities()` and `evaluate()` and registering it in
`evallabel/adapters/__init__.py`. A UCI engine only needs a profile (command, options, what to send, how to read the
lines) on top of `UciPool`; see `lc0.py`, about 150 lines.
