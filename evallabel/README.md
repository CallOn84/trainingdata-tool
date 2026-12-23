# Stage A: eval labelling

Writes shard files (`eval_<first game, 9 digits>.bin`, plus `manifest.json`) holding per-position labels for
`trainingdata-tool` to merge into V6 chunks. The shard format is engine independent; `evallabel/shards.py` describes the layout.

## Run

    pip install python-chess numpy        # plus torch and the maia3 package for the maia3 adapter
    python -m evallabel.cli label --pgn kept_10pct.pgn --out labels --adapter maia3 --model maia3-79m \
        --elo-mode game-avg --max-games 2000        # pilot

### lc0 and Stockfish

    # an lc0 net: your own weights or a Maia-1 net (one node per position, the network's own policy and value)
    python -m evallabel.cli label --pgn kept.pgn --out labels_lc0 --adapter lc0 --weights maia-1900.pb.gz --engine /path/to/lc0 --engines 4

    # Stockfish: one depth-1 MultiPV search per position over every legal move
    python -m evallabel.cli label --pgn kept.pgn --out labels_sf --adapter stockfish --depth 1 --engine /path/to/stockfish --engines 6

Both run the engine as child processes over UCI (`evallabel/adapters/uci.py`), one search per position, and ask for the
history the driver holds (`position fen <oldest board> moves ...`). Neither uses Elo, so `--elo-mode` and `--elo-max` are refused
and games without an Elo header are labelled too.

lc0 profile (fixed in `adapters/lc0.py`): `go nodes 1`, `VerboseMoveStats true`, `PolicyTemperature 1.0`, `Threads 1`.
The adapter reads the printed `P:` per move and the root `WL` and `D` from the `info string node` line, and matches moves by
the printed policy index, so castling and Black's mirrored board need no special case. A net with a canonicalising input
format prints other indices; the adapter notices and stops. `--engines N` starts N processes, because a one-node search is
all round trip; how many pay off on your GPU is measured with `--max-games`.

Stockfish profile (fixed in `adapters/stockfish.py`): `MultiPV 256`, `UCI_ShowWDL true`, `go depth D`. `--depth` defaults to 1,
which plays every legal move once and lets Stockfish resolve captures and checks before it evaluates the result. That is
deliberate: a deeper search would label a position with what happens several moves later, a different objective from the
game being labelled. Depth 1 always finishes, so every position gets one line per legal move and the cost per position is
set by the position (a 38-move position takes about 3,000 nodes), with no node budget to choose. Value: the win/draw/loss
of the best line. Policy: softmax of each move's score in pawns (`cp / 100`, mate = 10 pawns, clamped to +-10) at
`--temperature` (default 0.5 pawns, provisional). The score is used and not the WDL because Stockfish's WDL saturates at
1000-0-0 in any clearly won position, which would give a mate and a blunder the same probability. `--engine-threads` and
`--engine-hash` set Threads and Hash per process; the manifest records the engine's version string, the depth, the
temperature and every option. A position with no complete block (not expected at a fixed depth) is counted as
`incomplete_positions` and keeps the one-hot record.

Every search is preceded by `ucinewgame`, so a position's answer does not depend on what the process saw before
(needed for repeatable labels and for resuming). On Stockfish that costs about 2 ms per position (measured at 1 to
16 MB Hash).
An engine that dies or hangs past the timeout is restarted and the position retried once; a second failure leaves that
position without labels and counts it (`failed_positions`). An engine whose output does not match what the adapter
relies on (a missing option, a missing move, a wrong index) stops the run with a message.
`--engine-option NAME=VALUE` passes extra UCI options such as `Backend=cuda-fp16`; the ones the profile fixes are refused.
At start-up each adapter runs a self-check on a few fixed positions (Black to move, castling, promotion, a position with
history, and for lc0 the same position twice).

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
  `lc0.py`, `stockfish.py`
- `tests/fake_uci_engine.py`: fake lc0 for the tests (prints lc0's verbose move statistics, can be told to misbehave)
- `tests/dummy_adapter.py`: deterministic fake engine for the tests (not on the command line)
- `tests/lc0_model.py`: independent Python model of lc0 `MoveToNNIndex`, used to cross-check `moves.py`

Add an engine by writing one adapter class with `capabilities()` and `evaluate()` and registering it in
`evallabel/adapters/__init__.py`. A UCI engine only needs a profile (command, options, what to send, how to read the
lines) on top of `UciPool`; see `lc0.py`, about 150 lines.
