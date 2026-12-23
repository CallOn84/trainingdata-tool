"""Stockfish adapter: per-move values from one depth-1 MultiPV search, turned into a value and a softmax policy.

One position is one search to `depth` (default 1) with `MultiPV 256` (Stockfish clamps it to the number of legal
moves), so every legal move gets a line `info depth D ... multipv K score ... wdl W D L ... pv <move> ...`. The line of a
move holds the value of playing it, from the mover's point of view, in permille. From the last depth for which every
legal move has a line:

* value: the win/draw/loss of the best line (multipv 1), which is the root value;
* policy: `p(move) is proportional to exp((s - s_best) / temperature)`, where `s` is the line's score in pawns
  (`score cp / 100`, a mate counted as +-10 pawns minus 0.01 per move so a faster mate ranks higher, everything
  clamped to +-10).

The score is used for the policy and the WDL only for the values, because Stockfish's WDL saturates at 1000-0-0 once
a side is clearly winning, which would give a mate and a blunder the same probability. The temperature (in pawns) is
a free parameter recorded in the run manifest. Stockfish's WDL describes engine play, not human results, and a
depth 1 search is coarse; both are properties of this source, not bugs.

Why depth and not nodes: the labels should describe the position and the move, not what a long search would find
several moves later, which would measure a different objective than the game being labelled. Depth 1 is each legal
move played once, followed by Stockfish's capture-and-check resolution and its evaluation of the result. It always
finishes, so every position gets a full block, and the cost per position is fixed by the position, not by a budget.

Frozen tables (why this adapter needs a patched Stockfish)
----------------------------------------------------------
A stock Stockfish learns while it searches: its history, correction and pawn-history tables change with every
search, so the answer to a position depends on what it searched before. The usual cure is `ucinewgame`, which clears
all of them, but that clear is memory bound and costs 12 to 15 ms against about 2 ms of search, and more processes
stop helping near 650 positions per second. `stockfish/sf-nolearn.patch` (3 lines in `src/history.h`) makes every table
write do nothing when the environment variable `SF_NOLEARN` is set. With the tables frozen the only state left is the
transposition table, which `setoption name Hash value 1` clears (and re-allocates at 1 MB) before each position. That
gives the same labels as a full `ucinewgame` on a frozen build, at 1.9 to 2.1 ms per position instead of 15.

Speed: run several labelling processes (`--workers N --worker I`) with one or two engines each. The reader threads of one
Python process share its interpreter lock: one process with 12 engines reached 1,740 positions per second on 259,865 Elite
positions, 6 processes with 2 engines each reached 4,480 (the engines alone, without Python, 4,836), against 651 for 12
engines with a stock `ucinewgame` reset (12-thread Ryzen, 2026-12-23). Labels are byte-identical for any number of
engines and processes.

The adapter starts every process with `SF_NOLEARN=1`, never sends `ucinewgame`, and sends `Hash value 1` before each
position. At start-up the self-check labels 44 positions of one game in a row on one process and again each on a fresh
process after `ucinewgame`; the two must agree on every move's score and WDL. A stock binary fails this check (its tables
learn) and the adapter stops with a message that points to the patch.

The labels are not those of a stock Stockfish: against a stock reset on 559 positions the best move's score changed in
3 and the top move in 3, while 504 positions had at least one move scored differently (mean policy distance at 1 pawn
temperature 0.012). They are the labels of "Stockfish 18, depth 1, learned tables frozen", which is what the manifest
records (the engine's version string and the SHA-256 of the executable, which includes its networks).

More than one search thread is not offered: with Lazy SMP the answer depends on thread timing, so a resumed shard would
not match, and at depth 1 there is little to split (measured: 1 process x 10 threads reached 503 positions per second,
against 949 for one thread).

Fixed by this profile: `UCI_ShowWDL true`, `MultiPV 256`, `Threads 1`, `Hash 1`. Elo is not used.
"""

from __future__ import annotations

import math
import shutil
import threading
from typing import Dict, List, Optional, Sequence, Set, Union

import chess

from ..manifest import file_sha256
from .base import EngineAdapter, Evaluation, Position
from .uci import EngineOutputError, UciEngine, UciPool, position_command, start_engines

FROZEN_BUILDS_URL = "https://github.com/CallOn84/trainingdata-tool/releases"   # prebuilt patched Stockfish, see the README

MULTIPV = 256
SCORE_CLAMP = 10.0   # pawns
FROZEN_ENV = {"SF_NOLEARN": "1"}          # read by the patched build; a stock build ignores it
RESET = "setoption name Hash value 1"     # clears the transposition table (after a search the option is re-applied)
SELFCHECK_GAME = ("e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Nb8 d4 Nbd7 Nbd2 Bb7 Bc2 Re8 Nf1 Bf8 "
                  "Ng3 g6 a4 c5 d5 c4 Bg5 h6 Be3 Nh5 Nh2 Qf6 Qd2 Kg7 b4 cxb3 Bxb3 Nb6").split()   # 44 plies, one en passant


class IncompleteSearch(Exception):
    """The node limit ended the search before one depth covered every legal move. The position gets no labels."""


def _field(tokens: List[str], key: str) -> Optional[int]:
    try:
        return int(tokens[tokens.index(key) + 1])
    except (ValueError, IndexError):
        return None


def _score_pawns(tokens: List[str]) -> float:
    at = tokens.index("score")
    kind, value = tokens[at + 1], int(tokens[at + 2])
    if kind == "cp":
        pawns = value / 100.0
    elif kind == "mate":
        pawns = (SCORE_CLAMP - 0.01 * abs(value)) * (1 if value > 0 else -1)
    else:
        raise ValueError(kind)
    return max(-SCORE_CLAMP, min(SCORE_CLAMP, pawns))


def parse_line(line: str):
    """(depth, multipv, wdl permille triple, first pv move, score in pawns) from one `info depth` line, or None to skip it.

    Lines that carry a bound (`lowerbound`, `upperbound`) are unfinished and skipped.
    """
    tokens = line.split()
    if len(tokens) < 8 or tokens[0] != "info" or tokens[1] != "depth":
        return None
    if "lowerbound" in tokens or "upperbound" in tokens:
        return None
    try:
        depth = int(tokens[2])
        multipv = _field(tokens, "multipv") or 1
        wdl_at = tokens.index("wdl")
        wdl = (int(tokens[wdl_at + 1]), int(tokens[wdl_at + 2]), int(tokens[wdl_at + 3]))
        move = tokens[tokens.index("pv") + 1]
        score = _score_pawns(tokens)
    except (ValueError, IndexError):
        return None
    return depth, multipv, wdl, move, score


def last_complete_block(lines: List[str], n_legal: int):
    """The newest printed block that holds one line per legal move, all at the same depth.

    Stockfish prints its MultiPV lines as a block that starts at multipv 1. When the node limit stops it partway
    through a depth, the last block mixes lines of the new depth (moves already searched) with lines of the old
    depth (moves not reached yet, printed with the old score), so that block is skipped and the one before it,
    a finished depth, is used. Returns [(multipv, wdl permille, first pv move, score in pawns)] or None.
    """
    block: List[tuple] = []
    bad = False
    for line in reversed(lines):
        if not line.startswith("info depth "):
            continue
        parsed = parse_line(line)
        if parsed is None:
            bad = True            # a bound line or a line without wdl poisons the block it sits in
        else:
            block.append(parsed)
            if parsed[1] != 1:
                continue
        if parsed is not None and parsed[1] == 1:    # a block starts at multipv 1
            if (not bad and len(block) == n_legal and len({b[0] for b in block}) == 1
                    and sorted(b[1] for b in block) == list(range(1, n_legal + 1))):
                return [(b[1], b[2], b[3], b[4]) for b in block]
            block, bad = [], False
    return None


def build_evaluation(board: chess.Board, lines: List[str], temperature: float) -> Evaluation:
    legal = {m.uci(): m for m in board.legal_moves}
    chosen = last_complete_block(lines, len(legal))
    if chosen is None:
        raise IncompleteSearch(f"no complete block of {len(legal)} lines (one per legal move) in {board.fen()}")
    q: Dict[chess.Move, float] = {}
    best_wdl = None
    for multipv, wdl, move_text, score in chosen:
        move = legal.get(move_text)
        if move is None or move in q:
            raise EngineOutputError(f"Stockfish line for {move_text!r} is not a distinct legal move in {board.fen()}")
        q[move] = score
        if multipv == 1:
            best_wdl = wdl
    top = max(q.values())
    weights = {m: math.exp((v - top) / temperature) for m, v in q.items()}
    total = sum(weights.values())
    policy = {m: w / total for m, w in weights.items()}
    return Evaluation(policy=policy, wdl=(best_wdl[0] / 1000.0, best_wdl[1] / 1000.0, best_wdl[2] / 1000.0))


class StockfishAdapter(EngineAdapter):
    name = "stockfish"

    def __init__(self, depth: int = 1, temperature: float = 0.5, engine: Union[str, Sequence[str]] = "stockfish", engines: int = 1,
                 extra_options: Optional[Dict[str, str]] = None, timeout: float = 300.0, selfcheck: bool = True):
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        extra = dict(extra_options or {})
        fixed = {"uci_showwdl", "multipv", "threads", "hash"}
        clash = sorted(k for k in extra if k.lower() in fixed)
        if clash:
            raise ValueError(f"{', '.join(clash)} are fixed by the profile")
        self.depth = depth
        self.temperature = temperature
        self.incomplete = 0
        self._lock = threading.Lock()
        self._options = {"UCI_ShowWDL": "true", "MultiPV": str(MULTIPV), "Threads": "1", "Hash": "1"}
        self._options.update(extra)
        self._go = f"go depth {depth}"
        self._command = [engine] if isinstance(engine, str) else list(engine)
        self._timeout = timeout
        self._pool = UciPool(start_engines(engines, self._command, self._options, timeout, "stockfish", FROZEN_ENV), self._one)
        self._version = self._pool.engines[0].id_name
        self._sha = self._executable_sha()
        if selfcheck:
            try:
                self.selfcheck()
            except BaseException:
                self._pool.close()
                raise

    def _executable_sha(self) -> Optional[str]:
        """SHA-256 of the engine file (its networks are inside it); None when the command is not a plain file (a test script)."""
        path = shutil.which(self._command[-1]) if len(self._command) == 1 else None
        return file_sha256(path) if path else None

    def _one(self, engine: UciEngine, pos: Position) -> Evaluation:
        # No ucinewgame: with the tables frozen the transposition table is the only state, and Hash does the clearing.
        lines = engine.search(position_command(pos), self._go, fresh=False, before=(RESET,))
        try:
            return build_evaluation(pos.board, lines, self.temperature)
        except IncompleteSearch:
            # Not expected with a depth limit (the search finishes the depth); kept so an odd engine build cannot stop a run.
            # The position keeps the tool's fallback labels; the count is printed at the end of the run.
            with self._lock:
                self.incomplete += 1
            return Evaluation()

    def capabilities(self) -> Set[str]:
        return {"policy", "value"}

    def evaluate(self, batch: List[Position]) -> List[Evaluation]:
        return self.collect(self.submit(batch))

    def submit(self, batch: List[Position]):
        return self._pool.submit(batch)

    def collect(self, handle) -> List[Evaluation]:
        return self._pool.collect(handle)

    def identity(self) -> dict:
        return {"adapter": self.name, "engine": self._version, "engine_sha256": self._sha, "go": self._go,
                "temperature": self.temperature, "options": self._options, "tables": "frozen, Hash reset per position"}

    def timing(self) -> dict:
        return {**self._pool.timing(), "incomplete_positions": self.incomplete}

    def close(self) -> None:
        self._pool.close()

    def selfcheck(self) -> None:
        """Check what the adapter relies on. Raises EngineOutputError on a problem.

        1. Start, Black to move, castling, promotion and a position with history all give a policy and a value.
        2. The engine really is the frozen-tables build: 44 positions of one game are searched in a row on the first
           process, then each on a fresh process after `ucinewgame`, and every move's score and WDL must be the same.
        """
        start = chess.Board()
        after_e4 = chess.Board()
        after_e4.push_san("e4")
        castling = chess.Board("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 1")
        promo = chess.Board("8/P6k/8/8/8/8/6K1/8 w - - 0 1")
        walk = chess.Board()
        boards, moves = [walk.copy(stack=False)], []
        for san in ("e4", "e5", "Nf3", "Nc6", "Bb5"):
            moves.append(walk.push_san(san))
            boards.append(walk.copy(stack=False))
        positions = [Position(b, [b], 0, 0) for b in (start, after_e4, castling, promo)]
        positions.append(Position(boards[-1], boards, 0, 0, moves))
        for ev in self.evaluate(positions):
            if ev.policy is None or ev.wdl is None or abs(sum(ev.policy.values()) - 1.0) > 1e-6:
                raise EngineOutputError("Stockfish selfcheck: missing or invalid policy or value. The engine did "
                                        "not print one line per legal move at a single depth")
        self._check_frozen()

    def _raw(self, engine: UciEngine, board: chess.Board, fresh: bool):
        """Every legal move's (move, wdl, score) from one search, sorted by move."""
        lines = engine.search("position fen " + board.fen(), self._go, fresh=fresh, before=() if fresh else (RESET,))
        block = last_complete_block(lines, len(list(board.legal_moves)))
        if block is None:
            raise EngineOutputError(f"Stockfish selfcheck: no complete block of lines in {board.fen()}")
        return sorted((move, wdl, score) for _, wdl, move, score in block)

    def _check_frozen(self) -> None:
        game = chess.Board()
        boards = []
        for san in SELFCHECK_GAME:
            boards.append(game.copy(stack=False))
            game.push_san(san)
        first = self._pool.engines[0]
        in_a_row = [self._raw(first, b, fresh=False) for b in boards]
        other = UciEngine(self._command, self._options, self._timeout, "stockfish check", env=FROZEN_ENV)
        try:
            for b, got in zip(boards, in_a_row):
                if self._raw(other, b, fresh=True) != got:
                    raise EngineOutputError(
                        "Stockfish selfcheck: this is a stock Stockfish. A position gave a different answer after other "
                        "searches than on a fresh process, so the engine still learns while it searches (or SF_NOLEARN "
                        "is ignored), and a stock build would need 15 ms per position for `ucinewgame`, about 3 weeks "
                        "for the Elite database. The tool needs the frozen-tables build: download it from "
                        f"{FROZEN_BUILDS_URL} (files named stockfish-frozen-*), or build it from an official Stockfish "
                        "with evallabel/stockfish/sf-nolearn.patch (see evallabel/stockfish/README.md), then pass that "
                        f"executable with --engine. Position: {b.fen()}")
        finally:
            other.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """`python -m evallabel.adapters.stockfish PATH`: say whether PATH is a build this adapter accepts. Exit 0 yes, 2 no."""
    import argparse
    import sys
    parser = argparse.ArgumentParser(
        prog="python -m evallabel.adapters.stockfish",
        description="Check that a Stockfish executable is the frozen-tables build the stockfish adapter needs.")
    parser.add_argument("engine", help="path to the Stockfish executable")
    args = parser.parse_args(argv)
    try:
        adapter = StockfishAdapter(engine=args.engine)
    except (EngineOutputError, OSError, ValueError) as exc:
        print(f"REJECTED {args.engine}: {exc}", file=sys.stderr)
        return 2
    try:
        print(f"OK {args.engine}: {adapter.identity()['engine']}, learned tables frozen, "
              f"{len(SELFCHECK_GAME)} positions agree with a fresh process")
    finally:
        adapter.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
