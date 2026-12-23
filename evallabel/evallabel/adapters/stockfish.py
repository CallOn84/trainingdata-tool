"""Stockfish adapter: per-move values from one shallow MultiPV search, turned into a value and a softmax policy.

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
finishes, so every position gets a full block, and the cost per position is fixed by the position, not by a budget
(a 38-move position takes about 3,000 nodes at depth 1). A deeper search is allowed (`--depth`), and the manifest
records it.

Fixed by this profile: `UCI_ShowWDL true`, `MultiPV 256`. `Threads` and `Hash` are parameters. Elo is not used.
"""

from __future__ import annotations

import math
import threading
from typing import Dict, List, Optional, Sequence, Set, Union

import chess

from .base import EngineAdapter, Evaluation, Position
from .uci import EngineOutputError, UciEngine, UciPool, position_command, start_engines

MULTIPV = 256
SCORE_CLAMP = 10.0   # pawns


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
                 threads: int = 1, hash_mb: int = 16, extra_options: Optional[Dict[str, str]] = None,
                 timeout: float = 300.0, selfcheck: bool = True):
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        extra = dict(extra_options or {})
        fixed = {"uci_showwdl", "multipv", "threads", "hash"}
        clash = sorted(k for k in extra if k.lower() in fixed)
        if clash:
            raise ValueError(f"{', '.join(clash)} are set by their own parameters or fixed by the profile")
        self.depth = depth
        self.temperature = temperature
        self.incomplete = 0
        self._lock = threading.Lock()
        self._options = {"UCI_ShowWDL": "true", "MultiPV": str(MULTIPV), "Threads": str(threads), "Hash": str(hash_mb)}
        self._options.update(extra)
        self._go = f"go depth {depth}"
        command = [engine] if isinstance(engine, str) else list(engine)
        self._pool = UciPool(start_engines(engines, command, self._options, timeout, "stockfish"), self._one)
        self._version = self._pool.engines[0].id_name
        if selfcheck:
            self.selfcheck()

    def _one(self, engine: UciEngine, pos: Position) -> Evaluation:
        lines = engine.search(position_command(pos), self._go)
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
        return {"adapter": self.name, "engine": self._version, "go": self._go, "temperature": self.temperature,
                "options": self._options}

    def timing(self) -> dict:
        return {**self._pool.timing(), "incomplete_positions": self.incomplete}

    def close(self) -> None:
        self._pool.close()

    def selfcheck(self) -> None:
        """A few fixed positions (start, Black to move, castling, promotions, one with history). Raises on a problem."""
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
