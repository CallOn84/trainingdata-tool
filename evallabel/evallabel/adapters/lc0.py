"""lc0 adapter: an lc0 network (your own weights or a Maia-1 net) run through the lc0 binary over UCI.

One position is one search of a single node (`go nodes 1`), so the answer is the network's own policy and value,
with no search on top. Settings are fixed inside this file and are not user options:

* `VerboseMoveStats true`: lc0 prints one `info string` line per legal move with the policy index in parentheses and
  `P:` (percent, two decimals), then a line `info string node` for the root with `WL:` and `D:`.
* `PolicyTemperature 1.0`: lc0's default is 1.359, which flattens the policy; the net's own policy is wanted.
* `Threads 1`: one node needs no search threads; parallelism comes from several processes (`engines`).

Moves are matched by the printed policy index, not by the move text, so castling (king takes rook inside lc0) and
the mirrored board for Black need no special case. The index is checked against `moves.lc0_index`, which assumes the
classic input format (transform 0): a net whose input format canonicalises the board prints other indices, and the
adapter stops with a message instead of writing wrong labels.

Value: `w = (1 - D + WL) / 2`, `l = (1 - D - WL) / 2`, from the root `node` line, side to move's point of view.
Elo is not used.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import chess

from ..manifest import file_sha256
from ..moves import lc0_index
from .base import EngineAdapter, Evaluation, Position
from .uci import EngineOutputError, UciEngine, UciPool, position_command, start_engines

PROFILE_OPTIONS = {"VerboseMoveStats": "true", "PolicyTemperature": "1.0", "Threads": "1"}
GO = "go nodes 1"

_NAME = re.compile(r"^info string (\S+)")
_INDEX = re.compile(r"^info string \S+\s+\(\s*(\d+)\s*\)")
_P = re.compile(r"\(P:\s*([0-9]+(?:\.[0-9]+)?)%\)")
_WL = re.compile(r"\(WL:\s*(-?[0-9]+(?:\.[0-9]+)?)\)")
_D = re.compile(r"\(D:\s*([0-9]+(?:\.[0-9]+)?)\)")


def parse_output(lines: List[str]) -> Tuple[Dict[int, float], Optional[Tuple[float, float]]]:
    """(policy index -> P in percent, (WL, D) of the root or None) from the lines of one search."""
    percent: Dict[int, float] = {}
    root: Optional[Tuple[float, float]] = None
    for line in lines:
        if not line.startswith("info string "):
            continue
        name = _NAME.match(line)
        if name is None:
            continue
        if name.group(1) == "node":
            wl, d = _WL.search(line), _D.search(line)
            if wl and d:
                root = (float(wl.group(1)), float(d.group(1)))
            continue
        idx, p = _INDEX.match(line), _P.search(line)
        if idx and p:
            percent[int(idx.group(1))] = float(p.group(1))
    return percent, root


def _sample(lines: List[str]) -> str:
    shown = [l[:110] for l in lines if l.startswith("info string")][:3]
    return " | ".join(shown) if shown else "(no info string lines at all)"


def build_evaluation(board: chess.Board, lines: List[str]) -> Evaluation:
    percent, root = parse_output(lines)
    by_index: Dict[int, chess.Move] = {}
    for move in board.legal_moves:
        by_index[lc0_index(board, move)] = move
    if not percent:
        if len(by_index) == 1:      # lc0 may skip the search when only one move exists
            (move,) = by_index.values()
            policy = {move: 1.0}
        else:
            raise EngineOutputError(f"lc0 printed no move statistics for {board.fen()}; is VerboseMoveStats available "
                                    f"in this lc0 build, and does the output look like the lines in lc0.py's parser? "
                                    f"First lines: {_sample(lines)}")
    else:
        if set(percent) != set(by_index):
            missing = sorted(set(by_index) - set(percent))
            extra = sorted(set(percent) - set(by_index))
            raise EngineOutputError(
                f"lc0's printed policy indices differ from the legal moves in {board.fen()} "
                f"(missing {missing[:5]}, not legal {extra[:5]}). The adapter assumes a net with the classic input "
                f"format; a net that canonicalises the board prints transformed indices. First lines: {_sample(lines)}")
        total = sum(percent.values())
        if total <= 0.0:
            policy = None
        else:
            policy = {by_index[i]: p / total for i, p in percent.items()}
    wdl = None
    if root is not None:
        wl, d = root
        wdl = ((1.0 - d + wl) / 2.0, d, (1.0 - d - wl) / 2.0)
    return Evaluation(policy=policy, wdl=wdl)


def _one(engine: UciEngine, pos: Position) -> Evaluation:
    return build_evaluation(pos.board, engine.search(position_command(pos), GO))


class Lc0Adapter(EngineAdapter):
    name = "lc0"

    def __init__(self, weights: str, engine: Union[str, Sequence[str]] = "lc0", engines: int = 1, extra_options: Optional[Dict[str, str]] = None,
                 timeout: float = 120.0, selfcheck: bool = True):
        extra = dict(extra_options or {})
        clash = sorted(k for k in extra if k.lower() in {p.lower() for p in PROFILE_OPTIONS})
        if clash:
            raise ValueError(f"{', '.join(clash)} are fixed by the lc0 profile and cannot be set")
        self.weights = weights
        self._sha = file_sha256(weights)
        self._extra = extra
        options = dict(PROFILE_OPTIONS)
        options.update(extra)
        command = [engine] if isinstance(engine, str) else list(engine)   # a list lets the tests start a script
        self._pool = UciPool(start_engines(engines, command + [f"--weights={weights}"], options, timeout, "lc0"), _one)
        self._version = self._pool.engines[0].id_name
        if selfcheck:
            self.selfcheck()

    def capabilities(self) -> Set[str]:
        return {"policy", "value"}

    def evaluate(self, batch: List[Position]) -> List[Evaluation]:
        return self.collect(self.submit(batch))

    def submit(self, batch: List[Position]):
        return self._pool.submit(batch)

    def collect(self, handle) -> List[Evaluation]:
        return self._pool.collect(handle)

    def identity(self) -> dict:
        return {"adapter": self.name, "engine": self._version, "weights_sha256": self._sha, "go": GO,
                "options": {**PROFILE_OPTIONS, **self._extra}}

    def timing(self) -> dict:
        return self._pool.timing()

    def close(self) -> None:
        self._pool.close()

    def selfcheck(self) -> None:
        """Run a few fixed positions and check what the adapter relies on. Raises EngineOutputError on a problem.

        Covers: Black to move, castling, promotions, a position given with history, and that a position gives the
        same answer again after other positions (no tree or cache carried over between searches).
        """
        start = chess.Board()
        after_e4 = chess.Board()
        after_e4.push_san("e4")
        castling = chess.Board("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 1")
        promo = chess.Board("8/P6k/8/8/8/8/6K1/8 w - - 0 1")
        black_castle = chess.Board("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R b KQkq - 0 1")
        walk = chess.Board()
        boards, moves = [walk.copy(stack=False)], []
        for san in ("e4", "e5", "Nf3", "Nc6", "Bb5"):
            move = walk.push_san(san)
            moves.append(move)
            boards.append(walk.copy(stack=False))
        positions = [Position(b, [b], 0, 0) for b in (start, after_e4, castling, promo, black_castle)]
        positions.append(Position(boards[-1], boards, 0, 0, moves))
        first = self.evaluate(positions)
        again = self.evaluate(positions[:1] + positions[2:3] + positions[5:])   # start, castling, history
        for ev, pos in zip(first, positions):
            if ev.policy is None or ev.wdl is None:
                raise EngineOutputError(f"lc0 selfcheck: no policy or value for {pos.board.fen()}")
            if abs(sum(ev.policy.values()) - 1.0) > 1e-6:
                raise EngineOutputError("lc0 selfcheck: policy does not add up to 1")
        for ev, ref in zip(again, [first[0], first[2], first[5]]):
            same = (ev.policy is not None and ref.policy is not None and set(ev.policy) == set(ref.policy)
                    and all(abs(ev.policy[m] - ref.policy[m]) <= 1e-3 for m in ref.policy)
                    and ev.wdl is not None and ref.wdl is not None
                    and all(abs(a - b) <= 1e-3 for a, b in zip(ev.wdl, ref.wdl)))
            if not same:
                raise EngineOutputError("lc0 selfcheck: the same position gave a different answer the second time; "
                                        "the engine is carrying state between searches")
