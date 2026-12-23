"""lc0 adapter through lc0's Python bindings (`lczero.backends`): the network's own policy and value, in batches.

The same labels as the `lc0` adapter (one node, no search: the net's policy and value), without the UCI round trips.
The `lc0` adapter measured at most 407 positions per second on an RTX 3070 with 8 processes; this one hands the GPU
256 positions at a time.

The bindings are not part of the lc0 releases. Build lc0 with `-Dpython_bindings=true` (meson) and put the
resulting `lczero/` folder, which holds `backends.*.so` (or `.pyd`) and an empty `__init__.py`, on `PYTHONPATH`.

Profile (fixed in this file):

* Backend `cuda-fp16` by default (`--backend` changes it; `cuda` is float32). Backend options
  `policy_head=vanilla,value_head=winner,max_batch=256`, the same heads the lc0 adapter reads through `lc0.config`.
* Policy: softmax over the legal moves' logits at temperature 1 (`Output.p_softmax`), as lc0's `PolicyTemperature 1.0`.
* Value: `Output.q()` and `Output.d()` from the raw network output, `w = (1 - d + q) / 2`, `l = (1 - d - q) / 2`.
  lc0 over UCI prints a root value that it has adjusted slightly (root rms difference 0.0017); this is the
  network's value as it is.
* History: `GameState(oldest board, moves)`, the same history the lc0 adapter sends with `position fen ... moves ...`.
* Elo is not used.

Repeatability: float16 results depend a little on the batch size (policy rms 0.00025 between batch 1 and 256, the
top move changed in 6 of 3,468 positions), so every call to the network has exactly 256 positions: a shorter batch is
padded with copies of its last position and the padding is dropped. The label of a position then does not depend on
the driver's `--batch-size`, on its `--chunk-games`, or on where a resumed run starts. float32 (`--backend cuda`) is
exactly batch independent.

Moves are matched through the policy index (`moves.lc0_index`), the same classic-input assumption the lc0 adapter has;
a net whose input format canonicalises the board gives other indices and the adapter stops with a message.

`Weights.blocks()` and `Weights.filters()` are never called: on a net with an attention body they crash the process.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Set

import chess

from ..manifest import file_sha256
from ..moves import lc0_index
from .base import EngineAdapter, Evaluation, Position
from .uci import EngineOutputError, position_parts

BATCH = 256
BACKEND_OPTIONS = f"policy_head=vanilla,value_head=winner,max_batch={BATCH}"


def _import_backends():
    try:
        import lczero.backends as backends
    except ImportError as exc:
        raise EngineOutputError(
            "cannot import lczero.backends (lc0's Python bindings). Build lc0 with `-Dpython_bindings=true` and put the "
            "folder that holds lczero/backends.*.so on PYTHONPATH (and its CUDA libraries on LD_LIBRARY_PATH). "
            f"Import error: {exc}") from exc
    return backends


def wdl_from_q_d(q: float, d: float):
    """(win, draw, loss) from lc0's q (win minus loss) and d (draw), clamped so no probability is negative."""
    d = min(max(d, 0.0), 1.0)
    w, l = max(0.0, (1.0 - d + q) / 2.0), max(0.0, (1.0 - d - q) / 2.0)
    total = w + d + l
    return (w / total, d / total, l / total) if total > 0 else (0.0, 1.0, 0.0)


class Lc0BindingsAdapter(EngineAdapter):
    name = "lc0-bindings"

    def __init__(self, weights: str, backend: str = "cuda-fp16", module=None, selfcheck: bool = True):
        self.weights_path = weights
        self.backend_name = backend
        self._sha = file_sha256(weights)
        self._lcb = module if module is not None else _import_backends()
        self._weights = self._lcb.Weights(weights)
        try:
            self._backend = self._lcb.Backend(weights=self._weights, backend=backend, options=BACKEND_OPTIONS)
        except Exception as exc:
            raise EngineOutputError(f"lc0 could not start backend {backend!r} with options {BACKEND_OPTIONS!r}: {exc}") from exc
        self._prep_s = self._net_s = self._out_s = 0.0
        self._positions = self._calls = 0
        if selfcheck:
            self.selfcheck()

    def capabilities(self) -> Set[str]:
        return {"policy", "value"}

    def evaluate(self, batch: List[Position]) -> List[Evaluation]:
        out: List[Evaluation] = []
        for lo in range(0, len(batch), BATCH):
            out.extend(self._run(batch[lo:lo + BATCH]))
        return out

    def _run(self, part: List[Position]) -> List[Evaluation]:
        lcb, backend = self._lcb, self._backend
        t0 = time.perf_counter()
        states = []
        for pos in part:
            fen, moves = position_parts(pos)
            states.append(lcb.GameState(fen, moves))
        inputs = [s.as_input(backend) for s in states]
        inputs += [inputs[-1]] * (BATCH - len(inputs))     # padding: same batch size for every call
        t1 = time.perf_counter()
        outputs = backend.evaluate(*inputs)
        t2 = time.perf_counter()
        result = [self._one(pos, state, outputs[i]) for i, (pos, state) in enumerate(zip(part, states))]
        t3 = time.perf_counter()
        self._prep_s += t1 - t0
        self._net_s += t2 - t1
        self._out_s += t3 - t2
        self._positions += len(part)
        self._calls += 1
        return result

    def _one(self, pos: Position, state, output) -> Evaluation:
        board = pos.board
        indices = list(state.policy_indices())
        by_index: Dict[int, chess.Move] = {lc0_index(board, m): m for m in board.legal_moves}
        if len(indices) != len(by_index) or set(indices) != set(by_index):
            raise EngineOutputError(
                f"lc0's policy indices differ from the legal moves in {board.fen()} (lc0 has {len(indices)}, "
                f"python-chess {len(by_index)}). The adapter assumes a net with the classic input format; a net that "
                f"canonicalises the board gives other indices.")
        probs = output.p_softmax(*indices)
        total = sum(probs)
        policy: Optional[Dict[chess.Move, float]] = None
        if total > 0.0:
            policy = {by_index[i]: p / total for i, p in zip(indices, probs)}
        return Evaluation(policy=policy, wdl=wdl_from_q_d(output.q(), output.d()))

    def identity(self) -> dict:
        return {"adapter": self.name, "weights_sha256": self._sha, "backend": self.backend_name,
                "options": BACKEND_OPTIONS, "batch": BATCH, "lczero": getattr(self._lcb, "__version__", None)}

    def timing(self) -> dict:
        return {"positions": self._positions, "calls": self._calls, "prepare_s": self._prep_s,
                "network_s": self._net_s, "read_output_s": self._out_s}

    def close(self) -> None:
        self._backend = None
        self._weights = None

    def selfcheck(self) -> None:
        """Run a few fixed positions and check what the adapter relies on. Raises EngineOutputError on a problem.

        Covers: Black to move, castling, promotions, a position given with history (a wrong index would stop the run
        here), a valid policy and value for each, and that a position gives the same answer in another batch with
        other neighbours.
        """
        start = chess.Board()
        after_e4 = chess.Board()
        after_e4.push_san("e4")
        castling = chess.Board("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 1")
        black_castle = chess.Board("r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R b KQkq - 0 1")
        promo = chess.Board("8/P6k/8/8/8/8/6K1/8 w - - 0 1")
        walk = chess.Board()
        boards, moves = [walk.copy(stack=False)], []
        for san in ("e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O"):   # ends in a castling move
            moves.append(walk.push_san(san))
            boards.append(walk.copy(stack=False))
        positions = [Position(b, [b], 0, 0) for b in (start, after_e4, castling, promo, black_castle)]
        positions.append(Position(boards[-1], boards[-8:], 0, 0, moves[-7:]))
        first = self.evaluate(positions)
        again = self.evaluate(positions[::-1])[::-1]
        for ev, pos in zip(first, positions):
            if ev.policy is None or ev.wdl is None:
                raise EngineOutputError(f"lc0 bindings selfcheck: no policy or value for {pos.board.fen()}")
            if abs(sum(ev.policy.values()) - 1.0) > 1e-6 or abs(sum(ev.wdl) - 1.0) > 1e-6:
                raise EngineOutputError("lc0 bindings selfcheck: policy or value does not add up to 1")
        for ev, ref in zip(again, first):
            same = (set(ev.policy) == set(ref.policy)
                    and all(abs(ev.policy[m] - ref.policy[m]) <= 1e-3 for m in ref.policy)
                    and all(abs(a - b) <= 1e-3 for a, b in zip(ev.wdl, ref.wdl)))
            if not same:
                raise EngineOutputError("lc0 bindings selfcheck: the same position gave a different answer in another "
                                        "batch order")
        self._positions = self._calls = 0
        self._prep_s = self._net_s = self._out_s = 0.0
