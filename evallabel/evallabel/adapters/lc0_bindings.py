"""lc0 adapter through lc0's Python bindings (`lczero.backends`): the network's own policy and value, in batches.

One node per position, no search: the net's policy and value, with 256 positions handed to the GPU per call. (An earlier
adapter ran the lc0 executable over UCI, one round trip per position, and reached at most 407 positions per second on an
RTX 3070 with 8 processes; it was removed.)

The bindings are not part of the lc0 releases. The `lc0-bindings` GitHub workflow of this repository builds them from the
official lc0 tag for Linux and Windows and publishes a `lczero/` folder (compiled module, empty `__init__.py`) to put on
`PYTHONPATH`. To build them yourself, build lc0 with `-Dpython_bindings=true` (meson; newer lc0 also needs `pip install
pybind11`).

lc0 changed the bindings between v0.32 (`Backend.evaluate(*inputs)`, `Output.p_softmax(*indices)`) and v0.33 (both take a
list). `_call` accepts either.

Profile (fixed in this file):

* Backend `cuda-fp16` by default (`--backend` changes it; `cuda` is float32). Backend options
  `policy_head=vanilla,value_head=winner,max_batch=256`, the heads of an ordinary lc0 net.
* Policy: softmax over the legal moves' logits at temperature 1 (`Output.p_softmax`), as lc0's `PolicyTemperature 1.0`.
* Value: `Output.q()` and `Output.d()` from the raw network output, `w = (1 - d + q) / 2`, `l = (1 - d - q) / 2`.
  lc0 over UCI printed a root value adjusted slightly (root rms difference 0.0017); this is the network's value as it is.
* History: `GameState(oldest board, moves)`, the history a UCI engine would get as `position fen ... moves ...`.
* Elo is not used.

Repeatability: float16 results depend a little on the batch size (policy rms 0.00025 between batch 1 and 256, the
top move changed in 6 of 3,468 positions), so every call to the network has exactly 256 positions: a shorter batch is
padded with copies of its last position and the padding is dropped. The label of a position then does not depend on
the driver's `--batch-size`, on its `--chunk-games`, or on where a resumed run starts. float32 (`--backend cuda`) is
exactly batch independent.

Moves are matched through the policy index (`moves.lc0_index`), which assumes the classic input format;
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
from .selfcheck import BLACK_CASTLING_FEN, basic_positions, played_position, without_history
from .uci import EngineOutputError, position_parts

BATCH = 256
BACKEND_OPTIONS = f"policy_head=vanilla,value_head=winner,max_batch={BATCH}"


def _import_backends():
    try:
        import lczero.backends as backends
    except ImportError as exc:
        raise EngineOutputError(
            "cannot import lczero.backends (lc0's Python bindings). Download the lc0-bindings release for your system from "
            "the releases page of this repository (or build lc0 with `-Dpython_bindings=true`) and put the folder that "
            "CONTAINS lczero/ on PYTHONPATH. On Linux the CUDA libraries must be on LD_LIBRARY_PATH. "
            f"Import error: {exc}") from exc
    return backends


def wdl_from_q_d(q: float, d: float):
    """(win, draw, loss) from lc0's q (win minus loss) and d (draw), clamped so no probability is negative."""
    d = min(max(d, 0.0), 1.0)
    win, loss = max(0.0, (1.0 - d + q) / 2.0), max(0.0, (1.0 - d - q) / 2.0)
    total = win + d + loss
    return (win / total, d / total, loss / total) if total > 0 else (0.0, 1.0, 0.0)


class Lc0BindingsAdapter(EngineAdapter):
    name = "lc0-bindings"

    def __init__(self, weights: str, backend: str = "cuda-fp16", module=None, selfcheck: bool = True):
        self.backend_name = backend
        self._weights_sha256 = file_sha256(weights)
        self._lczero = module if module is not None else _import_backends()
        self._weights = self._lczero.Weights(weights)
        try:
            self._backend = self._lczero.Backend(weights=self._weights, backend=backend, options=BACKEND_OPTIONS)
        except Exception as exc:
            raise EngineOutputError(f"lc0 could not start backend {backend!r} with options {BACKEND_OPTIONS!r}: {exc}") from exc
        self._sequence_api = {}
        self._reset_timing()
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
        lczero, backend = self._lczero, self._backend
        t0 = time.perf_counter()
        states = []
        for pos in part:
            fen, moves = position_parts(pos)
            states.append(lczero.GameState(fen, moves))
        inputs = [s.as_input(backend) for s in states]
        inputs += [inputs[-1]] * (BATCH - len(inputs))     # padding: same batch size for every call
        t1 = time.perf_counter()
        outputs = self._call("evaluate", backend.evaluate, inputs)
        t2 = time.perf_counter()
        result = [self._one(pos, state, outputs[i]) for i, (pos, state) in enumerate(zip(part, states))]
        t3 = time.perf_counter()
        self._prepare_s += t1 - t0
        self._network_s += t2 - t1
        self._read_output_s += t3 - t2
        self._positions += len(part)
        self._calls += 1
        return result

    def _call(self, name: str, function, items):
        """Call an lc0 binding that takes a list of things. lc0 v0.33 (pybind11) takes the list itself; v0.32 takes the
        things as separate arguments and has no docstring. The signature in the docstring says which this build wants.
        A list is never tried on a build without that signature: the v0.32 bindings do not check their arguments and
        can crash the process."""
        mode = self._sequence_api.get(name)
        if mode is None:
            doc = getattr(function, "__doc__", None) or ""
            mode = self._sequence_api[name] = any(t in doc for t in ("Sequence[", "list[", "List["))
        return function(items) if mode else function(*items)

    def _one(self, pos: Position, state, output) -> Evaluation:
        board = pos.board
        indices = list(state.policy_indices())
        by_index: Dict[int, chess.Move] = {lc0_index(board, m): m for m in board.legal_moves}
        if len(indices) != len(by_index) or set(indices) != set(by_index):
            raise EngineOutputError(
                f"lc0's policy indices differ from the legal moves in {board.fen()} (lc0 has {len(indices)}, "
                f"python-chess {len(by_index)}). The adapter assumes a net with the classic input format; a net that "
                f"canonicalises the board gives other indices.")
        probs = self._call("p_softmax", output.p_softmax, indices)
        total = sum(probs)
        policy: Optional[Dict[chess.Move, float]] = None
        if total > 0.0:
            policy = {by_index[index]: prob / total for index, prob in zip(indices, probs)}
        return Evaluation(policy=policy, wdl=wdl_from_q_d(output.q(), output.d()))

    def identity(self) -> dict:
        return {"adapter": self.name, "weights_sha256": self._weights_sha256, "backend": self.backend_name,
                "options": BACKEND_OPTIONS, "batch": BATCH, "lczero": getattr(self._lczero, "__version__", None)}

    def _reset_timing(self) -> None:
        self._prepare_s = self._network_s = self._read_output_s = 0.0
        self._positions = self._calls = 0

    def timing(self) -> dict:
        return {"positions": self._positions, "calls": self._calls, "prepare_s": self._prepare_s,
                "network_s": self._network_s, "read_output_s": self._read_output_s}

    def close(self) -> None:
        self._backend = None
        self._weights = None

    def selfcheck(self) -> None:
        """Run a few fixed positions and check what the adapter relies on. Raises EngineOutputError on a problem.

        Covers: Black to move, castling, promotions, a position given with history (a wrong index would stop the run
        here), a valid policy and value for each, and that a position gives the same answer in another batch with
        other neighbours.
        """
        positions = basic_positions()
        positions.append(without_history(chess.Board(BLACK_CASTLING_FEN)))
        # ends in a castling move; the last 7 plies are given as history
        positions.append(played_position("e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O".split(), history_plies=7))
        first = self.evaluate(positions)
        again = self.evaluate(positions[::-1])[::-1]
        for evaluation, pos in zip(first, positions):
            if evaluation.policy is None or evaluation.wdl is None:
                raise EngineOutputError(f"lc0 bindings selfcheck: no policy or value for {pos.board.fen()}")
            if abs(sum(evaluation.policy.values()) - 1.0) > 1e-6 or abs(sum(evaluation.wdl) - 1.0) > 1e-6:
                raise EngineOutputError("lc0 bindings selfcheck: policy or value does not add up to 1")
        for evaluation, reference in zip(again, first):
            same = (set(evaluation.policy) == set(reference.policy)
                    and all(abs(evaluation.policy[m] - reference.policy[m]) <= 1e-3 for m in reference.policy)
                    and all(abs(a - b) <= 1e-3 for a, b in zip(evaluation.wdl, reference.wdl)))
            if not same:
                raise EngineOutputError("lc0 bindings selfcheck: the same position gave a different answer in another "
                                        "batch order")
        self._reset_timing()
