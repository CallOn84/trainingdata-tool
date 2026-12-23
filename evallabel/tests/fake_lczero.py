"""A stand-in for lczero.backends: the same calls the lc0 bindings adapter makes, answered from a hash of the position.

Records every `evaluate` call's batch size so a test can check that the adapter always sends the same size, and every
GameState's arguments so a test can check the history it was given."""

import hashlib
import math

import chess

from evallabel.moves import lc0_index


def logits_for(fen, indices):
    return [(int(hashlib.sha1(f"{fen}|{i}".encode()).hexdigest()[:6], 16) % 4000) / 1000.0 - 2.0 for i in indices]


class FakeBackends:
    """Used as `module=` of Lc0BindingsAdapter."""

    def __init__(self, index_shift=0, api="v0.32"):
        self.api = api                          # v0.32: evaluate(*inputs), p_softmax(*indices); v0.33: both take a list
        self.index_shift = index_shift          # a nonzero shift imitates a net with a canonicalising input format
        self.batches = []
        self.states = []
        self.backend_args = None
        outer = self

        class Weights:
            def __init__(self, path):
                self.path = path

        class Output:
            def __init__(self, fen, q, d):
                self.fen, self._q, self._d = fen, q, d

            def q(self):
                return self._q

            def d(self):
                return self._d

            def p_softmax(self, *args):
                if outer.api == "v0.33":
                    if len(args) != 1 or not isinstance(args[0], list):
                        raise TypeError("p_softmax(): incompatible function arguments")
                    indices = args[0]
                else:
                    if not all(isinstance(i, int) for i in args):
                        raise TypeError("p_softmax(): incompatible function arguments")
                    indices = args
                logits = logits_for(self.fen, [i - outer.index_shift for i in indices])
                top = max(logits)
                weights = [math.exp(x - top) for x in logits]
                total = sum(weights)
                return [w / total for w in weights]

        class Input:
            def __init__(self, state):
                self.state = state

        class GameState:
            def __init__(self, fen, moves):
                outer.states.append((fen, list(moves)))
                self.board = chess.Board(fen)
                for m in moves:
                    self.board.push_uci(m)

            def policy_indices(self):
                return [lc0_index(self.board, m) + outer.index_shift for m in self.board.legal_moves]

            def as_input(self, backend):
                return Input(self)

        class Backend:
            def __init__(self, weights=None, backend=None, options=None):
                outer.backend_args = (weights, backend, options)

            def evaluate(self, *args):
                if outer.api == "v0.33":
                    if len(args) != 1 or not isinstance(args[0], list):
                        raise TypeError("evaluate(): incompatible function arguments")
                    inputs = args[0]
                else:
                    inputs = args
                if not all(isinstance(i, Input) for i in inputs):
                    raise SystemError("a list reached the v0.32 bindings, which crash on it")
                outer.batches.append(len(inputs))
                result = []
                for inp in inputs:
                    fen = inp.state.board.fen()
                    h = int(hashlib.sha1(fen.encode()).hexdigest()[:4], 16)
                    q = (h % 1800) / 1000.0 - 0.9
                    d = ((h // 7) % 600) / 1000.0
                    result.append(Output(fen, q, d))
                return result

        if api == "v0.33":      # pybind11 puts the signature in the docstring; the v0.32 bindings have none
            Backend.evaluate.__doc__ = "evaluate(self: Backend, inputs: collections.abc.Sequence[Input]) -> list[Output]"
            Output.p_softmax.__doc__ = "p_softmax(self: Output, samples: collections.abc.Sequence[int]) -> list[float]"
        self.Weights, self.Backend, self.GameState = Weights, Backend, GameState
