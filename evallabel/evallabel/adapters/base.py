"""Engine adapter interface. An adapter answers questions about positions and nothing else."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import chess

WDL = Tuple[float, float, float]


@dataclass
class Position:
    board: chess.Board                 # the position to evaluate
    history: Sequence[chess.Board]     # up to 8 boards, oldest first, last one is `board`
    self_elo: int                      # rating of the side to move
    oppo_elo: int                      # rating of the other side
    # The moves that lead from history[0] to `board` (len(history) - 1 of them) when the caller knows them.
    # Engines that take a move list (UCI) use it to see the same history; empty means "board only".
    moves: Sequence[chess.Move] = ()


@dataclass
class Evaluation:
    policy: Optional[Dict[chess.Move, float]] = None  # exactly the legal moves -> probability
    wdl: Optional[WDL] = None                  # (win, draw, loss), side to move's point of view


class EngineAdapter:
    name = "base"

    def capabilities(self) -> Set[str]:
        """Subset of {"policy", "value"}."""
        raise NotImplementedError

    def evaluate(self, batch: List[Position]) -> List[Evaluation]:
        raise NotImplementedError

    # Optional split of evaluate() into "start the work" and "wait for the result", so the driver can prepare
    # the next batch while the engine is busy. submit() must not wait for the result; collect() returns the
    # evaluations for the batch that was submitted. The default does everything inside submit(), which is
    # correct for any adapter and simply gives no overlap.
    def submit(self, batch: List[Position]):
        return self.evaluate(batch)

    def collect(self, handle) -> List[Evaluation]:
        return handle

    def identity(self) -> dict:
        """What the labels depend on besides the settings (the model file, say). Recorded in the run manifest;
        a folder is reused only when it matches."""
        return {"adapter": self.name}

    def timing(self) -> dict:
        """Optional breakdown of where evaluate() spends its time, printed at the end of a run."""
        return {}

    def close(self) -> None:
        pass
