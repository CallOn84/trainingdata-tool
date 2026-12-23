"""Deterministic fake engine for tests. Not part of the command line.

Policy: softmax over a hash of (position, move). Value: material balance squashed to win/draw/loss.
Same inputs always give the same outputs, so shard files can be compared byte for byte.
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Set

import chess

from evallabel.adapters.base import EngineAdapter, Evaluation, Position

_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


class DummyAdapter(EngineAdapter):
    name = "dummy"

    def __init__(self, policy: bool = True, value: bool = True):
        self._policy = policy
        self._value = value

    def capabilities(self) -> Set[str]:
        caps = set()
        if self._policy:
            caps.add("policy")
        if self._value:
            caps.add("value")
        return caps

    def evaluate(self, batch: List[Position]) -> List[Evaluation]:
        return [self._one(p) for p in batch]

    def _one(self, pos: Position) -> Evaluation:
        board = pos.board
        ev = Evaluation()
        if self._policy and not board.is_game_over():
            key = board.fen()
            scores = {}
            for move in board.legal_moves:
                h = hashlib.sha256((key + move.uci()).encode()).digest()
                scores[move] = int.from_bytes(h[:4], "little") / 2**32 * 4.0
            top = max(scores.values())
            exps = {m: math.exp(sc - top) for m, sc in scores.items()}
            total = sum(exps.values())
            ev.policy = {m: e / total for m, e in exps.items()}
        if self._value:
            mine = theirs = 0
            for piece_type, value in _VALUES.items():
                mine += value * len(board.pieces(piece_type, board.turn))
                theirs += value * len(board.pieces(piece_type, not board.turn))
            x = (mine - theirs) / 6.0
            win = 1 / (1 + math.exp(-x)) * 0.8
            loss = 1 / (1 + math.exp(x)) * 0.8
            ev.wdl = (win, 1.0 - win - loss, loss)
        return ev
