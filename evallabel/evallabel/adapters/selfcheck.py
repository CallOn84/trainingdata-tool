"""Positions the adapters run at start-up to check what they rely on: Black to move, castling, promotion, and a position given with history."""

from __future__ import annotations

from typing import Iterable, List, Optional

import chess

from .base import Position

CASTLING_FEN = "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 0 1"
BLACK_CASTLING_FEN = CASTLING_FEN.replace(" w KQkq", " b KQkq")
PROMOTION_FEN = "8/P6k/8/8/8/8/6K1/8 w - - 0 1"


def without_history(board: chess.Board) -> Position:
    """The board as a position that carries no earlier moves."""
    return Position(board, [board], 0, 0)


def basic_positions() -> List[Position]:
    """The start position, the position after 1.e4 (Black to move), a castling position and a promotion position."""
    after_e4 = chess.Board()
    after_e4.push_san("e4")
    return [without_history(b) for b in (chess.Board(), after_e4, chess.Board(CASTLING_FEN), chess.Board(PROMOTION_FEN))]


def played_position(sans: Iterable[str], history_plies: Optional[int] = None) -> Position:
    """The position after playing `sans` from the start, with the board history and moves that led to it.

    `history_plies` keeps only the last that many plies (default: all of them)."""
    walk = chess.Board()
    boards, moves = [walk.copy(stack=False)], []
    for san in sans:
        moves.append(walk.push_san(san))
        boards.append(walk.copy(stack=False))
    if history_plies is not None:
        boards, moves = boards[-(history_plies + 1):], moves[-history_plies:]
    return Position(boards[-1], boards, 0, 0, moves)
