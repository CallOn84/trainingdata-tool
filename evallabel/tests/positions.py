"""Positions from random games, shared by the adapter tests."""

import random

import chess

from evallabel.adapters.base import Position


def random_positions(n, seed=3, with_moves=True):
    """Positions from random games: both colours, castling, promotions and en passant turn up."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        board = chess.Board()
        boards, moves = [board.copy(stack=False)], []
        for _ in range(rng.randint(10, 160)):
            legal = list(board.legal_moves)
            if not legal:
                break
            # prefer castling and promotions when available so the mapping gets exercised
            special = [m for m in legal if board.is_castling(m) or m.promotion]
            move = rng.choice(special) if special and rng.random() < 0.7 else rng.choice(legal)
            history = boards[-8:]
            out.append(Position(board.copy(stack=False), list(history), 0, 0, list(moves[-(len(history) - 1):]) if len(history) > 1 and with_moves else ()))
            board.push(move)
            moves.append(move)
            boards.append(board.copy(stack=False))
            if len(out) >= n:
                break
    return out
