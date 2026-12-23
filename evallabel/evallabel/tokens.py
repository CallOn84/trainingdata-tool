"""Board tokens for Maia-3 without the per-square Python loop.

`maia3.dataset.tokenize_board` calls `board.piece_at` for all 64 squares, about 100 to 150 microseconds per board.
This builds the same (64, 12) array from the piece bitboards in about a tenth of that:

    column 0 to 5   pawn, knight, bishop, rook, queen, king of the side to move
    column 6 to 11  the same pieces of the other side
    row             square, a1 = 0, counted from the side to move's point of view

When Black is to move the official code mirrors the board (vertical flip and colours swapped), so Black's pieces
land in columns 0 to 5 and square s holds what square s ^ 56 holds on the real board. The adapter compares the
result with the official function on real positions before the first batch, and `--slow-tokens` switches back.
"""

from __future__ import annotations

import chess
import numpy as np

_FLIP = np.arange(64) ^ 56


def board_tokens(board: chess.Board) -> np.ndarray:
    """(64, 12) uint8 array, 1 where a piece stands. Same values as tokenize_board(board)."""
    white = board.turn == chess.WHITE
    mine = board.occupied_co[chess.WHITE if white else chess.BLACK]
    theirs = board.occupied_co[chess.BLACK if white else chess.WHITE]
    kinds = (board.pawns, board.knights, board.bishops, board.rooks, board.queens, board.kings)
    masks = np.array([k & mine for k in kinds] + [k & theirs for k in kinds], dtype="<u8")
    bits = np.unpackbits(masks.view(np.uint8).reshape(12, 8), axis=1, bitorder="little")   # (12, 64), a1 first
    if not white:
        bits = bits[:, _FLIP]
    return np.ascontiguousarray(bits.T)
