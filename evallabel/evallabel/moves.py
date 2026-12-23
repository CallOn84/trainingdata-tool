"""Move mapping from python-chess moves to lc0 policy indices (classic input, transform 0).

Rules, all read from lc0 v0.32.1 (src/chess/types.h, src/chess/board.cc, src/neural/encoder.cc):

* lc0 always stores a position from the side to move's point of view, so for Black
  every square is flipped vertically (rank r becomes 9 - r, files stay).
* Castling is stored as "king takes rook": e1h1 (kingside) or e1a1 (queenside).
  It is never e1g1 or e1c1.
* Promotions: queen, rook and bishop keep their suffix (a7a8q, a7a8r, a7a8b).
  A knight promotion has no suffix (a7a8), because the knight has piece index 0.
* En passant and every other move use plain from/to squares.
"""

from __future__ import annotations


import chess

from .lc0_policy_index import POLICY_INDEX

LC0_INDEX = {m: i for i, m in enumerate(POLICY_INDEX)}
if len(LC0_INDEX) != 1858:
    raise RuntimeError("policy index must hold 1858 distinct moves")

def _build_fast_table():
    promo_of = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP}
    table = {}
    for i, text in enumerate(POLICY_INDEX):
        frm = chess.parse_square(text[:2])
        to = chess.parse_square(text[2:4])
        promo = promo_of[text[4]] if len(text) == 5 else 0
        table[(promo * 64 + frm) * 64 + to] = i
    return table


_FAST = _build_fast_table()  # key (promotion piece or 0, mover-frame from, mover-frame to) -> lc0 index

_FNV_OFFSET = 0xCBF29CE484222325
_FNV_PRIME = 0x100000001B3
_MASK64 = 0xFFFFFFFFFFFFFFFF


def lc0_move_string(board: chess.Board, move: chess.Move) -> str:
    """Policy-table string for `move`, played on `board` (the position before the move)."""
    if board.chess960:
        raise NotImplementedError("Chess960 is not supported")
    if board.is_castling(move):
        return "e1h1" if board.is_kingside_castling(move) else "e1a1"
    frm, to = move.from_square, move.to_square
    if board.turn == chess.BLACK:
        frm, to = chess.square_mirror(frm), chess.square_mirror(to)
    text = chess.square_name(frm) + chess.square_name(to)
    if move.promotion and move.promotion != chess.KNIGHT:
        text += chess.piece_symbol(move.promotion)
    return text


def lc0_index(board: chess.Board, move: chess.Move) -> int:
    """Same result as LC0_INDEX[lc0_move_string(board, move)], without building strings."""
    frm, to = move.from_square, move.to_square
    promo = move.promotion
    if promo is None or promo == chess.KNIGHT:
        promo = 0
    flip = 56 if board.turn == chess.BLACK else 0
    if board.kings & chess.BB_SQUARES[frm] and abs((frm & 7) - (to & 7)) == 2:
        # castling: king takes rook, mover frame, rook on the a or h file
        return _FAST[(4 * 64) + (7 if (to & 7) > (frm & 7) else 0)]
    return _FAST[(promo * 64 + (frm ^ flip)) * 64 + (to ^ flip)]


_MAIA_PROMO = {chess.QUEEN: 0, chess.ROOK: 1, chess.BISHOP: 2, chess.KNIGHT: 3}


def maia_vocab_index(white_to_move: bool, move: chess.Move) -> int:
    """Index of `move` in the Maia-3 move vocabulary (4352 entries, mover frame).

    Layout from maia3/utils.py get_all_possible_moves(): 4096 from-to pairs in square order
    (from * 64 + to), then 256 promotions at 4096 + (from_file * 8 + to_file) * 4 + piece,
    with piece order q, r, b, n. Black's squares are mirrored vertically first.
    """
    frm, to = move.from_square, move.to_square
    if not white_to_move:
        frm ^= 56
        to ^= 56
    if move.promotion:
        return 4096 + ((frm & 7) * 8 + (to & 7)) * 4 + _MAIA_PROMO[move.promotion]
    return frm * 64 + to


def fnv1a64(indices) -> int:
    """FNV-1a 64 over the played-move indices as little-endian u16, in game order."""
    h = _FNV_OFFSET
    for idx in indices:
        for byte in (idx & 0xFF, (idx >> 8) & 0xFF):
            h = ((h ^ byte) * _FNV_PRIME) & _MASK64
    return h
