"""Independent Python model of lc0 v0.32.1's MoveToNNIndex (transform 0), written from the C++ source.

Sources: src/chess/types.h (Move, PieceType: knight 0, queen 1, rook 2, bishop 3),
src/chess/board.cc (castling is WhiteCastling(king_file, rook_file), i.e. king takes rook),
src/neural/encoder.cc (kPackedIdxToNNIdx, MoveAsPackedInt, MoveToNNIndex).
"""
import chess
from evallabel.lc0_policy_index import POLICY_INDEX

PIECE_IDX = {"n": 0, "q": 1, "r": 2, "b": 3}


def _sq(name):
    return (ord(name[0]) - 97) + 8 * (int(name[1]) - 1)


# kPackedIdxToNNIdx from kMoveStrs
PACKED = {}
for i, s in enumerate(POLICY_INDEX):
    promo = PIECE_IDX[s[4]] if len(s) == 5 else 0
    PACKED[promo * 64 * 64 + _sq(s[:2]) * 64 + _sq(s[2:4])] = i


def lc0_move_to_nn_index(board: chess.Board, move: chess.Move) -> int:
    frm, to = move.from_square, move.to_square
    if board.is_castling(move):
        to = chess.square(7 if board.is_kingside_castling(move) else 0, chess.square_rank(frm))
    if board.turn == chess.BLACK:
        frm, to = chess.square_mirror(frm), chess.square_mirror(to)
    packed = frm * 64 + to
    if move.promotion and move.promotion != chess.KNIGHT:  # knight promotion keeps promotion bits 0
        letter = chess.piece_symbol(move.promotion)
        packed += PIECE_IDX[letter] * 64 * 64
    return PACKED[packed]
