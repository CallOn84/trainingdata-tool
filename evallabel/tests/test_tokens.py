"""board_tokens against a direct copy of maia3.dataset.tokenize_board (written with numpy instead of torch)."""

import random

import chess
import numpy as np

from evallabel.tokens import board_tokens

PIECE_MAP = {chess.PAWN: 1, chess.KNIGHT: 2, chess.BISHOP: 3, chess.ROOK: 4, chess.QUEEN: 5, chess.KING: 6}


def official(board: chess.Board) -> np.ndarray:
    tokens = np.zeros((64, 12), dtype=np.float32)
    if board.turn == chess.BLACK:
        board = board.mirror()
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            mapped = PIECE_MAP[piece.piece_type]
            token = mapped + (6 if piece.color == chess.BLACK else 0)
            tokens[square][token - 1] = 1
    return tokens


def random_positions(games: int, seed: int):
    rng = random.Random(seed)
    for _ in range(games):
        board = chess.Board()
        yield board.copy()
        for _ in range(rng.randint(1, 160)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
            yield board.copy()


def test_matches_official_on_random_games():
    count = 0
    for board in random_positions(250, seed=7):
        got = board_tokens(board)
        assert got.shape == (64, 12) and got.dtype == np.uint8
        assert np.array_equal(got.astype(np.float32), official(board)), board.fen()
        count += 1
    assert count > 10000


def test_special_positions():
    fens = [
        chess.STARTING_FEN,
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",   # Black to move
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",                              # en passant square
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",                           # castling rights
        "QQQQkQQQ/QQQQQQQQ/8/8/8/8/qqqqqqqq/qqqqKqqq b - - 0 1",           # many pieces, full 64-bit masks
        "8/8/8/8/8/8/8/k6K b - - 0 1",
        "7k/P7/8/8/8/8/8/K7 w - - 0 1",                                   # promotion next
    ]
    for fen in fens:
        board = chess.Board(fen)
        assert np.array_equal(board_tokens(board).astype(np.float32), official(board)), fen


def test_top_bit_squares():
    """Squares 56 to 63 sit in the highest bits of each mask (a Python int above 2**63)."""
    board = chess.Board("k6K/8/8/8/8/8/8/8 w - - 0 1")
    got = board_tokens(board)
    assert got[63, 5] == 1 and got[56, 11] == 1 and got.sum() == 2
