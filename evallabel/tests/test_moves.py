import random

import chess

from evallabel.moves import fnv1a64, lc0_index, lc0_move_string
from tests.lc0_model import lc0_move_to_nn_index
from tests.maia_vocab import get_all_possible_moves, mirror_move


def random_positions(games=300, max_plies=120, seed=1):
    rng = random.Random(seed)
    for _ in range(games):
        board = chess.Board()
        for _ in range(max_plies):
            moves = list(board.legal_moves)
            if not moves:
                break
            yield board
            board = board.copy()
            board.push(rng.choice(moves))


def test_fixed_cases():
    b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    assert lc0_move_string(b, chess.Move.from_uci("e1g1")) == "e1h1"
    assert lc0_move_string(b, chess.Move.from_uci("e1c1")) == "e1a1"
    b.turn = chess.BLACK
    assert lc0_move_string(b, chess.Move.from_uci("e8g8")) == "e1h1"
    assert lc0_move_string(b, chess.Move.from_uci("e8c8")) == "e1a1"
    p = chess.Board("8/P7/8/8/8/8/8/k6K w - - 0 1")
    assert lc0_move_string(p, chess.Move.from_uci("a7a8q")) == "a7a8q"
    assert lc0_move_string(p, chess.Move.from_uci("a7a8r")) == "a7a8r"
    assert lc0_move_string(p, chess.Move.from_uci("a7a8b")) == "a7a8b"
    assert lc0_move_string(p, chess.Move.from_uci("a7a8n")) == "a7a8"
    q = chess.Board("K6k/8/8/8/8/8/p7/8 b - - 0 1")
    assert lc0_move_string(q, chess.Move.from_uci("a2a1n")) == "a7a8"
    assert lc0_move_string(q, chess.Move.from_uci("a2a1q")) == "a7a8q"
    ep = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1")
    assert lc0_move_string(ep, chess.Move.from_uci("e5d6")) == "e5d6"


def test_matches_lc0_model_on_random_games():
    n = 0
    for board in random_positions():
        for move in board.legal_moves:
            assert lc0_index(board, move) == lc0_move_to_nn_index(board, move), (board.fen(), move.uci())
            n += 1
    assert n > 100000


def test_legal_moves_get_distinct_indices():
    for board in random_positions(games=100):
        idx = [lc0_index(board, m) for m in board.legal_moves]
        assert len(idx) == len(set(idx)), board.fen()


def test_underpromotions_exist_in_both_tables():
    for board in [chess.Board("8/PPPPPPPP/8/8/8/8/8/k6K w - - 0 1")]:
        for m in board.legal_moves:
            lc0_index(board, m)


def test_every_legal_move_is_in_maia_vocabulary():
    vocab = set(get_all_possible_moves())
    assert len(vocab) == 4352
    for board in random_positions(games=150):
        for move in board.legal_moves:
            uci = move.uci()
            key = uci if board.turn == chess.WHITE else mirror_move(uci)
            assert key in vocab, (board.fen(), uci, key)


def test_hash_is_stable():
    assert fnv1a64([]) == 0xCBF29CE484222325
    assert fnv1a64([1, 2, 3]) != fnv1a64([3, 2, 1])
    assert fnv1a64([1, 2, 3]) == fnv1a64([1, 2, 3])


def test_maia_vocab_index_matches_official_vocabulary():
    vocab = {m: i for i, m in enumerate(get_all_possible_moves())}
    from evallabel.moves import maia_vocab_index
    for board in random_positions(games=200):
        white = board.turn == chess.WHITE
        for move in board.legal_moves:
            uci = move.uci()
            key = uci if white else mirror_move(uci)
            assert vocab[key] == maia_vocab_index(white, move), (board.fen(), uci)
    # promotions, all four pieces, both colours
    for fen, side in (("8/PPPPPPPP/8/8/8/8/8/k6K w - - 0 1", True), ("K6k/8/8/8/8/8/pppppppp/8 b - - 0 1", False)):
        b = chess.Board(fen)
        for move in b.legal_moves:
            uci = move.uci()
            key = uci if side else mirror_move(uci)
            assert vocab[key] == maia_vocab_index(side, move)
