"""Copy of the vocabulary logic in CSSLab/maia3 maia3/utils.py (commit 1e13597), so tests run without torch."""
import chess


def get_all_possible_moves():
    all_moves = []
    for rank in range(8):
        for file in range(8):
            square = chess.square(file, rank)
            for target_rank in range(8):
                for target_file in range(8):
                    target_square = chess.square(target_file, target_rank)
                    all_moves.append(chess.square_name(square) + chess.square_name(target_square))
    for file_from in 'abcdefgh':
        for file_to in 'abcdefgh':
            for piece in ['q', 'r', 'b', 'n']:
                all_moves.append(f'{file_from}7{file_to}8{piece}')
    return all_moves


def mirror_square(square):
    return square[0] + str(9 - int(square[1]))


def mirror_move(move_uci):
    return mirror_square(move_uci[:2]) + mirror_square(move_uci[2:4]) + move_uci[4:]
