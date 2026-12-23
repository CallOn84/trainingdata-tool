"""A fake UCI engine that prints lc0-style verbose move statistics. Used by the lc0 adapter tests.

Run as: python tests/fake_uci_engine.py [--bug MODE] [--crash-after N] [--hang-after N]

It answers `go nodes 1` the way lc0 v0.32 does with VerboseMoveStats on (format taken from real lc0 output pasted
in the project notes): one `info string <move> (<policy index>) ... (P: x.xx%)` line per legal move, then a line
`info string node ... (WL: x) (D: x)`. Policy indices come from the independent model in tests/lc0_model.py, so the
adapter's own move mapping is checked against something it does not share code with.

The policy is a hash of the position, so it is repeatable. WL moves with the number of moves in the `position`
command, which lets a test see that history reached the engine.

--bug state    answers differently the second time a position repeats (a tree carried over between searches)
--bug index    prints indices shifted by one (as a canonicalising net would)
--bug nooption leaves VerboseMoveStats out of the option list
"""

import argparse
import hashlib
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import chess  # noqa: E402

from tests.lc0_model import lc0_move_to_nn_index  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--bug", default=None)
    ap.add_argument("--crash-after", type=int, default=None, help="exit abruptly after this many searches")
    ap.add_argument("--hang-after", type=int, default=None, help="stop answering after this many searches")
    args = ap.parse_args()

    board = chess.Board()
    n_moves = 0
    searches = 0
    seen = {}
    out = sys.stdout

    def say(text):
        out.write(text + "\n")
        out.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if line == "uci":
            say("id name FakeLc0 v0.0")
            for name, kind in (("WeightsFile", "string"), ("Threads", "spin"), ("PolicyTemperature", "spin"),
                               ("UCI_ShowWDL", "check")) + (() if args.bug == "nooption" else (("VerboseMoveStats", "check"),)):
                say(f"option name {name} type {kind} default x")
            say("uciok")
        elif line.startswith("setoption"):
            pass
        elif line == "isready":
            say("readyok")
        elif line == "ucinewgame":
            if args.bug != "state":
                seen.clear()
        elif line.startswith("position fen "):
            rest = line[len("position fen "):]
            fen, _, moves = rest.partition(" moves ")
            board = chess.Board(fen)
            n_moves = 0
            for m in moves.split():
                board.push_uci(m)
                n_moves += 1
        elif line.startswith("go"):
            if args.hang_after is not None and searches >= args.hang_after:
                time.sleep(3600)
            searches += 1
            if args.crash_after is not None and searches > args.crash_after:
                os._exit(3)
            key = board.fen()
            seen[key] = seen.get(key, 0) + 1
            shift = 1 if args.bug == "index" else 0
            raw_p = {}
            for move in board.legal_moves:
                h = hashlib.sha256((key + move.uci()).encode()).digest()
                raw_p[move] = math.exp(int.from_bytes(h[:4], "little") / 2**32 * 5.0)
            total = sum(raw_p.values())
            for move, w in raw_p.items():
                idx = lc0_move_to_nn_index(board, move) + shift
                shown = move.uci() if not board.is_castling(move) else (
                    chess.square_name(move.from_square) + chess.square_name(
                        chess.square(7 if board.is_kingside_castling(move) else 0, chess.square_rank(move.from_square))))
                say(f"info string {shown}  ({idx:<4}) N:       0 (+ 0) (P: {100 * w / total:5.2f}%) (WL:  -.-----) (D: -.---) (M:  -.-) (Q:  -.-----) (U: 0.20342) (S:  -.-----) (V:   -.----)")
            wl = max(-0.9, min(0.9, 0.05 * n_moves - 0.2)) + (0.01 * (seen[key] - 1) if args.bug == "state" else 0.0)
            say(f"info string node  (       1) N:       1 (+ 0) (P: 100.00%) (WL:  {wl:.5f}) (D: 0.144) (M: 80.0) (Q:  {wl:.5f}) (U: 0.00000) (S:  0.00000) (V:  {wl:.4f})")
            say("bestmove " + next(iter(board.legal_moves)).uci())
        elif line == "quit":
            return


if __name__ == "__main__":
    main()
