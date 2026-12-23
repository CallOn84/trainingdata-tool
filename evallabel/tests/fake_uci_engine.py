"""A fake UCI engine for testing the engine pool (evallabel/adapters/uci.py).

Run as: python tests/fake_uci_engine.py [--crash-after N] [--hang-after N]

It answers every `go` with one line, `info string node (WL: x)`, where x grows with the number of moves in the
`position` command, so a test can see that the history reached the engine, and then `bestmove`.

--crash-after N   exit abruptly once N searches have been answered
--hang-after N    stop answering once N searches have been answered
"""

import argparse
import os
import sys
import time

import chess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crash-after", type=int, default=None)
    ap.add_argument("--hang-after", type=int, default=None)
    args = ap.parse_args()

    board = chess.Board()
    n_moves = 0
    searches = 0

    def say(text):
        sys.stdout.write(text + "\n")
        sys.stdout.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if line == "uci":
            say("id name FakeUci v0.0")
            say("option name Threads type spin default 1")
            say("uciok")
        elif line.startswith("setoption") or line == "ucinewgame":
            pass
        elif line == "isready":
            say("readyok")
        elif line.startswith("position fen "):
            fen, _, moves = line[len("position fen "):].partition(" moves ")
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
            wl = max(-0.9, min(0.9, 0.05 * n_moves - 0.2))
            say(f"info string node  (       1) N:       1 (+ 0) (WL:  {wl:.5f}) (D: 0.144)")
            say("bestmove " + next(iter(board.legal_moves)).uci())
        elif line == "quit":
            return


if __name__ == "__main__":
    main()
