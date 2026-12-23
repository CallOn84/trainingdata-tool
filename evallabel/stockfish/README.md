# Frozen-tables Stockfish for the `stockfish` adapter

A stock Stockfish learns while it searches (history, correction and pawn-history tables), so the answer to a position
depends on the positions searched before it. `ucinewgame` clears that, but at 12 to 15 ms per position it is several
times the cost of the depth-1 search itself. `sf-nolearn.patch` makes the table updates do nothing when the environment
variable `SF_NOLEARN` is set; the adapter sets it for every process it starts, never sends `ucinewgame`, and clears the
transposition table with `setoption name Hash value 1` before each position. See the docstring of
`evallabel/adapters/stockfish.py` for the measurements and for how the labels differ from a stock engine's.

## Build (Stockfish 18)

    git clone --depth 1 --branch sf_18 https://github.com/official-stockfish/Stockfish.git
    cd Stockfish
    git apply /path/to/evallabel/stockfish/sf-nolearn.patch
    cd src
    make -j build ARCH=x86-64-avx2 COMP=gcc          # pick the ARCH of your CPU; `make help` lists them

`make build` downloads the two NNUE networks it embeds. If that is blocked on your machine, take them from an
existing Stockfish 18 binary (`printf 'uci\nexport_net\nquit\n' | stockfish` writes `nn-c288c895ea92.nnue` and
`nn-37f18f62d772.nnue` into the current folder), copy them into `Stockfish/src/` and run `make` again.

    for i in 0 1 2 3 4 5; do
      python -m evallabel.cli label --pgn kept.pgn --out labels_sf --adapter stockfish \
          --engine /path/to/Stockfish/src/stockfish --engines 2 --workers 6 --worker $i &
    done; wait

Use about one engine per CPU thread, spread over several labelling processes (`--workers`): one Python process cannot
keep more than about 2 engines busy. At start-up the adapter checks that the executable really is frozen (44
positions in a row against 44 fresh processes) and stops if it is not. The manifest records the executable's SHA-256.
The patch is for Stockfish 18; another version needs the same three lines in `StatsEntry::operator<<` in `src/history.h`.
