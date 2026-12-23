# Frozen-tables Stockfish for the `stockfish` adapter

A stock Stockfish learns while it searches (history, correction and pawn-history tables), so the answer to a position
depends on the positions searched before it. `ucinewgame` clears that, but at 12 to 15 ms per position it is several
times the cost of the depth-1 search itself (about 3 weeks for the Elite database). `sf-nolearn.patch` makes the table
updates do nothing when the environment variable `SF_NOLEARN` is set; the adapter sets it for every process it starts,
never sends `ucinewgame`, and clears the transposition table with `setoption name Hash value 1` before each position.
Without `SF_NOLEARN` the patched engine behaves like the official one. See the docstring of
`evallabel/adapters/stockfish.py` for the measurements and for how the labels differ from a stock engine's.

## 1. Download a build

Releases of this repository (named `stockfish-frozen-sf_<number>`) hold Linux and Windows executables built from the
official Stockfish source plus `sf-nolearn.patch`, each with its SHA-256 in `sha256sums.txt`:

* `stockfish-frozen-<tag>-windows-x86-64-avx2.exe` or `stockfish-frozen-<tag>-linux-x86-64-avx2` for any CPU with AVX2;
* the `x86-64-sse41-popcnt` files for older CPUs.

Pass the file with `--engine PATH`. On Linux run `chmod +x` on it first.

## 2. Check any executable

    python -m evallabel.adapters.stockfish PATH

It prints `OK` and exits 0 when the executable keeps its tables frozen, and prints `REJECTED` with the reason and exits 2
when it does not (a stock Stockfish, a missing file, an engine without `UCI_ShowWDL`). The labelling command runs the same
check at start-up and stops on a stock build.

## 3. Build it yourself

The patch is three lines in `StatsEntry::operator<<` in `src/history.h` and applies to the official source of any recent
version (checked on `sf_18` and `sf_19`):

    git clone --depth 1 --branch sf_19 https://github.com/official-stockfish/Stockfish.git
    cd Stockfish
    git apply /path/to/evallabel/stockfish/sf-nolearn.patch
    cd src
    make -j profile-build ARCH=x86-64-avx2 COMP=gcc      # pick the ARCH of your CPU; `make help` lists them

On Windows use MSYS2 with `mingw-w64-x86_64-gcc` and `make`, and `COMP=mingw`. `make` downloads the network it embeds. If
that is blocked on your machine, take it from an existing binary of the same version
(`printf 'uci\nexport_net\nquit\n' | stockfish` writes the `nn-*.nnue` files into the current folder), copy it into
`Stockfish/src/` and run `make` again.

`.github/workflows/stockfish-frozen.yml` runs these steps on GitHub for Linux and Windows. It starts every Monday, finds the
newest official `sf_<number>` tag and publishes a release when there is none for it yet. If the patch stops applying to a new
Stockfish (the function changed), the run fails and no release appears; edit the three lines and push. To build a given tag
by hand, start the workflow from the Actions tab and enter the tag.

## Running

    for i in 0 1 2 3 4 5; do
      python -m evallabel.cli label --pgn kept.pgn --out labels_sf --adapter stockfish \
          --engine /path/to/stockfish-frozen-sf_19-linux-x86-64-avx2 --engines 2 --workers 6 --worker $i &
    done; wait

Use about one engine per CPU thread, spread over several labelling processes (`--workers`): one Python process cannot
keep more than about 2 engines busy. At start-up the adapter checks that the executable really is frozen (44
positions in a row against 44 fresh processes) and stops if it is not. The manifest records the engine's version string
and the executable's SHA-256, so labels from Stockfish 18 and Stockfish 19 are different runs.
