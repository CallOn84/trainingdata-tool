# annotate

Fills the policy and value fields of the training data from an engine. `trainingdata-tool --annotate` runs it for you.

## Install

Python 3.10.0+ and:

```sh
pip install python-chess numpy
```

The tool uses `python` on Windows and `python3` on Linux, so install the packages for that one.

## Options

### Lc0

Install the bindings from [CallOn84/lc0 Releases](https://github.com/CallOn84/lc0/releases), replacing `<tag>` with the release, such as `v0.32.1`:

```sh
python -m pip install lczero-bindings --no-index --find-links https://github.com/CallOn84/lc0/releases/expanded_assets/<tag>
```

Needs an NVIDIA GPU, a CPU with AVX2 and the CUDA 12 or 13 toolkit.

- **Windows:** the bindings find CUDA through `PATH`, which the CUDA installer sets up.
- **Linux:** needs glibc 2.39 or newer (Ubuntu 24.04+). On Ubuntu, install into a virtual environment and run the tool from it. Point the loader at CUDA, adding `/usr/lib/wsl/lib` on WSL2:

```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
```

In a test of 259,865 positions, the abstraction layer did roughly 17,300 p/s with six processes (~42.5x faster than stock).

### Stockfish

Download a build from [CallOn84/Stockfish Releases](https://github.com/CallOn84/Stockfish/releases). It'll reject official Stockfish builds because their learned search tables make annotating significantly inefficient.

In a test of 259,865 positions, the patched Stockfish did roughly 4,480 p/s with six processes of two engines each (~588.2% faster than official Stockfish).

### Maia-3

Install a CUDA build of `torch` and the [maia3 package](https://github.com/CSSLab/maia3). Run one process (the default), as testing showed that several copies on one GPU resulted in a ~26% speed reduction.

For more speed, run this once from the `annotate` folder:

```sh
python -m annotate.patch_maia3
```

Maia-3 uses the players' Elo, so games without it are not annotated.

## Run

```sh
trainingdata-tool --annotate net.pb.gz games.pgn       # lc0
trainingdata-tool --annotate stockfish.exe games.pgn   # Stockfish
trainingdata-tool --annotate maia3-79m games.pgn       # Maia-3
```

- Annotations are saved as shards in `annotate-<pgn name>-<engine name>/`, about 160 bytes per position.
- Run the same command again to carry on after a stop.
- It stops when free disk space drops below 50 GB. Change this with `--min-free-gb`.

Options after `--` go to the annotator:

```sh
trainingdata-tool --annotate net.pb.gz games.pgn -- --min-free-gb 10
```

## Run Without Converting

Run from the `annotate` folder:

```sh
python -m annotate.cli --pgn games.pgn --out shards --layer lc0 --weights net.pb.gz
```

For Stockfish, use `--layer stockfish --engine <path>`.

For Maia-3, use `--layer maia3 --model maia3-79m`.

To split Lc0 or Stockfish across N processes, start N of them with `--workers N` and `--worker 0` to `N-1`. `--help` lists all options.

To convert the shards later, pass the folder to `--annotate`.

## Development

```sh
pip install pytest
python -m pytest -q tests
```

To add an engine, write a layer with `capabilities()` and `evaluate()` (see `annotate/layers/base.py`) and register it in `annotate/layers/__init__.py`.
