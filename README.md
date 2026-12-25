<a id="readme-top"></a>

<!-- PROJECT SHIELDS -->
[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]

<!-- PROJECT HEADER -->
<br />
<div align="center">
  <h3 align="center">trainingdata-tool</h3>

  <p align="center">
    A tool to generate chunks from a PGN for supervised learning.
    <br />
    <a href="https://github.com/CallOn84/trainingdata-tool/issues/new?labels=bug">Report Bug</a>
    &middot;
    <a href="https://github.com/CallOn84/trainingdata-tool/issues/new?labels=enhancement">Request Feature</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary>Table of Contents</summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#features">Features</a></li>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#pre-built-binaries">Pre-built Binaries</a></li>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#ubuntu">Ubuntu</a></li>
        <li><a href="#windows">Windows</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#basic-conversion">Basic Conversion</a></li>
        <li><a href="#annotations">Annotations</a></li>
        <li><a href="#progress-and-errors">Progress and Errors</a></li>
        <li><a href="#options">Options</a></li>
      </ul>
    </li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
    <li><a href="#acknowledgments">Acknowledgments</a></li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->
## About The Project

`trainingdata-tool` converts games from a [PGN](https://en.wikipedia.org/wiki/Portable_Game_Notation) into training chunks based on the [V6 training data format](https://github.com/LeelaChessZero/lc0/blob/8ad27d6c53d5777c64fda3b69e939f1a7faa33dd/src/neural/writer.h#L40-L88) for [supervised learning](https://github.com/dkappe/leela-chess-weights/wiki/Supervised-Learning).

This version is a fork of the original tool by DanielUranga.

### Features

- Outputs chunks in the V6 training data format as one game per file.
- Optional policy and value annotations from a supported engine merged into the chunks.
- Multithreading capabilities for faster processing.
- Resume after a shutdown or crash.

### Built With

- C++20 and CMake
- [lc0](https://github.com/LeelaChessZero/lc0) for the board, position encoder, V6 training data format, and [Python bindings](https://github.com/CallOn84/lc0/releases)
- [polyglot](https://github.com/DanielUranga/polyglot) for reading PGN.
- [zlib](https://github.com/madler/zlib) for the gzip output
- `python-chess` and `numpy` for `--annotate`
- `torch` and the [Maia-3](https://github.com/CSSLab/maia3) package
- A [patched Stockfish](https://github.com/CallOn84/Stockfish/releases) for the Stockfish layer

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Getting Started

### Pre-built Binaries

Download the Windows or Linux archive from [Releases](https://github.com/CallOn84/trainingdata-tool/releases), unpack it and run `trainingdata-tool` from the folder. The Linux build needs glibc 2.35 or newer (Ubuntu 22.04 or later).

To use `--annotate`, keep the `annotate` folder beside the program and install Python 3.10.0+, `python-chess` and `numpy`. See [`annotate/README.md`](annotate/README.md) to set up an engine.

To build from source instead, follow the steps below.

### Prerequisites

- CMake 3.12 or newer
- Python 3.10.0+
- A C++20 compiler (GCC on Linux, Visual Studio 2022 on Windows)

### Ubuntu

```bash
sudo apt-get update && sudo apt-get install -y cmake python3 g++
```

Clone the repository and its submodules, then build:

```bash
git clone https://github.com/CallOn84/trainingdata-tool.git
cd trainingdata-tool
git submodule sync --recursive
git submodule update --recursive --init
cmake -S . -B build
cmake --build build -j
```

The tool is found in `build/trainingdata-tool`.

If you want to use the annotation stage, see [`annotate/README.md`](annotate/README.md) for more details.

### Windows

Install Visual Studio 2022 with its C++ compiler, CMake 3.12 or newer and Python 3.10.0+. Then clone the repository and its submodules, and build:

```bash
git clone https://github.com/CallOn84/trainingdata-tool.git
cd trainingdata-tool
git submodule sync --recursive
git submodule update --recursive --init
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

The tool is found in `build\Release\trainingdata-tool.exe`.

If you want to use the annotation stage in either OS, see [`annotate/README.md`](annotate/README.md) for more details.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- USAGE -->
## Usage

### Basic Conversion

Pass a PGN file and the tool writes one gzip file per game into the current directory, as `supervised-<n>/game_<id>.gz`. With `--extension tar`, each folder is packed into an uncompressed `supervised-<n>.tar` instead, which [lczero-training](https://github.com/LeelaChessZero/lczero-training) reads more efficiently.

```sh
trainingdata-tool test/2008_SCT_LadiesOpen.pgn
```

The tool converts games on several worker threads. Set the number with `--threads`. The default is the number of hardware threads available.

In the event of a sudden interruption, running the same command allows you to continue where you left off. Finished output directories and `.tar` files are kept and only the ones that are still open are redone. Use the same settings saved in `supervised-run.txt`.

### Annotations

With `--annotate`, the tool reads the shards and fills in the following fields:

| V6 field | Filled from |
| --- | --- |
| `probabilities` | The engine's probability for each legal move, blended with the played move by `--annotate-alpha` |
| `best_idx` | The engine's most probable move |
| `root_q`, `root_d` | Win minus loss, and draw, of the position |
| `played_q`, `played_d` | The same for the position after the played move |
| `best_q`, `best_d` | The same for the position after the engine's best move |

`--annotate` runs through an abstraction layer, which turns each engine's output into the same shard format. The supported engines are `maia3`, `lc0`, and `stockfish`.

All values are from the point of view of the side to move. A game with no record in the shards gets a one-hot record.

The tool prints its progress as it runs.

### Progress and Errors

The tool prints a progress line every 10 seconds. The speed is the average of the last minute. The percentage and time left appear once a second thread has counted the games in the PGN. The count is for display only.

```
366000 / 1430294 games (25.6%), 550 games/s, ~32 min left.
```

A game with an illegal move, or a move Lc0 cannot match, is cut short: the positions before the bad move are kept and the rest is dropped. Each one prints a line, which is also added to `bad_moves.log`.

```
Game 1204 cut short at ply 31 (30 positions kept): illegal move "Qxe5" [kept.pgn line 40117; White v Black, 2023.04.02, https://lichess.org/abc]
```

### Options

```sh
trainingdata-tool [options] games.pgn [more.pgn ...]
```

- `--annotate`, `-a`: merge annotations from an engine. Training files are written while the engine annotates, 1,000 games at a time. An engine's shards are written to `annotate-<pgn name>-<engine name>`. Cannot be combined with `--lichess-mode`.
- `--annotate-alpha`: weight of the move that was played in the policy target from 0–1. The default is 0.5: probability split 50:50 between the played move and the engine.
- `--annotate-layer`: the abstraction layer for `--annotate` to use an engine. Options include `auto-detect`, `maia3`, `lc0` or `stockfish`. The default is `auto-detect`.
- `--annotate-workers`: number of annotation processes for an engine, from 1 to 64. Default is 1 for Maia-3 and half the threads otherwise.
- `--threads`, `-t`: number of worker threads, from 1 to 256. Default is the number of threads available.
- `--log`, `-l`: where to list the games that were cut short by a bad move. Default `bad_moves.log` in the current directory.
- `--extension`, `-e`: `gz` (default) or `tar`.
- `--files-per-dir`: Games per output directory or `.tar` file. Default is `10000`.
- `--verbose`, `-v`: verbose mode.

Use `--help` or `-h` for command options.

A few command options from the original are kept as legacy options:

- `--lichess-mode`: extract the Stockfish evaluation from Lichess commented games and use it as the value target. Games without comments are filtered out.
- `--max-games-to-convert`: stop after this many games from each input PGN. By default there is no limit.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTRIBUTING -->
## Contributing

See the [open issues](https://github.com/CallOn84/trainingdata-tool/issues) for a full list of proposed features (and known issues).

Contributions are welcome. If you have a suggestion, fork the repo and create a pull request. You can also open an issue with the tag "enhancement".

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a pull request

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- LICENSE -->
## License

Distributed under the GNU General Public License v3.0. See `LICENSE` for the full text.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- CONTACT -->
## Contact

You can contact me through the [Leela Chess Zero Discord server](https://discord.gg/ZHsVqXQNtB). My Discord profile is **callon84**.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- ACKNOWLEDGMENTS -->
## Acknowledgments

- [DanielUranga/trainingdata-tool](https://github.com/DanielUranga/trainingdata-tool), the original tool this version is based on
- [Leela Chess Zero](https://github.com/LeelaChessZero/lc0), for the training data format and the source files the tool builds on
- [Maia-3](https://github.com/CSSLab/maia3), the model behind the annotation stage
- [Stockfish](https://github.com/official-stockfish/Stockfish), the engine behind the Stockfish layer
- [Lichess Elite Database](https://database.nikonoel.fr/), the games this version was made to convert
- [Best-README-Template](https://github.com/othneildrew/Best-README-Template), the layout of this README

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- MARKDOWN LINKS & IMAGES -->
[contributors-shield]: https://img.shields.io/github/contributors/CallOn84/trainingdata-tool.svg?style=for-the-badge
[contributors-url]: https://github.com/CallOn84/trainingdata-tool/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/CallOn84/trainingdata-tool.svg?style=for-the-badge
[forks-url]: https://github.com/CallOn84/trainingdata-tool/network/members
[stars-shield]: https://img.shields.io/github/stars/CallOn84/trainingdata-tool.svg?style=for-the-badge
[stars-url]: https://github.com/CallOn84/trainingdata-tool/stargazers
[issues-shield]: https://img.shields.io/github/issues/CallOn84/trainingdata-tool.svg?style=for-the-badge
[issues-url]: https://github.com/CallOn84/trainingdata-tool/issues
