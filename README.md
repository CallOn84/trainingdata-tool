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
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#ubuntu">Ubuntu</a></li>
        <li><a href="#windows">Windows</a></li>
      </ul>
    </li>
    <li>
      <a href="#usage">Usage</a>
      <ul>
        <li><a href="#basic-conversion">Basic Conversion</a></li>
        <li><a href="#evaluation-labels">Evaluation Labels</a></li>
        <li><a href="#progress-and-errors">Progress and Errors</a></li>
        <li><a href="#adapters">Adapters</a></li>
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

- Outputs chunks in the V6 training data format, as one gzip file per game.
- Optional policy and value labels from Maia-3, Lc0 or Stockfish, merged into the chunks.
- Multithreading capabilities for faster processing.
- Resume after a shutdown or crash.

### Built With

- C++20 and CMake
- [lc0](https://github.com/LeelaChessZero/lc0) for the board, the position encoder and the V6 training data format.
- [polyglot](https://github.com/DanielUranga/polyglot) for reading PGN.
- [zlib](https://github.com/madler/zlib) for the gzip output
- `python-chess` and `numpy` for the evaluation stage
- `torch` and the [Maia-3](https://github.com/CSSLab/maia3) package, for the Maia-3 adapter
- [lc0](https://github.com/LeelaChessZero/lc0) via `lc0-bindings` for the Lc0 adapter
- [Stockfish](https://github.com/official-stockfish/Stockfish) via a patch for the Stockfish adapter

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- GETTING STARTED -->
## Getting Started

### Prerequisites

- CMake 3.12 or newer
- Python 3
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

If you want to use the evaluation stage, see [`evallabel/README.md`](evallabel/README.md) for more details.

### Windows

Install Visual Studio 2022 with its C++ compiler, CMake 3.12 or newer and Python 3. Then clone the repository and its submodules, and build:

```bash
git clone https://github.com/CallOn84/trainingdata-tool.git
cd trainingdata-tool
git submodule sync --recursive
git submodule update --recursive --init
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

The tool is found in `build\Release\trainingdata-tool.exe`.

If you want to use the evaluation stage in either OS, see [`evallabel/README.md`](evallabel/README.md) for more details.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

<!-- USAGE -->
## Usage

### Basic Conversion

Pass a PGN file and the tool writes one gzip file per game into the current directory, as `supervised-<n>/game_<id>.gz`.

```sh
trainingdata-tool test/2008_SCT_LadiesOpen.pgn
```

The tool converts games on several worker threads. Set the number with `-threads`. The default is the number of hardware threads available.

In the event of a sudden interruption, running the same command allows you to continue where you left off. Finished output directories are kept and only the ones that are still open are redone. Use the same settings saved in `supervised-run.txt`.

### Evaluation Labels

A separate evaluation stage runs an engine over the PGN and writes shard files, each holding labels of up to 10,000 games. Pass an engine to `-eval` instead of a folder and the tool runs this stage itself. With `-eval`, the tool reads the shards and fills in the following fields:

| V6 field | Filled from |
| --- | --- |
| `probabilities` | The engine's probability for each legal move, blended with the played move by `-eval-alpha` |
| `best_idx` | The engine's most probable move |
| `root_q`, `root_d` | Win minus loss, and draw, of the position |
| `played_q`, `played_d` | The same for the position after the played move |
| `best_q`, `best_d` | The same for the position after the engine's best move |

All values are from the point of view of the side to move. A game with no record in the shards gets a one-hot record.

The tool prints its progress as it runs.

### Progress and Errors

Every 10 seconds the tool prints a progress line. The speed is the average of the last minute. The percentage and time left appear once a second thread has counted the games in the PGN. The count is for display only.

```
366000 / 1430294 games (25.6%), 550 games/s, ~32 min left.
```

A game with an illegal move, or a move lc0 cannot match, is cut short: the positions before the bad move are kept and the rest is dropped. Each one prints a line, which is also added to the error log.

```
Game 1204 cut short at ply 31 (30 positions kept): illegal move "Qxe5" [kept.pgn line 40117; White v Black, 2023.04.02, https://lichess.org/abc]
```

### Adapters

| Adapter | Source | Needs |
| --- | --- | --- |
| `maia3` | Maia-3 | `torch` and the Maia-3 package |
| `lc0-bindings` | Lc0 | Prebuilt bindings from Release, and an NVIDIA GPU |
| `stockfish` | Stockfish | A patched build of Stockfish from Release |

Lc0 runs via a Python binding that allows a net to run inside a Python process and hands the GPU 256 positions per call. It officially supports lc0 v0.32.1 and should support all future public releases. If it doesn't, please [open an issue](https://github.com/CallOn84/trainingdata-tool/issues). It runs any net that lc0 can run, including Maia-1 nets.

In a test of 8,540 positions, stock Lc0 over `uci` evaluates at most 407 positions per second (p/s) with eight processes, whilst Lc0 via the Python binding did about 17,300 p/s with six (~42.5x faster).

Download `lc0-bindings` from [Releases](https://github.com/CallOn84/trainingdata-tool/releases). Unpack it and put the folder that contains `lczero/` on `PYTHONPATH`. Windows needs only the NVIDIA driver. Linux needs the CUDA 12 libraries on `LD_LIBRARY_PATH`. Both cover Python 3.10 to 3.14 and need a CPU with AVX2.

It's recommended to run several processes at once.

Stockfish runs through a special build that freezes its learned search tables. By doing so, the same test of 8,540 positions ran from 650 p/s with 4–6 engines + resets to about 4,500 p/s with 12 engines (~6.9x faster).

Download the patched build from [Releases](https://github.com/CallOn84/trainingdata-tool/releases). Use `avx2` on a CPU with AVX2, otherwise `sse41-popcnt`. You can also build one yourself; head to [`evallabel/stockfish/README.md`](evallabel/stockfish/README.md) for more details.

### Options

```sh
trainingdata-tool [options] games.pgn [more.pgn ...]
```

- `-eval`: merge evaluation labels from an engine. Cannot be combined with `-lichess-mode`.
- `-follow`: only with `-eval` and a folder of shards. Converts each game once its shard is finished, allowing you to run it while the evaluation stage is still going.
- `-eval-alpha`: weight of the move that was played in the policy target from 0–1. The default is 0.5: probability split 50:50 between the played move and the engine.
- `-eval-adapter`: adapter for an engine: `maia3`, `lc0-bindings` or `stockfish`. By default it is chosen from the engine.
- `-eval-workers`: number of labelling processes for an engine, from 1 to 64. Default is 1 for Maia-3 and half the threads otherwise.
- `-eval-work`: folder for the shards the engine writes. Default is `eval-<pgn name>-<adapter>` in the current directory.
- `-eval-python`: Python program that runs the labelling stage. Default is `python` on Windows and `python3` elsewhere.
- `-threads`: number of worker threads, from 1 to 256. Default is the number of threads available.
- `-error-log`: where to list the games that were cut short by a bad move. Default `convert_errors.log` in the current directory.
- `-files-per-dir`: Games per output directory. Default is 10000.
- `-v`: verbose mode.

Use `-h`, `-help`, `--help` for command options.

A few command options from the original are kept as legacy options:

- `-lichess-mode`: extract the Stockfish evaluation from Lichess commented games and use it as the value target. Games without comments are filtered out.
- `-max-games-to-convert`: stop after this many games from each input PGN. By default there is no limit.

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
- [Maia-3](https://github.com/CSSLab/maia3), the model behind the labelling stage
- [Stockfish](https://github.com/official-stockfish/Stockfish), the engine behind the Stockfish adapter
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
