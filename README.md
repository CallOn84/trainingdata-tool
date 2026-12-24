# trainingdata-tool
Tool to generate [lc0](https://github.com/LeelaChessZero/lc0) training data. Useful for [Supervised Learning](https://github.com/dkappe/leela-chess-weights/wiki/Supervised-Learning) from PGN games.

## How to build

After cloning the repository locally, don't forget to run the following commands in order to also clone the git submodules:

```
git submodule sync --recursive
git submodule update --recursive --init
```

Building needs CMake (3.12 or newer), Python 3 (lc0's protobuf files are generated with it) and a C++20 compiler. On Ubuntu:

```
sudo apt-get update && sudo apt-get install -y cmake python3 g++
```

After the submodules are cloned, build the project (Release unless you pass `-DCMAKE_BUILD_TYPE`):

```
cmake -S . -B build
cmake --build build -j
```

The tool is `build/trainingdata-tool`. On Windows with Visual Studio 2022:

```
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
```

The tool is `build\Release\trainingdata-tool.exe`.

## Usage
Pass the PGN input file and the tool writes V6 training data, the format lc0 selfplay produces. Every game goes to its own gzip file, `supervised-<n>/game_<id>.gz`, because the lczero-training rescorer expects one game per file. `<id>` is the position of the game in the input, counting from 0 and continuing across input files; a game that yields no positions gets no file, so its number is skipped. Example:
```
trainingdata-tool 2008_SCT_LadiesOpen.pgn
```

## Stopping and carrying on
Each output directory is written as `supervised-<n>.tmp` and renamed to `supervised-<n>` only when all its games are done and the data has been flushed to disk. If the run is cut off (shutdown, crash, Ctrl+C), run the same command again in the same folder. The tool deletes the unfinished `.tmp` directories, reads the finished ones, skips their games and converts the rest. Only the directories that were still open are redone. The tool still reads through the skipped games of the PGN to find the place to carry on, which is much faster than converting them.

The settings of the first run are saved in `supervised-run.txt`: `-files-per-dir`, `-lichess-mode`, `-max-games-to-convert`, `-eval-alpha`, and the name and size of each input PGN. If you run again with other settings in a folder that has finished directories, the tool prints the difference and stops, because the directories would not match. To start over, use an empty folder. Finished directories without a `supervised-run.txt` (made by an older version) are refused for the same reason.

Without an engine, each position gets a one-hot policy on the move that was played. The value targets (`root_q`, `best_q`, `played_q` and their `_d` fields) are 0, except in lichess mode.

Options:
 - `-eval <model file or folder>`: Merge engine labels into the training data (see "Eval labels" below). Cannot be combined with `-lichess-mode`, and needs exactly one input PGN. Give a model file and the tool runs the labelling stage itself and then converts: an lc0 net (`.pb.gz`), a Maia-3 checkpoint (`.pt`) or a Stockfish executable, or a Maia-3 model name such as `maia3-79m`. The shards go to `eval-<PGN name>-<adapter>` in the current folder (about 190 GB for 14 million games). The two stages stay separate and can both be stopped: run the same command again and the labelling carries on after the last finished shard, then the conversion after the last finished directory. Give a folder instead and the tool uses the finished `eval_*.bin` shards in it, made earlier from the same PGN.
 - `-eval-adapter <name>`: With a model file: `maia3`, `lc0-bindings` or `stockfish`. By default the tool looks at the file: an executable is Stockfish, a `.pt` file is Maia-3, a gzip file or `.pb` file is an lc0 net.
 - `-eval-workers <integer number>`: With a model file: how many labelling processes run at once, from 1 to 64. Default: 1 for Maia-3 (several copies on one GPU are slower), else half the hardware threads. The first process prints its progress to the console and the others write to `worker-<n>.log` in the shard folder.
 - `-eval-work <folder>`: With a model file: the folder for the shards, instead of `eval-<PGN name>-<adapter>`. Use it to put the shards on another drive.
 - `-eval-python <program>`: With a model file: the Python that runs the labelling stage, default `python` on Windows and `python3` elsewhere. It needs the packages of [`evallabel/`](evallabel/README.md). The tool finds the `evallabel` folder by looking upwards from its own folder and from the current folder; if there is none, set `PYTHONPATH` yourself.
 - `--`: Everything after it goes to the labelling stage as it is, for example `-- --batch-size 128` or `-- --depth 2`. The options that the tool sets itself (`--pgn`, `--out`, `--adapter`, `--worker`, `--workers`, `--max-games`, `--weights`, `--engine`, `--checkpoint`, `--model`) are refused.
 - `-follow`: Only with an `-eval` folder. The labelling stage may still be running (another command writes the shards). The tool converts each game as soon as the shard that holds its labels is finished, and waits when it is not (a "Waiting for eval_..." line shows which shard). It ends when the PGN ends. Press Ctrl+C at any time and run the same command again to carry on. The shards must come from the same PGN, and the folder needs a `manifest.json` that states the games per shard (the labelling stage writes it).
 - `-eval-alpha <number from 0 to 1>`: Weight of the move that was played in the policy target, default 0.5. The policy is `alpha * one-hot(played move) + (1 - alpha) * eval distribution`. With 1 the policy stays one-hot.
 - `-threads <integer number>`: Number of worker threads, from 1 to 256. Default: the number of hardware threads. One thread reads the PGN and the workers build the chunks, add the eval labels and write the files, so the output is identical whatever the number. Verbose mode always runs on one thread.
 - `-error-log <file>`: Where to list the games that were cut short by a bad move. Default `convert_errors.log` in the current directory. The file is emptied at the start of every run.
 - `-files-per-dir <integer number>`: Games per output directory: the directory for games 0 to 9999 is `supervised-0`, and so on. This is also the unit of resume (see "Stopping and carrying on"). Default 10000.
 - `-v`: Verbose mode.
 - `-h`, `-help`, `--help`: Print the options and exit.

Legacy options, kept from the original tool and not needed for normal use (the tool prints a note when you use one):
 - `-lichess-mode`: Extract the Stockfish evaluation from Lichess commented games and use it as the value target. Games without comments are filtered out.
 - `-max-games-to-convert <integer number>`: Stop after this many games from each input PGN. By default there is no limit. With an `-eval` model file the labelling stops after the same number of games.

While it runs, the tool prints a progress line every 10 seconds, for example `366000 / 1430294 games (25.6%), 550 games/s, ~32 min left`. The speed is the average of the last minute. A second thread counts the games in the PGN (the lines that start with `[Event `) to give the percentage and the time left, so the line shows only the count and the speed until that is done. The count is only for display and never limits how many games are read.

A game that contains an illegal move, or a move lc0 cannot match, is cut short: the positions before the bad move are kept and the rest of the game is dropped. Every such game prints one line and the same line is added to the error log, for example:
```
Game 1204 cut short at ply 31 (30 positions kept): illegal move "Qxe5" [kept.pgn line 40117; White v Black, 2023.04.02, https://lichess.org/abc]
```
The game number is the number of its output file (and of its record in the eval shards), counting from 0. With several threads the lines can come out of order. At the end the tool prints how many games were cut short.

The tool exits with an error for an option it does not know, for a missing input file, and when no input file is given.

 Example:
 ```
 trainingdata-tool -max-games-to-convert 1000 -files-per-dir 500 -v -lichess-mode
Max games to convert set to: 1000
Max files per directory set to: 500
Verbose mode ON
Lichess mode ON
 ```

## Eval labels
A separate labelling stage runs a model or engine over the PGN and writes shard files (`eval_<first game>.bin`, each holding the labels of up to 10000 games). That stage is the Python program in [`evallabel/`](evallabel/README.md); it has one adapter today, for Maia-3, and new sources plug in through its adapter interface. With `-eval` the tool reads them and fills in fields that a PGN cannot give:

| V6 field | Filled from |
| --- | --- |
| `probabilities` | the engine's probability for each legal move, blended with the played move by `-eval-alpha` |
| `best_idx` | the engine's most probable move |
| `root_q`, `root_d` | win minus loss, and draw, of the position |
| `played_q`, `played_d` | the same for the position after the played move |
| `best_q`, `best_d` | the same for the position after the engine's best move. When the shards have no such value they are set equal to `root_q` and `root_d`, as the tool does without an engine. |

All values are from the point of view of the side to move. Games are matched to the shards by their position in the PGN, counting from the first game of the file, and the tool checks the number of plies and a hash of the played moves, and that the labels cover exactly the legal moves. A game that fails a check, or has no record in the shards (the labelling stage skips games without Elo tags, for example), keeps the one-hot record, and the counts are printed with every progress line and at the end. The tool exits with code 2 if no game got labels at all. A single position whose win/draw/loss values or probabilities do not add up to one keeps the one-hot or zero values for that group only.
