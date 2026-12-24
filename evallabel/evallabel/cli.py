"""Command line: python -m evallabel.cli label --pgn kept_10pct.pgn --out labels --adapter maia3"""

from __future__ import annotations

import argparse
import sys

from .adapters import ADAPTERS, make_adapter
from .adapters.uci import EngineError, EngineOutputError
from .driver import Config, run
from .elo import parse_mode


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="evallabel", allow_abbrev=False)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lab = sub.add_parser("label", help="label a PGN with an engine adapter and write eval shards", allow_abbrev=False)
    lab.add_argument("--pgn", required=True)
    lab.add_argument("--out", required=True, help="folder for eval_<first game>.bin shards and manifest.json")
    lab.add_argument("--adapter", default="maia3", choices=list(ADAPTERS))
    lab.add_argument("--engine", default=None, help="stockfish only: the engine executable (default: stockfish from PATH; "
                                                    "it must be the frozen-tables build, see evallabel/stockfish/README.md)")
    lab.add_argument("--weights", default=None, help="lc0-bindings only: network file (your own weights or a Maia-1 net)")
    lab.add_argument("--backend", default="cuda-fp16", help="lc0-bindings only: lc0 backend (default cuda-fp16; cuda is float32)")
    lab.add_argument("--depth", type=int, default=1,
                     help="stockfish only: search depth (default 1: every legal move played once plus capture resolution, no deeper search)")
    lab.add_argument("--temperature", type=float, default=0.5,
                     help="stockfish only: softmax temperature in pawns that turns per-move scores into probabilities (default 0.5, provisional)")
    lab.add_argument("--engines", type=int, default=1,
                     help="stockfish only: engine processes in this labelling process (one search thread each). Use 1 or 2 here and add --workers instead: one Python process cannot keep more than about 2 engines busy")
    lab.add_argument("--engine-option", action="append", default=[], metavar="NAME=VALUE",
                     help="stockfish only: an extra UCI option, e.g. SyzygyPath=/tb (options fixed by the adapter cannot be set)")
    lab.add_argument("--model", default="maia3-79m", help="maia3 only: model alias")
    lab.add_argument("--checkpoint", default=None, help="maia3 only: local .pt file")
    lab.add_argument("--device", default=None, help="maia3 only: cuda or cpu (default: cuda if available)")
    lab.add_argument("--cache-dir", default=None, help="maia3 only: Hugging Face cache folder")
    lab.add_argument("--local-files-only", action="store_true")
    lab.add_argument("--no-amp", action="store_true", help="maia3 only: run in float32")
    lab.add_argument("--precision", default="amp", choices=["amp", "fp16", "fp32"],
                     help="maia3 only: amp (default, autocast), fp16 (half-precision weights, checked against float32 on the first batch) or fp32")
    lab.add_argument("--slow-tokens", action="store_true",
                     help="maia3 only: build board tokens with the official per-square loop (about 100 microseconds per position) "
                          "instead of the bitboard version; use it if the start-up check reports a difference")
    lab.add_argument("--no-graph", action="store_true",
                     help="maia3 only: do not replay the model call as a CUDA graph. By default the call is captured "
                          "once at a fixed batch size (--batch-size) and replayed, which cuts the CPU time spent "
                          "launching the model; the first batch is checked against the normal model, and the run "
                          "continues without the graph if capture or the check fails")
    lab.add_argument("--graph", action="store_true", help=argparse.SUPPRESS)  # old name; the graph is now the default
    lab.add_argument("--compile", action="store_true", help="maia3 only: torch.compile the model (slow start, needs a C compiler)")
    lab.add_argument("--shard-games", type=int, default=10000)
    lab.add_argument("--chunk-games", type=int, default=64, help="games held in memory and labelled together")
    lab.add_argument("--batch-size", type=int, default=256, help="positions per model call")
    lab.add_argument("--elo-mode", default=None, help="maia3 only: game-avg (default), side, or fixed:N")
    lab.add_argument("--elo-max", type=int, default=None, help="maia3 only: cap the Elo values passed to the model")
    lab.add_argument("--min-free-gb", type=float, default=50.0, help="stop cleanly below this much free disk")
    lab.add_argument("--max-games", type=int, default=None, help="stop after this many games (pilot runs)")
    lab.add_argument("--worker", type=int, default=0,
                     help="with --workers N: this process labels shards whose index %% N equals this value")
    lab.add_argument("--workers", type=int, default=1,
                     help="number of cooperating processes (each runs the same command with its own --worker). "
                          "Leave at 1 for maia3: several copies of the model time-slice one GPU and lose about 26%% of throughput")
    lab.add_argument("--inflight", type=int, default=8,
                     help="model calls kept in flight so input preparation, label building and game replay run while the GPU works (default 8, 1 = no overlap)")
    lab.add_argument("--best-value", default="root", choices=["root", "exact"],
                     help="root (default): write no separate best-move value, Stage B uses the root value for best_q/best_d "
                          "(what lc0 training reads; about 1.4x faster). exact: one extra model call per position "
                          "where the model's top move differs from the played move")
    lab.add_argument("--no-best-eval", action="store_true", help=argparse.SUPPRESS)  # old name for --best-value root
    return ap


def parse_engine_options(ap: argparse.ArgumentParser, items) -> dict:
    """NAME=VALUE strings from --engine-option as a dict; a malformed item is a command line error."""
    options = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name:
            ap.error(f"--engine-option expects NAME=VALUE, got {item!r}")
        options[name] = value
    return options


def resolve_elo_mode(ap: argparse.ArgumentParser, args) -> None:
    """Set args.elo_mode: the user's choice for maia3 (default game-avg), fixed:0 for engines that take no rating."""
    if args.adapter != "maia3":
        # fixed:0 also keeps games with a missing Elo from being skipped
        if args.elo_mode is not None or args.elo_max is not None:
            ap.error("--elo-mode and --elo-max apply to the maia3 adapter only")
        args.elo_mode = "fixed:0"
    elif args.elo_mode is None:
        args.elo_mode = "game-avg"
    parse_mode(args.elo_mode)  # fail early on a bad value


def check_arguments(ap: argparse.ArgumentParser, args) -> dict:
    """Reject bad or inconsistent options (a command line error), fill in the Elo mode, and return the parsed --engine-option dict."""
    resolve_elo_mode(ap, args)
    if args.engines < 1:
        ap.error("--engines must be at least 1")
    if args.adapter == "lc0-bindings" and not args.weights:
        ap.error(f"--weights is required with --adapter {args.adapter}")
    if args.depth < 1:
        ap.error("--depth must be at least 1")
    if args.temperature <= 0:
        ap.error("--temperature must be positive")
    engine_options = parse_engine_options(ap, args.engine_option)
    if engine_options and args.adapter != "stockfish":
        ap.error("--engine-option applies to the stockfish adapter only")
    if not 0 <= args.worker < args.workers:
        ap.error("--worker must be between 0 and --workers - 1")
    if args.inflight < 1:
        ap.error("--inflight must be at least 1")
    if args.workers > 1 and args.adapter == "maia3":
        print("note: --workers > 1 puts several copies of the model on one GPU, which costs about 26% of throughput "
              "against one process (measured 2026-12-22). One process with --inflight 8 is faster.", file=sys.stderr)
    return engine_options


def adapter_options(args, engine_options: dict) -> dict:
    """The keyword arguments make_adapter needs for the chosen adapter."""
    if args.adapter == "maia3":
        return dict(model=args.model, device=args.device, checkpoint=args.checkpoint,
                    cache_dir=args.cache_dir, local_files_only=args.local_files_only,
                    use_amp=not args.no_amp, precision=args.precision,
                    compile_model=args.compile, fast_tokens=not args.slow_tokens,
                    graph=not args.no_graph, graph_batch=args.batch_size)
    if args.adapter == "lc0-bindings":
        return dict(weights=args.weights, backend=args.backend)
    if args.adapter == "stockfish":
        return dict(depth=args.depth, temperature=args.temperature, engine=args.engine or "stockfish", engines=args.engines,
                    extra_options=engine_options)
    raise ValueError(f"unknown adapter {args.adapter!r}")


def main(argv=None, adapter=None) -> int:
    """`adapter` lets a test pass an engine object in; the command line only knows the names in make_adapter."""
    ap = build_parser()
    args = ap.parse_args(argv)
    engine_options = check_arguments(ap, args)
    if adapter is None:
        try:
            adapter = make_adapter(args.adapter, **adapter_options(args, engine_options))
        except (EngineError, EngineOutputError) as err:
            print(f"error: {err}", file=sys.stderr)
            return 1
    cfg = Config(pgn=args.pgn, out=args.out, shard_games=args.shard_games, chunk_games=args.chunk_games,
                 batch_size=args.batch_size, elo_mode=args.elo_mode, elo_max=args.elo_max,
                 min_free_gb=args.min_free_gb, max_games=args.max_games, best_eval=(args.best_value == "exact" and not args.no_best_eval),
                 worker=args.worker, workers=args.workers, inflight=args.inflight)
    try:
        return run(cfg, adapter)
    finally:
        adapter.close()


if __name__ == "__main__":
    sys.exit(main())
