"""Stage A driver: replays PGN games, asks an engine layer about every position, writes annotation shards.

The driver owns everything that is not engine specific: replaying games, building the 8-board
history, choosing the Elo inputs, mapping moves to lc0 policy indices, deriving the played-move and
best-move values, shard files, resume and the free-disk check.

Exit codes: 0 done, 3 stopped below --min-free-gb, 4 stopped because the shard folder was made under other
settings (see manifest.py).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import chess
import chess.pgn

from . import manifest
from .layers.base import EngineLayer, Evaluation, Position
from .elo import elo_pair, parse_elo
from .moves import fnv1a64, lc0_index
from .shards import GameAnnotations, PlyAnnotation, ShardWriter, shard_name, valid_wdl

WDL = Tuple[float, float, float]

PROGRESS_SECONDS = 10.0   # one progress line at most this often (fixed, not an option)


@dataclass
class Config:
    pgn: str
    out: str
    shard_games: int = 10000
    chunk_games: int = 64
    batch_size: int = 256
    elo_mode: str = "game-avg"
    elo_max: Optional[int] = None
    min_free_gb: float = 50.0
    max_games: Optional[int] = None
    best_eval: bool = True
    quiet: bool = False
    worker: int = 0       # this process handles shards whose index % workers == worker
    workers: int = 1
    inflight: int = 8     # model calls started but not yet collected (see _Overlap)


@dataclass
class GameData:
    ordinal: int
    boards: List[chess.Board]      # n + 1 positions; boards[i] is before move i
    moves: List[chess.Move]
    lc0_idx: List[int]
    result: Optional[str]
    elos: List[Tuple[int, int]]    # (self_elo, oppo_elo) for the side to move at each ply
    avg_elo: int


@dataclass
class Stats:
    games_annotated: int = 0
    games_skipped: int = 0
    positions: int = 0
    policies_seen: int = 0
    top1: Dict[int, List[int]] = field(default_factory=dict)  # Elo bucket -> [positions, matches]

    def add_top1(self, avg_elo: int, hit: bool) -> None:
        bucket = (avg_elo // 100) * 100
        row = self.top1.setdefault(bucket, [0, 0])
        row[0] += 1
        row[1] += int(hit)


def swap(wdl: WDL) -> WDL:
    return (wdl[2], wdl[1], wdl[0])


def result_wdl(result: Optional[str], mover_is_white: bool) -> Optional[WDL]:
    if result == "1-0":
        return (1.0, 0.0, 0.0) if mover_is_white else (0.0, 0.0, 1.0)
    if result == "0-1":
        return (0.0, 0.0, 1.0) if mover_is_white else (1.0, 0.0, 0.0)
    if result == "1/2-1/2":
        return (0.0, 1.0, 0.0)
    return None


def build_game(ordinal: int, game: chess.pgn.Game, cfg: Config) -> Optional[GameData]:
    """Replay a parsed PGN game. Returns None when the game cannot be annotated."""
    if game.errors:
        return None
    variant = game.headers.get("Variant", "Standard")
    if variant.lower() not in ("standard", "chess", "from position", ""):
        return None
    try:
        board = game.board()
    except ValueError:
        return None
    if board.chess960:
        return None
    white = parse_elo(game.headers.get("WhiteElo"))
    black = parse_elo(game.headers.get("BlackElo"))
    boards = [board.copy(stack=False)]
    moves, indices, elos = [], [], []
    for move in game.mainline_moves():
        pair = elo_pair(white, black, board.turn == chess.WHITE, cfg.elo_mode, cfg.elo_max)
        if pair is None:
            return None
        try:
            indices.append(lc0_index(board, move))
        except KeyError:
            return None
        elos.append(pair)
        moves.append(move)
        board.push(move)
        boards.append(board.copy(stack=False))
    if not moves:
        return None
    avg = int(round(((white or 0) + (black or 0)) / 2)) if white and black else elos[0][0]
    result = game.headers.get("Result")
    return GameData(ordinal, boards, moves, indices, result, elos, avg)


def evaluate_in_batches(layer: EngineLayer, positions: List[Position], batch_size: int,
                        depth: int = 4) -> List[Evaluation]:
    """Evaluate in batches, keeping up to `depth` calls in flight (a layer without async support just runs them in turn)."""
    out: List[Evaluation] = []
    handles: deque = deque()
    for start in range(0, len(positions), batch_size):
        handles.append(layer.submit(positions[start:start + batch_size]))
        if len(handles) >= depth:
            out.extend(layer.collect(handles.popleft()))
    while handles:
        out.extend(layer.collect(handles.popleft()))
    return out


def policy_to_lc0(board: chess.Board, policy: Dict[chess.Move, float], check: bool = False):
    """Map a layer policy (chess.Move -> probability, legal moves only) to lc0 indices.

    Returns (entries, best_move) or (None, None) when the policy carries no probability mass.
    Probabilities are renormalised. Ties for best go to the lower lc0 index. With check=True the
    keys are compared with the board's legal moves (the layer contract), which costs one extra
    legal-move generation, so the driver does it for the first 200 positions and then 1 in 100.
    """
    if check and set(policy) != set(board.legal_moves):
        raise RuntimeError(f"layer policy keys differ from the legal moves in {board.fen()}")
    entries: Dict[int, float] = {}
    best_move, best_p, best_idx = None, -1.0, 1 << 30
    for move, p in policy.items():
        p = p if p > 0.0 else 0.0
        idx = lc0_index(board, move)
        entries[idx] = entries.get(idx, 0.0) + p
        if p > best_p or (p == best_p and idx < best_idx):
            best_move, best_p, best_idx = move, p, idx
    total = sum(entries.values())
    if total <= 0.0 or best_move is None:
        return None, None
    return sorted((i, p / total) for i, p in entries.items()), best_move


def chunk_positions(games: List[GameData]) -> List[Position]:
    """Every position the games actually reached, in game order."""
    positions: List[Position] = []
    for g in games:
        for i in range(len(g.moves)):
            self_elo, oppo_elo = g.elos[i]
            positions.append(Position(g.boards[i], g.boards[max(0, i - 7):i + 1], self_elo, oppo_elo,
                                      g.moves[max(0, i - 7):i]))
    return positions


def finish_chunk(games: List[GameData], evals: List[Evaluation], layer: EngineLayer, cfg: Config,
                 stats: Stats) -> List[GameAnnotations]:
    """Turn the engine's answers for chunk_positions(games) into annotations."""
    caps = layer.capabilities()
    want_policy = "policy" in caps
    want_value = "value" in caps

    annotations: List[List[PlyAnnotation]] = []
    best_moves: List[List[Optional[chess.Move]]] = []
    roots: List[List[Optional[WDL]]] = []
    k = 0
    for g in games:
        g_notes, g_best, g_roots = [], [], []
        for i in range(len(g.moves)):
            ev = evals[k]
            k += 1
            note = PlyAnnotation()
            best = None
            if want_policy and ev.policy is not None:
                stats.policies_seen += 1
                check = stats.policies_seen <= 200 or stats.policies_seen % 100 == 0
                entries, best = policy_to_lc0(g.boards[i], ev.policy, check)
                if entries is not None:
                    note.policy = entries
                    note.best_idx = lc0_index(g.boards[i], best)
                    stats.add_top1(g.avg_elo, best == g.moves[i])
            root = ev.wdl if (want_value and valid_wdl(ev.wdl)) else None
            note.root = root
            g_notes.append(note)
            g_best.append(best)
            g_roots.append(root)
        annotations.append(g_notes)
        best_moves.append(g_best)
        roots.append(g_roots)

    # Played-move value: the next position's root value seen from the other side.
    if want_value:
        for gi, g in enumerate(games):
            n = len(g.moves)
            for i in range(n):
                if i + 1 < n:
                    nxt = roots[gi][i + 1]
                    annotations[gi][i].played = swap(nxt) if nxt is not None else None
                else:
                    annotations[gi][i].played = result_wdl(g.result, g.boards[i].turn == chess.WHITE)

    # Phase 2: value after the model's best move, when that move differs from the played one.
    if want_value and want_policy and cfg.best_eval:
        pending: List[Tuple[int, int]] = []
        child_positions: List[Position] = []
        for gi, g in enumerate(games):
            for i in range(len(g.moves)):
                best = best_moves[gi][i]
                if best is None:
                    continue
                note = annotations[gi][i]
                if best == g.moves[i]:
                    note.best = note.played
                    continue
                child = g.boards[i].copy(stack=False)
                child.push(best)
                if child.is_checkmate():
                    note.best = (1.0, 0.0, 0.0)
                elif child.is_stalemate() or child.is_insufficient_material():
                    note.best = (0.0, 1.0, 0.0)
                else:
                    self_elo, oppo_elo = g.elos[i]
                    history = list(g.boards[max(0, i - 6):i + 1]) + [child]
                    child_moves = list(g.moves[max(0, i - 6):i]) + [best]
                    child_positions.append(Position(child, history, oppo_elo, self_elo, child_moves))
                    pending.append((gi, i))
        child_evals = evaluate_in_batches(layer, child_positions, cfg.batch_size, cfg.inflight)
        for (gi, i), ev in zip(pending, child_evals):
            if valid_wdl(ev.wdl):
                annotations[gi][i].best = swap(ev.wdl)

    out = []
    for gi, g in enumerate(games):
        out.append(GameAnnotations(g.ordinal, fnv1a64(g.lc0_idx), annotations[gi]))
        stats.positions += len(g.moves)
    return out


def _free_gb(path: str) -> float:
    return shutil.disk_usage(path).free / 1e9


def _read_games(handle, count: int, first_ordinal: int):
    """Yield (ordinal, game or None) for up to `count` games."""
    for n in range(count):
        game = chess.pgn.read_game(handle)
        if game is None:
            return
        yield first_ordinal + n, game


def _skip_games(handle, count: int) -> int:
    skipped = 0
    for _ in range(count):
        if not chess.pgn.skip_game(handle):
            break
        skipped += 1
    return skipped


class _TimedLayer(EngineLayer):
    """Wraps a layer and records the wall time spent inside evaluate()."""

    def __init__(self, inner: EngineLayer):
        self.inner = inner
        self.name = inner.name
        self.seconds = 0.0
        self.calls = 0
        self.evaluated = 0

    def capabilities(self):
        return self.inner.capabilities()

    def evaluate(self, batch):
        t0 = time.perf_counter()
        out = self.inner.evaluate(batch)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        self.evaluated += len(batch)
        return out

    def submit(self, batch):
        t0 = time.perf_counter()
        handle = self.inner.submit(batch)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        self.evaluated += len(batch)
        return handle

    def collect(self, handle):
        t0 = time.perf_counter()
        out = self.inner.collect(handle)
        self.seconds += time.perf_counter() - t0
        return out

    def timing(self):
        return self.inner.timing()

    def identity(self):
        return self.inner.identity()

    def close(self):
        self.inner.close()


class _Job:
    __slots__ = ("games", "positions", "evals", "pending")

    def __init__(self, games, positions, batches):
        self.games = games
        self.positions = positions
        self.evals: List[Evaluation] = []
        self.pending = batches      # model calls of this chunk not yet collected


class _Overlap:
    """Keeps up to `cfg.inflight` model calls in flight, across chunk boundaries.

    While the engine works on earlier batches this thread prepares the next batch, finishes the annotations of a
    completed chunk and reads and replays the games of the next one. Chunks finish in order, so the writer
    sees games in order and output is the same as with inflight 1. Everything runs in one thread."""

    def __init__(self, layer, cfg, stats, emit):
        self.layer, self.cfg, self.stats, self.emit = layer, cfg, stats, emit
        self.depth = max(1, cfg.inflight)
        self.queue: deque = deque()   # (job, handle), oldest first
        self.jobs: deque = deque()    # chunks not yet annotated

    def add(self, games: List[GameData]) -> None:
        positions = chunk_positions(games)
        size = self.cfg.batch_size
        job = _Job(games, positions, (len(positions) + size - 1) // size)
        self.jobs.append(job)
        for start in range(0, len(positions), size):
            self.queue.append((job, self.layer.submit(positions[start:start + size])))
            while len(self.queue) >= self.depth:
                self._collect_one()
        self._finish_ready()

    def drain(self) -> None:
        while self.queue:
            self._collect_one()
        self._finish_ready()

    def _collect_one(self) -> None:
        job, handle = self.queue.popleft()
        job.evals.extend(self.layer.collect(handle))
        job.pending -= 1

    def _finish_ready(self) -> None:
        while self.jobs and self.jobs[0].pending == 0:
            job = self.jobs.popleft()
            self.emit(finish_chunk(job.games, job.evals, self.layer, self.cfg, self.stats))


def run(cfg: Config, layer: EngineLayer) -> int:
    layer = _TimedLayer(layer)
    os.makedirs(cfg.out, exist_ok=True)
    stats = Stats()
    started = time.time()
    exit_code = 0

    def log(msg: str) -> None:
        if not cfg.quiet:
            print(msg, file=sys.stderr, flush=True)

    problems = manifest.check_or_create(cfg.out, manifest.build(cfg, layer))
    if problems:
        for line in problems:
            print(f"stopping: {line}", file=sys.stderr, flush=True)
        return 4
    # trainingdata-tool waits for this file before it reads shards from the folder.
    open(os.path.join(cfg.out, "accepted"), "w").close()
    last_progress = time.time()

    with open(cfg.pgn, "r", encoding="utf-8", errors="replace") as handle:
        shard_start = 0
        while True:
            if cfg.max_games is not None and shard_start >= cfg.max_games:
                break
            path = os.path.join(cfg.out, shard_name(shard_start))
            n_games = cfg.shard_games
            if cfg.max_games is not None:
                n_games = min(n_games, cfg.max_games - shard_start)
            if (shard_start // cfg.shard_games) % cfg.workers != cfg.worker:
                skipped = _skip_games(handle, n_games)   # another worker owns this shard
                if skipped < n_games:
                    break
                shard_start += n_games
                continue
            if os.path.exists(path):
                skipped = _skip_games(handle, n_games)
                log(f"shard {shard_start}: exists, skipped {skipped} games")
                if skipped < n_games:
                    break
                shard_start += n_games
                continue
            free = _free_gb(cfg.out)
            if free < cfg.min_free_gb:
                log(f"stopping: {free:.1f} GB free is below --min-free-gb {cfg.min_free_gb}")
                exit_code = 3
                break
            writer = ShardWriter(path, shard_start)
            seen_in_shard = 0

            def emit(annotated_games, writer=writer):
                for annotated in annotated_games:
                    writer.write_game(annotated)
                    stats.games_annotated += 1

            overlap = _Overlap(layer, cfg, stats, emit)
            try:
                pending: List[Tuple[int, chess.pgn.Game]] = []
                exhausted = False
                reader = _read_games(handle, n_games, shard_start)
                while not exhausted:
                    pending.clear()
                    for item in reader:
                        pending.append(item)
                        if len(pending) >= cfg.chunk_games:
                            break
                    else:
                        exhausted = True
                    if not pending:
                        break
                    games = []
                    for ordinal, game in pending:
                        data = build_game(ordinal, game, cfg)
                        if data is None:
                            stats.games_skipped += 1
                        else:
                            games.append(data)
                    seen_in_shard += len(pending)
                    overlap.add(games)
                    if time.time() - last_progress >= PROGRESS_SECONDS:
                        last_progress = time.time()
                        rate = stats.positions / max(last_progress - started, 1e-9)
                        log(f"shard {shard_start}: {seen_in_shard}/{n_games} games, "
                            f"{stats.positions} positions, {rate:.0f} pos/s")
                overlap.drain()
            except BaseException:
                writer.abort()
                raise
            if seen_in_shard == 0:
                writer.abort()
                break
            writer.close()
            with open(path + ".stats.json", "w") as f:
                json.dump({"first_game": shard_start, "games_seen": seen_in_shard,
                           "top1_by_elo_bucket": stats.top1}, f)
            now = time.time()
            last_progress = now
            log(f"shard {shard_start} written: {seen_in_shard} games, {stats.positions} positions so far, "
                f"{stats.positions / max(now - started, 1e-9):.0f} pos/s")
            if seen_in_shard < n_games:
                break
            shard_start += n_games
    total = time.time() - started
    log(f"done: {stats.games_annotated} games annotated, {stats.games_skipped} skipped, "
        f"{stats.positions} positions in {total:.0f} s")
    if layer.calls:
        log(f"time split: engine {layer.seconds:.0f} s ({100 * layer.seconds / max(total, 1e-9):.0f}%), "
            f"driver and file work {total - layer.seconds:.0f} s; "
            f"{layer.evaluated} positions evaluated in {layer.calls} calls "
            f"({layer.evaluated / max(layer.seconds, 1e-9):.0f} evaluations/s inside the engine)")
        detail = layer.timing()
        if detail:
            log("engine detail: " + ", ".join(
                f"{k} {v:.1f}" if k.endswith("_s") else f"{k} {v}" for k, v in detail.items()))
    return exit_code
