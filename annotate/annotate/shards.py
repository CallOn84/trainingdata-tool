"""Annotation shard file format v1: per-ply annotations, independent of which engine made them.

File header (16 bytes, little endian):
    magic "TSC1", u8 version (1), u8 reserved, u16 reserved, u32 first_game, u32 game_count

Game record:
    u32 game_ordinal, u32 ply_count, u64 move_hash, then ply_count ply records

Ply record:
    u8 groups
        bit0 (1)  policy       bit1 (2)  root value      bit2 (4)  played value
        bit3 (8)  best_idx     bit4 (16) best value
    then, in this order, for each set bit:
        root:      3 x f32 (win, draw, loss), side to move's point of view
        played:    3 x f32, side to move's point of view, after the played move
        best_idx:  u16 lc0 policy index
        best:      3 x f32, side to move's point of view, after the best move
        policy:    u8 n, then n x (u16 lc0 index, f16 probability), legal moves only, sum 1

A game with no record, or a ply with groups == 0, means "use the tool's fallback".
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass, field
from typing import Iterator, Optional, Sequence

import numpy as np

MAGIC = b"TSC1"
VERSION = 1

SHARD_PREFIX = "annotate_"
# Shards written by earlier versions of this package start with "eval_"; they are still recognised.
_SHARD_NAME = re.compile(r"^(?:annotate|eval)_\d{9}\.bin$")


def shard_name(first_game: int) -> str:
    return f"{SHARD_PREFIX}{first_game:09d}.bin"


def list_shards(folder: str) -> list:
    """Paths of finished shard files in `folder`, in game order. Unfinished .tmp files and .stats.json files
    are not shards."""
    return [os.path.join(folder, n) for n in sorted(os.listdir(folder)) if _SHARD_NAME.match(n)]

G_POLICY = 1
G_ROOT = 2
G_PLAYED = 4
G_BEST_IDX = 8
G_BEST = 16

_HEADER = struct.Struct("<4sBBHII")
_GAME = struct.Struct("<IIQ")
_WDL = struct.Struct("<3f")
_POLICY_DTYPE = np.dtype([("idx", "<u2"), ("p", "<f2")])

WDL = tuple  # (win, draw, loss)


def valid_wdl(wdl: Optional[Sequence[float]], tol: float = 2e-3) -> bool:
    if wdl is None or len(wdl) != 3:
        return False
    w, d, l = wdl
    if min(w, d, l) < -tol:
        return False
    return abs(w + d + l - 1.0) <= tol


@dataclass
class PlyAnnotation:
    policy: Optional[list] = None  # list of (lc0_index, probability)
    root: Optional[WDL] = None
    played: Optional[WDL] = None
    best_idx: Optional[int] = None
    best: Optional[WDL] = None

    @property
    def groups(self) -> int:
        g = 0
        if self.policy:
            g |= G_POLICY
        if self.root is not None:
            g |= G_ROOT
        if self.played is not None:
            g |= G_PLAYED
        if self.best_idx is not None:
            g |= G_BEST_IDX
        if self.best is not None:
            g |= G_BEST
        return g


@dataclass
class GameAnnotations:
    ordinal: int
    move_hash: int
    plies: list = field(default_factory=list)  # list[PlyAnnotation]


def pack_ply(ply: PlyAnnotation) -> bytes:
    groups = ply.groups
    out = [bytes([groups])]
    if groups & G_ROOT:
        out.append(_WDL.pack(*ply.root))
    if groups & G_PLAYED:
        out.append(_WDL.pack(*ply.played))
    if groups & G_BEST_IDX:
        out.append(struct.pack("<H", ply.best_idx))
    if groups & G_BEST:
        out.append(_WDL.pack(*ply.best))
    if groups & G_POLICY:
        entries = sorted(ply.policy)
        if len(entries) > 255:
            raise ValueError("a position cannot have more than 255 legal moves")
        arr = np.empty(len(entries), dtype=_POLICY_DTYPE)
        arr["idx"] = [e[0] for e in entries]
        arr["p"] = [e[1] for e in entries]
        out.append(bytes([len(entries)]))
        out.append(arr.tobytes())
    return b"".join(out)


class ShardWriter:
    """Writes to `<path>.tmp` and renames to `path` on close, so a stopped run never leaves a shard
    that looks complete."""

    def __init__(self, path: str, first_game: int):
        self.path = path
        self.first_game = first_game
        self.game_count = 0
        self._tmp = path + ".tmp"
        self._f = open(self._tmp, "wb")
        self._f.write(_HEADER.pack(MAGIC, VERSION, 0, 0, first_game, 0))

    def write_game(self, game: GameAnnotations) -> None:
        self._f.write(_GAME.pack(game.ordinal, len(game.plies), game.move_hash))
        for ply in game.plies:
            self._f.write(pack_ply(ply))
        self.game_count += 1

    def close(self) -> None:
        self._f.seek(0)
        self._f.write(_HEADER.pack(MAGIC, VERSION, 0, 0, self.first_game, self.game_count))
        self._f.flush()
        os.fsync(self._f.fileno())
        self._f.close()
        os.replace(self._tmp, self.path)

    def abort(self) -> None:
        self._f.close()
        try:
            os.remove(self._tmp)
        except OSError:
            pass


def read_shard(path: str) -> Iterator[GameAnnotations]:
    with open(path, "rb") as f:
        data = f.read()
    magic, version, _r1, _r2, first_game, game_count = _HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION:
        raise ValueError(f"{path}: not a v{VERSION} shard file")
    pos = _HEADER.size
    for _ in range(game_count):
        ordinal, ply_count, move_hash = _GAME.unpack_from(data, pos)
        pos += _GAME.size
        plies = []
        for _p in range(ply_count):
            groups = data[pos]
            pos += 1
            ply = PlyAnnotation()
            if groups & G_ROOT:
                ply.root = _WDL.unpack_from(data, pos)
                pos += _WDL.size
            if groups & G_PLAYED:
                ply.played = _WDL.unpack_from(data, pos)
                pos += _WDL.size
            if groups & G_BEST_IDX:
                (ply.best_idx,) = struct.unpack_from("<H", data, pos)
                pos += 2
            if groups & G_BEST:
                ply.best = _WDL.unpack_from(data, pos)
                pos += _WDL.size
            if groups & G_POLICY:
                n = data[pos]
                pos += 1
                arr = np.frombuffer(data, dtype=_POLICY_DTYPE, count=n, offset=pos)
                pos += n * _POLICY_DTYPE.itemsize
                ply.policy = [(int(i), float(p)) for i, p in zip(arr["idx"], arr["p"])]
            plies.append(ply)
        yield GameAnnotations(ordinal, move_hash, plies)
    if pos != len(data):
        raise ValueError(f"{path}: {len(data) - pos} trailing bytes")
