"""Run manifest: `manifest.json` in the shard folder records what the shards were made from.

A run into a folder that already has a manifest must match it on every key in MATCH_KEYS, otherwise finished shards
would be mixed with labels made under other settings. A folder with shard files and no manifest (an older run) is
refused for the same reason. Informational keys are written but never compared.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, List, Optional

from .shards import list_shards

MANIFEST_NAME = "manifest.json"
MANIFEST_VERSION = 1
MATCH_KEYS = ("pgn_size", "adapter", "identity", "elo_mode", "elo_max", "best_value", "shard_games", "max_games")


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build(cfg, adapter) -> Dict:
    return {
        "manifest": MANIFEST_VERSION,
        "pgn_size": os.path.getsize(cfg.pgn),
        "adapter": adapter.name,
        "identity": adapter.identity(),
        "elo_mode": cfg.elo_mode,
        "elo_max": cfg.elo_max,
        "best_value": "exact" if cfg.best_eval else "root",
        "shard_games": cfg.shard_games,
        "max_games": cfg.max_games,
        # informational, not compared
        "pgn": os.path.basename(cfg.pgn),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "batch_size": cfg.batch_size,
    }


def _load(path: str) -> Optional[Dict]:
    """Read the manifest; a second process may be writing it at this moment, so retry a few times."""
    for _ in range(20):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (ValueError, FileNotFoundError):
            time.sleep(0.1)
    return None


def check_or_create(folder: str, wanted: Dict) -> List[str]:
    """Create the manifest, or compare with the one already there. Returns problems; an empty list means go ahead."""
    path = os.path.join(folder, MANIFEST_NAME)
    if not os.path.exists(path):
        shards = list_shards(folder)
        if shards:
            return [f"{folder} holds {len(shards)} shard file(s) but no {MANIFEST_NAME}, so they come from an older run "
                    f"and cannot be checked against this one. Use a new --out folder."]
        try:   # exclusive create: when several workers start together, one writes and the others compare
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(wanted, f, indent=1)
            return []
    have = _load(path)
    if have is None:
        return [f"{path} cannot be read"]
    problems = []
    for key in MATCH_KEYS:
        if have.get(key) != wanted.get(key):
            problems.append(f"{key}: folder has {have.get(key)!r}, this run has {wanted.get(key)!r}")
    if problems:
        problems.insert(0, f"{folder} was made under different settings ({MANIFEST_NAME}). Use a new --out folder, "
                           f"or run again with the old settings.")
    return problems
