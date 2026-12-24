"""Elo inputs for the model, taken from the PGN headers."""

from __future__ import annotations

import re
from typing import Optional, Tuple

_NUM = re.compile(r"\d+")


def parse_elo(text: Optional[str]) -> Optional[int]:
    """'2451' -> 2451. '?', '', '-' and missing values -> None."""
    if not text:
        return None
    m = _NUM.search(text)
    if not m:
        return None
    value = int(m.group())
    return value if value > 0 else None


def parse_mode(mode: str) -> Tuple[str, Optional[int]]:
    if mode in ("game-avg", "side"):
        return mode, None
    if mode.startswith("fixed:"):
        return "fixed", int(mode.split(":", 1)[1])
    raise ValueError(f"unknown --elo-mode {mode!r} (use game-avg, side or fixed:N)")


def elo_pair(white: Optional[int], black: Optional[int], mover_is_white: bool,
             mode: str, elo_max: Optional[int] = None) -> Optional[Tuple[int, int]]:
    """Return (self_elo, oppo_elo) for the side to move, or None when the game cannot be annotated."""
    kind, fixed = parse_mode(mode)
    if kind == "fixed":
        pair = (fixed, fixed)
    else:
        if white is None or black is None:
            return None
        if kind == "game-avg":
            avg = int(round((white + black) / 2))
            pair = (avg, avg)
        else:
            pair = (white, black) if mover_is_white else (black, white)
    if elo_max is not None:
        pair = (min(pair[0], elo_max), min(pair[1], elo_max))
    return pair
