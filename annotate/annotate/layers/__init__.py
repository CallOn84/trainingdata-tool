from __future__ import annotations

from .base import EngineLayer, Evaluation, Position  # noqa: F401

LAYERS = ("maia3", "lc0", "stockfish")


def make_layer(name: str, **options) -> EngineLayer:
    """Create a layer by name. Imports are lazy so a layer's dependencies load only when used."""
    if name == "maia3":
        from .maia3 import Maia3Layer
        return Maia3Layer(**options)
    if name == "lc0":
        from .lc0 import Lc0Layer
        return Lc0Layer(**options)
    if name == "stockfish":
        from .stockfish import StockfishLayer
        return StockfishLayer(**options)
    raise ValueError(f"unknown layer {name!r}; available: {', '.join(LAYERS)}")
