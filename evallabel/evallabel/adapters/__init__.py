from __future__ import annotations

from .base import EngineAdapter, Evaluation, Position  # noqa: F401

ADAPTERS = ("maia3", "lc0", "lc0-bindings", "stockfish")


def make_adapter(name: str, **options) -> EngineAdapter:
    """Create an adapter by name. Imports are lazy so an adapter's dependencies load only when used."""
    if name == "maia3":
        from .maia3 import Maia3Adapter
        return Maia3Adapter(**options)
    if name == "lc0":
        from .lc0 import Lc0Adapter
        return Lc0Adapter(**options)
    if name == "lc0-bindings":
        from .lc0_bindings import Lc0BindingsAdapter
        return Lc0BindingsAdapter(**options)
    if name == "stockfish":
        from .stockfish import StockfishAdapter
        return StockfishAdapter(**options)
    raise ValueError(f"unknown adapter {name!r}; available: {', '.join(ADAPTERS)}")
