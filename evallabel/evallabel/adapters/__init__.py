from __future__ import annotations

from .base import EngineAdapter, Evaluation, Position  # noqa: F401


def make_adapter(name: str, **options) -> EngineAdapter:
    """Create an adapter by name. Imports are lazy so an adapter's dependencies load only when used."""
    if name == "maia3":
        from .maia3 import Maia3Adapter
        return Maia3Adapter(**options)
    raise ValueError(f"unknown adapter {name!r}; available: maia3")
