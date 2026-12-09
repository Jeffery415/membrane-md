"""Analysis registry.

Built-in analyses are imported at the bottom of this module. Third-party ones
are found two ways, neither of which needs this package changed:

*   a module path listed under `plugins:` in the config, imported before types
    are resolved;
*   a `membranemd.analyses` entry point, for an installed package.

See `base.py` for how to write one.
"""
from __future__ import annotations

import importlib
from typing import Any

from .base import Analysis, Context, Pass

_REGISTRY: dict[str, type[Analysis]] = {}


def register(cls: type[Analysis]) -> type[Analysis]:
    """Class decorator adding an analysis to the registry."""
    if not getattr(cls, "type", ""):
        raise ValueError(f"{cls.__name__} must set a non-empty `type`")
    existing = _REGISTRY.get(cls.type)
    if existing is not None and existing is not cls:
        raise ValueError(
            f"analysis type {cls.type!r} is already registered by "
            f"{existing.__module__}.{existing.__name__}")
    _REGISTRY[cls.type] = cls
    return cls


def available() -> list[str]:
    return sorted(_REGISTRY)


def get(name: str) -> type[Analysis]:
    return _REGISTRY[name]


def load_plugins(modules: list[str] | None) -> list[str]:
    """Import plugin modules so their `@register` calls run."""
    loaded = []
    for name in modules or []:
        importlib.import_module(name)
        loaded.append(name)
    return loaded


def load_entry_points() -> list[str]:
    """Import any installed package advertising a `membranemd.analyses` group."""
    try:
        from importlib.metadata import entry_points
    except ImportError:  # pragma: no cover
        return []
    loaded = []
    try:
        eps = entry_points(group="membranemd.analyses")
    except TypeError:                     # pragma: no cover - older API
        eps = entry_points().get("membranemd.analyses", [])
    for ep in eps:
        try:
            ep.load()
            loaded.append(ep.name)
        except Exception as exc:          # a broken plugin must not be fatal
            print(f"warning: analysis plugin {ep.name!r} failed to load: {exc}")
    return loaded


def build(spec: dict[str, Any]) -> Analysis:
    """Instantiate one analysis from its config entry."""
    if "type" not in spec:
        raise KeyError(f"analysis entry has no 'type': {spec}")
    kind = spec["type"]
    if kind not in _REGISTRY:
        raise KeyError(
            f"unknown analysis type {kind!r}. Available: {available()}. "
            f"For a custom one, list its module under `plugins:` in the config.")
    return _REGISTRY[kind](spec)


# Shipped analyses. `example` is a working demonstration of the port rather
# than a measurement anyone needs; real analyses live in separate packages and
# are loaded through `plugins:` or an entry point.
from . import example  # noqa: E402,F401

__all__ = ["Analysis", "Context", "Pass", "register", "available", "get",
           "build", "load_plugins", "load_entry_points"]
