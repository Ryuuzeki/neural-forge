"""Public API for reading and validating Neural Forge graphs."""

from .graph import GraphSpec, ResourcePolicy, ValidatedGraph, load_graph, parse_graph, validate

__all__ = [
    "GraphSpec", "ResourcePolicy", "ValidatedGraph", "compile_graph", "load_graph", "parse_graph",
    "predict", "validate",
]


def __getattr__(name: str):
    if name in {"compile_graph", "predict"}:
        from .runtime import compiler

        return getattr(compiler, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
