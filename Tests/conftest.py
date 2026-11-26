"""Shared fixtures and helpers for simple directed graphs."""

import random
from collections import Counter

import pytest


@pytest.fixture
def small_digraph() -> list[tuple[int, int]]:
    """Return a fixed simple digraph with 30 nodes and 120 edges."""
    arcs = [(u, v) for u in range(30) for v in range(30) if u != v]
    return random.Random(42).sample(arcs, 120)


def in_out_degrees(
    edges: list[tuple[int, int]] | tuple[tuple[int, int], ...],
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Return sparse, sorted incoming and outgoing degree sequences."""
    incoming = Counter(v for _, v in edges)
    outgoing = Counter(u for u, _ in edges)
    return tuple(sorted(incoming.items())), tuple(sorted(outgoing.items()))


def is_simple(edges: list[tuple[int, int]]) -> bool:
    """Check that the graph has neither loops nor repeated edges."""
    return len(edges) == len(set(edges)) and all(u != v for u, v in edges)
