"""Model A preserves every node's in/out degree, but not mutual-pair counts.

Berger & Müller-Hannemann (2009), https://arxiv.org/abs/0912.0685.
"""

import random
import time
from collections.abc import Callable
from typing import Any

MIN_MOVE_EDGES = 2


def directed_move(
    edges: list[tuple[int, int]],
    edge_index: dict[tuple[int, int], int],
    rng: random.Random,
    extra_reject: Callable[[int, int], bool] | None = None,
) -> str:
    """Perform one lazy directed move in place.

    Args:
        edges: Simple directed edge list; modified only for an accepted move.
        edge_index: Map from each edge to its index in edges; updated in place.
        rng: Random generator used to select the ordered pair of edges.
        extra_reject: Optional predicate rejecting any proposed new edge.

    Returns:
        The move outcome: swap, triangle, reject_selfloop, reject_multiedge,
        or reject_extra.

    Reuse for model B:
        To enforce a merge rule, reject an edge if either direction is already
        linked in M or O. Given sets of directed edges M and O, for example::

            def reject(u, v):
                return ((u, v) in M or (v, u) in M
                        or (u, v) in O or (v, u) in O)
    """
    m = len(edges)
    if m < MIN_MOVE_EDGES:
        raise ValueError("A directed move requires at least two edges")

    # Ordered edge pairs give symmetric proposals.
    i = rng.randrange(m)
    j = rng.randrange(m - 1)
    if j >= i:
        j += 1
    a, b = edges[i]
    c, d = edges[j]

    if b == c:
        x, y, z = a, b, d
    elif d == a:
        x, y, z = c, a, b
    else:
        x = y = z = a

    # Swaps alone cannot reverse a 3-cycle; reversal makes the chain irreducible.
    if x != y and y != z and z != x and (z, x) in edge_index:
        old_edges = ((x, y), (y, z), (z, x))
        new_edges = ((y, x), (z, y), (x, z))
        # Rejections leave the state unchanged, preserving the uniform law.
        if any(edge in edge_index for edge in new_edges):
            return "reject_multiedge"
        if extra_reject is not None and any(extra_reject(u, v) for u, v in new_edges):
            return "reject_extra"
        positions = [edge_index[edge] for edge in old_edges]
        for edge in old_edges:
            del edge_index[edge]
        for position, edge in zip(positions, new_edges):
            edges[position] = edge
            edge_index[edge] = position
        return "triangle"

    if a == d or c == b:
        return "reject_selfloop"
    first, second = (a, d), (c, b)
    if first in edge_index or second in edge_index:
        return "reject_multiedge"
    if extra_reject is not None and (extra_reject(a, d) or extra_reject(c, b)):
        return "reject_extra"
    del edge_index[(a, b)]
    del edge_index[(c, d)]
    edges[i], edges[j] = first, second
    edge_index[first], edge_index[second] = i, j
    return "swap"


def randomize_model_a(
    edges: list[tuple[int, int]],
    n_steps: int,
    seed: int,
    extra_reject: Callable[[int, int], bool] | None = None,
    track_every: int | None = None,
    track_fn: Callable[[list[tuple[int, int]]], object] | None = None,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Run the lazy chain of Berger and Müller-Hannemann (2009).

    Args:
        edges: Simple directed input graph, which is not modified.
        n_steps: Number of proposals, including rejected moves.
        seed: Seed for the local random generator.
        extra_reject: Optional predicate rejecting proposed new edges.
        track_every: Optional positive interval at which to record the graph.
        track_fn: Function evaluated at step zero and each tracking interval.

    Returns:
        The randomized edge list and a dictionary with outcome counts,
        acceptance_rate, elapsed_seconds, and optionally the trace.
    """
    if n_steps < 0:
        raise ValueError("n_steps must be nonnegative")
    if n_steps and len(edges) < MIN_MOVE_EDGES:
        raise ValueError("At least two edges are required for a move")
    if track_every is not None and (track_every <= 0 or track_fn is None):
        raise ValueError("Tracking requires a positive interval and track_fn")

    new_edges = edges.copy()
    edge_index = {edge: i for i, edge in enumerate(new_edges)}
    if len(edge_index) != len(new_edges):
        raise ValueError("The input graph must not contain duplicate edges")
    if any(u == v for u, v in new_edges):
        raise ValueError("The input graph must not contain self-loops")

    rng = random.Random(seed)
    stats: dict[str, Any] = {
        "swap": 0,
        "triangle": 0,
        "reject_selfloop": 0,
        "reject_multiedge": 0,
        "reject_extra": 0,
    }
    trace: list[tuple[int, object]] = []
    start = time.perf_counter()
    if track_every is not None and track_fn is not None:
        trace.append((0, track_fn(new_edges)))
    for step in range(1, n_steps + 1):
        outcome = directed_move(new_edges, edge_index, rng, extra_reject)
        stats[outcome] += 1
        if track_every is not None and step % track_every == 0:
            assert track_fn is not None
            trace.append((step, track_fn(new_edges)))
    elapsed = time.perf_counter() - start
    stats["acceptance_rate"] = (
        (stats["swap"] + stats["triangle"]) / n_steps if n_steps else 0.0
    )
    stats["elapsed_seconds"] = elapsed
    if track_every is not None:
        stats["trace"] = trace
    return new_edges, stats
