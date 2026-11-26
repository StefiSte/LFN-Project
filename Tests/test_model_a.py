import itertools
import random
from collections import Counter
from typing import Any

import pytest
from conftest import in_out_degrees, is_simple
from scipy.stats import chisquare

from src.null_models.model_a import directed_move, randomize_model_a


def random_graph(n: int, m: int, seed: int) -> list[tuple[int, int]]:
    possible_edges = [(u, v) for u in range(n) for v in range(n) if u != v]
    return random.Random(seed).sample(possible_edges, m)


class TestInvariants:
    def test_randomized_graph_preserves_degrees_and_index(
        self, small_digraph: list[tuple[int, int]]
    ) -> None:
        """The chain preserves simplicity, degrees, edge count, and index."""
        original = small_digraph
        m = len(original)
        original_snapshot = original.copy()
        result, stats = randomize_model_a(original, 100 * m, seed=42)

        assert original == original_snapshot
        assert len(result) == m
        assert is_simple(result)
        assert in_out_degrees(result) == in_out_degrees(original)
        assert (
            sum(
                stats[label]
                for label in (
                    "swap",
                    "triangle",
                    "reject_selfloop",
                    "reject_multiedge",
                    "reject_extra",
                )
            )
            == 100 * m
        )

        edges = original.copy()
        edge_index = {edge: i for i, edge in enumerate(edges)}
        rng = random.Random(42)
        for _ in range(100 * m):
            directed_move(edges, edge_index, rng)
        assert edges == result
        assert len(edge_index) == len(edges)
        assert all(edge_index[edge] == k for k, edge in enumerate(edges))
        print(f"\nSteps per second: {100 * m / stats['elapsed_seconds']:.0f}")

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_steps": -1},
            {"track_every": 0},
            {"track_every": 1},
        ],
    )
    def test_invalid_arguments_raise_value_error(self, kwargs: dict[str, Any]) -> None:
        """Invalid step counts and tracking settings raise ValueError."""
        parameters = {"n_steps": 1, "seed": 0}
        parameters.update(kwargs)
        with pytest.raises(ValueError):
            randomize_model_a([(0, 1), (1, 0)], **parameters)


class TestTriangleReversal:
    def test_one_and_two_steps_reverse_and_restore_cycle(self) -> None:
        """Each move reverses a three-edge directed cycle."""
        original = [(0, 1), (1, 2), (2, 0)]
        reversed_triangle = {(1, 0), (2, 1), (0, 2)}
        after_one, stats_one = randomize_model_a(original, 1, seed=0)
        after_two, stats_two = randomize_model_a(original, 2, seed=0)
        assert set(after_one) == reversed_triangle
        assert stats_one["triangle"] == 1
        assert set(after_two) == set(original)
        assert stats_two["triangle"] == 2


class TestUniformity:
    @pytest.mark.slow
    def test_reachable_realizations_are_uniformly_sampled(self) -> None:
        """Independent chains reach all realizations with a uniformity p-value above 0.01."""
        n, m = 4, 6
        arcs = [(u, v) for u in range(n) for v in range(n) if u != v]
        realizations_by_degree: dict[
            tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]],
            list[frozenset[tuple[int, int]]],
        ] = {}
        for subset_size in range(len(arcs) + 1):
            for subset in itertools.combinations(arcs, subset_size):
                realizations_by_degree.setdefault(in_out_degrees(subset), []).append(
                    frozenset(subset)
                )

        for seed in itertools.count():
            original = random_graph(n, m, seed)
            realizations = realizations_by_degree[in_out_degrees(original)]
            if len(realizations) >= 4:
                break

        counts: Counter[frozenset[tuple[int, int]]] = Counter()
        for seed in range(5000):
            result, _ = randomize_model_a(original, 100 * m, seed)
            counts[frozenset(result)] += 1

        assert set(counts) == set(realizations)
        observed = [counts[graph] for graph in realizations]
        assert chisquare(observed).pvalue > 0.01


class TestExtraRejectHook:
    def test_always_reject_hook_leaves_edges_unchanged(
        self, small_digraph: list[tuple[int, int]]
    ) -> None:
        """An always-rejecting hook prevents all accepted moves."""
        original = small_digraph
        result, stats = randomize_model_a(
            original, 1000, seed=42, extra_reject=lambda u, v: True
        )
        assert result == original
        assert stats["swap"] == stats["triangle"] == 0
        assert stats["reject_extra"] > 0

    def test_rejected_triangle_preserves_index_and_trace(self) -> None:
        """Rejected triangle moves leave both graph and index unchanged."""
        original = [(0, 1), (1, 2), (2, 0)]
        result, stats = randomize_model_a(
            original,
            5,
            seed=0,
            extra_reject=lambda u, v: True,
            track_every=2,
            track_fn=lambda edges: frozenset(edges),
        )
        assert result == original
        assert stats["trace"] == [(step, frozenset(original)) for step in (0, 2, 4)]

        index = {edge: i for i, edge in enumerate(original)}
        before_index = index.copy()
        assert directed_move(original, index, random.Random(0), lambda u, v: True) == (
            "reject_extra"
        )
        assert original == [(0, 1), (1, 2), (2, 0)]
        assert index == before_index


class TestDeterminism:
    def test_same_seed_reproduces_edges(
        self, small_digraph: list[tuple[int, int]]
    ) -> None:
        """The same seed yields the same ordered edge list."""
        first, _ = randomize_model_a(small_digraph, 1000, seed=42)
        second, _ = randomize_model_a(small_digraph, 1000, seed=42)
        assert first == second

    def test_different_seeds_produce_different_edges(
        self, small_digraph: list[tuple[int, int]]
    ) -> None:
        """Two fixed distinct seeds yield different edge sets."""
        first, _ = randomize_model_a(small_digraph, 1000, seed=42)
        second, _ = randomize_model_a(small_digraph, 1000, seed=43)
        assert set(first) != set(second)
