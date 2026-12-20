"""Correctness checks on tiny problems where brute force is feasible."""

from itertools import combinations, product

import numpy as np
import pytest

from quantizers import (
    AdditiveQuantizer,
    ProductQuantizer,
    Quantizer,
    TreeQuantizer,
    squared_errors,
)


N_CODEBOOKS = 3
CODEBOOK_SIZE = 4
DIM = 6


@pytest.fixture
def data() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal((300, DIM))


def brute_force_errors(quantizer: Quantizer, x: np.ndarray) -> np.ndarray:
    """Smallest reconstruction error of every vector over all K^M codes."""
    all_codes = np.array(list(product(range(quantizer.codebook_size),
                                      repeat=quantizer.n_codebooks)))
    reconstructions = quantizer.decode(all_codes)
    distances = ((x[:, None, :] - reconstructions[None]) ** 2).sum(axis=2)
    return distances.min(axis=1)


def test_product_quantizer_is_exact_and_block_sparse(data: np.ndarray):
    pq = ProductQuantizer(N_CODEBOOKS, CODEBOOK_SIZE).fit(data)
    errors = squared_errors(data, pq.decode(pq.encode(data)))
    np.testing.assert_allclose(errors, brute_force_errors(pq, data))
    width = DIM // N_CODEBOOKS
    for m in range(N_CODEBOOKS):
        outside = np.ones(DIM, dtype=bool)
        outside[m * width:(m + 1) * width] = False
        assert np.all(pq.codebooks[m][:, outside] == 0)


def test_beam_search_with_wide_beam_is_exact(data: np.ndarray):
    # 64 hypotheses are more than all 48 pairs of codewords from two
    # different codebooks, so nothing is pruned and the search is exhaustive.
    aq = AdditiveQuantizer(N_CODEBOOKS, CODEBOOK_SIZE, beam_width=64,
                           n_iterations=3).fit(data)
    errors = squared_errors(data, aq.decode(aq.encode(data)))
    np.testing.assert_allclose(errors, brute_force_errors(aq, data))


def test_narrow_beam_returns_valid_codes(data: np.ndarray):
    aq = AdditiveQuantizer(N_CODEBOOKS, CODEBOOK_SIZE, beam_width=2,
                           n_iterations=2).fit(data)
    codes = aq.encode(data)
    assert codes.shape == (data.shape[0], N_CODEBOOKS)
    assert codes.min() >= 0 and codes.max() < CODEBOOK_SIZE


def test_tree_encoding_is_exact():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((400, 8))
    tq = TreeQuantizer(4, CODEBOOK_SIZE, n_iterations=3).fit(x)
    errors = squared_errors(x, tq.decode(tq.encode(x)))
    np.testing.assert_allclose(errors, brute_force_errors(tq, x))


def test_tree_codebooks_follow_the_tree():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((400, 8))
    tq = TreeQuantizer(4, CODEBOOK_SIZE, n_iterations=2).fit(x)
    assert len(tq.tree_edges) == 3
    for m in range(4):
        incident = [e for e, edge in enumerate(tq.tree_edges) if m in edge]
        outside = ~np.isin(tq.dimension_edges, incident)
        assert np.all(tq.codebooks[m][:, outside] == 0)
    # Codewords of codebooks that are not adjacent in the tree are orthogonal.
    for m, n in combinations(range(4), 2):
        if (m, n) not in tq.tree_edges:
            assert np.allclose(tq.codebooks[m] @ tq.codebooks[n].T, 0)


def test_tree_ilp_matches_enumeration():
    rng = np.random.default_rng(3)
    n_codebooks, dim = 5, 7
    pairs = list(combinations(range(n_codebooks), 2))
    costs = rng.random((len(pairs), dim))
    tq = TreeQuantizer(n_codebooks, CODEBOOK_SIZE, ilp_gap=0.0)
    tree = tq._solve_tree_ilp(costs, pairs)
    best = np.inf
    for subset in combinations(range(len(pairs)), n_codebooks - 1):
        if _is_spanning_tree([pairs[p] for p in subset], n_codebooks):
            best = min(best, costs[list(subset)].min(axis=0).sum())
    assert costs[tree].min(axis=0).sum() == pytest.approx(best)


@pytest.mark.parametrize("quantizer_class",
                         [AdditiveQuantizer, TreeQuantizer])
def test_training_error_never_grows_and_beats_pq(
    data: np.ndarray,
    quantizer_class: type,
):
    quantizer = quantizer_class(N_CODEBOOKS, CODEBOOK_SIZE,
                                n_iterations=4).fit(data)
    history = np.array(quantizer.train_history)
    assert np.all(np.diff(history) <= 1e-9 * history[0])
    pq = ProductQuantizer(N_CODEBOOKS, CODEBOOK_SIZE).fit(data)
    assert history[-1] <= pq.train_history[0] + 1e-9


def _is_spanning_tree(edges: list[tuple[int, int]], n_vertices: int) -> bool:
    reached = {0}
    changed = True
    while changed:
        changed = False
        for m, n in edges:
            if (m in reached) != (n in reached):
                reached.update((m, n))
                changed = True
    return len(reached) == n_vertices
