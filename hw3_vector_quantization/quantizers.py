"""Product, additive and tree quantization implemented with numpy.

All three methods encode a vector x with M codeword indices (one per
codebook) and reconstruct it as a sum of M codewords:

    x ~ c_1[i_1] + c_2[i_2] + ... + c_M[i_M].

Every codebook is stored as a dense (K, D) array, so the decoder is shared.
The methods differ only in which codeword entries may be non-zero:
    * product quantization (PQ): codebook m is non-zero only on its own
      block of D / M dimensions (blocks do not overlap);
    * additive quantization (AQ, Babenko & Lempitsky, CVPR 2014): no
      restrictions, every codebook covers all D dimensions;
    * tree quantization (TQ, Babenko & Lempitsky, CVPR 2015): codebooks are
      vertices of a tree, each dimension belongs to one tree edge and is
      covered by the two codebooks at the ends of this edge.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from itertools import combinations

import numpy as np
import scipy.linalg
import scipy.sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.cluster import KMeans


# Seed of the random multipliers used to hash codes (see _mark_duplicates).
_HASH_SEED = 20140623


def squared_errors(x: np.ndarray, x_hat: np.ndarray) -> np.ndarray:
    """Squared Euclidean reconstruction error of every vector."""
    return ((x - x_hat) ** 2).sum(axis=1)


def _batches(n_items: int, batch_size: int) -> Iterator[slice]:
    for start in range(0, n_items, batch_size):
        yield slice(start, min(start + batch_size, n_items))


class Quantizer(ABC):
    """Base class: M codebooks of K codewords, decoding by summation."""

    def __init__(
        self,
        n_codebooks: int,
        codebook_size: int = 256,
        seed: int = 0,
    ) -> None:
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.seed = seed
        # Shape (M, K, D) after fit.
        self.codebooks = np.zeros((0, 0, 0))
        # Mean squared error after every training iteration on the training
        # set and on an optional held-out set; element 0 is the initialization.
        self.train_history: list[float] = []
        self.val_history: list[float] = []

    @property
    def code_bits(self) -> int:
        """Length of the code of one vector in bits."""
        return self.n_codebooks * int(np.log2(self.codebook_size))

    @abstractmethod
    def fit(
        self,
        x: np.ndarray,
        x_val: np.ndarray | None = None,
    ) -> "Quantizer":
        """Learn codebooks on the training vectors x of shape (N, D).

        If x_val is given, its error is recorded after every iteration
        (it is never used for training).
        """

    @abstractmethod
    def encode(self, x: np.ndarray) -> np.ndarray:
        """Return codes of shape (N, M) with values in [0, K)."""

    def decode(self, codes: np.ndarray) -> np.ndarray:
        """Reconstruct vectors as sums of the selected codewords."""
        x_hat = np.zeros((codes.shape[0], self.codebooks.shape[2]))
        for m in range(self.n_codebooks):
            x_hat += self.codebooks[m, codes[:, m]]
        return x_hat

    def mse(self, x: np.ndarray, codes: np.ndarray) -> float:
        """Mean squared reconstruction error of x given its codes."""
        return float(squared_errors(x, self.decode(codes)).mean())

    def _record(
        self,
        x: np.ndarray,
        codes: np.ndarray,
        x_val: np.ndarray | None,
    ) -> None:
        self.train_history.append(self.mse(x, codes))
        if x_val is not None:
            self.val_history.append(self.mse(x_val, self.encode(x_val)))

    def _init_from_pq(
        self,
        x: np.ndarray,
        x_val: np.ndarray | None,
    ) -> np.ndarray:
        """Fit PQ, copy its codebooks and histories, return its codes of x."""
        pq = ProductQuantizer(self.n_codebooks, self.codebook_size, self.seed)
        pq.fit(x, x_val)
        self.codebooks = pq.codebooks.copy()
        self.train_history = pq.train_history.copy()
        self.val_history = pq.val_history.copy()
        return pq.encode(x)


class ProductQuantizer(Quantizer):
    """PQ: independent k-means in M disjoint blocks of dimensions."""

    def fit(
        self,
        x: np.ndarray,
        x_val: np.ndarray | None = None,
    ) -> "ProductQuantizer":
        dim = x.shape[1]
        if dim % self.n_codebooks != 0:
            raise ValueError("Dimension must be divisible by n_codebooks.")
        self.codebooks = np.zeros((self.n_codebooks, self.codebook_size, dim))
        for m, block in enumerate(self._blocks(dim)):
            kmeans = KMeans(
                n_clusters=self.codebook_size,
                n_init=1,
                random_state=self.seed + m,
            ).fit(x[:, block])
            self.codebooks[m, :, block] = kmeans.cluster_centers_
        self.train_history, self.val_history = [], []
        self._record(x, self.encode(x), x_val)
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        codes = np.empty((x.shape[0], self.n_codebooks), dtype=np.int64)
        for m, block in enumerate(self._blocks(x.shape[1])):
            centers = self.codebooks[m, :, block]
            # argmin ||x - c||^2 = argmin (||c||^2 - 2 <x, c>).
            scores = (centers ** 2).sum(axis=1) - 2 * x[:, block] @ centers.T
            codes[:, m] = scores.argmin(axis=1)
        return codes

    def _blocks(self, dim: int) -> list[slice]:
        width = dim // self.n_codebooks
        return [slice(m * width, (m + 1) * width)
                for m in range(self.n_codebooks)]


class AdditiveQuantizer(Quantizer):
    """AQ: full-dimensional codebooks, beam-search encoding.

    Training alternates two steps (as in the authors' reference code):
    codebooks are re-estimated by least squares with the codes fixed, then
    the codes are re-estimated by beam search with the codebooks fixed.
    The codebooks are initialized from PQ.
    """

    def __init__(
        self,
        n_codebooks: int,
        codebook_size: int = 256,
        seed: int = 0,
        beam_width: int = 16,
        n_iterations: int = 10,
        batch_size: int = 128,
        ridge: float = 1e-6,
    ) -> None:
        super().__init__(n_codebooks, codebook_size, seed)
        self.beam_width = beam_width
        self.n_iterations = n_iterations
        self.batch_size = batch_size
        self.ridge = ridge

    def fit(
        self,
        x: np.ndarray,
        x_val: np.ndarray | None = None,
    ) -> "AdditiveQuantizer":
        codes = self._init_from_pq(x, x_val)
        for _ in range(self.n_iterations):
            self.codebooks = self._update_codebooks(x, codes)
            codes = self._keep_better_codes(x, codes, self.encode(x))
            self._record(x, codes, x_val)
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        flat = self.codebooks.reshape(-1, x.shape[1]).astype(np.float32)
        norms = (flat ** 2).sum(axis=1)
        # cross[a, b] = 2 <c_a, c_b>: the change of the error when codeword
        # b is added to a partial sum that already contains codeword a.
        cross = 2 * flat @ flat.T
        codes = np.empty((x.shape[0], self.n_codebooks), dtype=np.int64)
        for batch in _batches(x.shape[0], self.batch_size):
            unary = norms - 2 * x[batch].astype(np.float32) @ flat.T
            codes[batch] = self._beam_search(unary, cross)
        return codes

    def _beam_search(self, unary: np.ndarray, cross: np.ndarray) -> np.ndarray:
        """Approximate minimization of ||x - sum of codewords||^2.

        unary[b, a] = ||c_a||^2 - 2 <x_b, c_a> for every codeword a of every
        codebook. The score of a hypothesis is ||x - partial sum||^2 - ||x||^2.
        Each step adds one codeword from a codebook the hypothesis does not use
        yet and keeps the beam_width best distinct hypotheses.
        """
        n_points, n_words = unary.shape
        n_codebooks, size = self.n_codebooks, self.codebook_size
        width = min(self.beam_width, n_words)
        rows = np.arange(n_points)[:, None]

        # Step 1: the best single codewords.
        words = np.argsort(unary, axis=1)[:, :width]
        scores = np.take_along_axis(unary, words, axis=1)
        codes = np.full((n_points, width, n_codebooks), -1, dtype=np.int64)
        codes[rows, np.arange(width), words // size] = words % size
        # gains[b, l, a]: score change if codeword a is added to hypothesis l.
        gains = unary[:, None, :] + cross[words]

        for step in range(1, n_codebooks):
            totals = scores[:, :, None] + gains
            # A codebook already used by a hypothesis cannot be used again.
            used = codes >= 0
            totals.reshape(n_points, width, n_codebooks, size)[used] = np.inf
            totals = totals.reshape(n_points, -1)

            # The same set of step + 1 codewords can be reached from at most
            # step + 1 distinct parents, so n_top candidates always contain
            # at least `width` distinct sets.
            n_top = min(width * (step + 1), totals.shape[1])
            top = np.argpartition(totals, n_top - 1, axis=1)[:, :n_top]
            top_scores = np.take_along_axis(totals, top, axis=1)
            order = np.argsort(top_scores, axis=1, kind="stable")
            top = np.take_along_axis(top, order, axis=1)
            top_scores = np.take_along_axis(top_scores, order, axis=1)

            parents, words = top // n_words, top % n_words
            candidates = codes[rows, parents]
            candidates[rows, np.arange(n_top), words // size] = words % size
            is_duplicate = _mark_duplicates(candidates)
            # Stable sort keeps the score order among the distinct candidates.
            keep = np.argsort(is_duplicate, axis=1, kind="stable")[:, :width]

            codes = np.take_along_axis(candidates, keep[:, :, None], axis=1)
            scores = np.take_along_axis(top_scores, keep, axis=1)
            parents = np.take_along_axis(parents, keep, axis=1)
            words = np.take_along_axis(words, keep, axis=1)
            gains = gains[rows, parents] + cross[words]

        return codes[np.arange(n_points), scores.argmin(axis=1)]

    def _update_codebooks(
        self,
        x: np.ndarray,
        codes: np.ndarray,
    ) -> np.ndarray:
        """Least-squares codebooks for fixed codes: min ||X - B C||^2.

        B is the (N, M * K) binary matrix with M ones per row. The normal
        matrix B^T B is singular (e.g. a constant can be moved from one
        codebook to another), so a tiny ridge term makes it positive definite.
        """
        n_points, dim = x.shape
        n_words = self.n_codebooks * self.codebook_size
        columns = codes + np.arange(self.n_codebooks) * self.codebook_size
        one_hot = scipy.sparse.csr_matrix(
            (
                np.ones(columns.size),
                columns.ravel(),
                np.arange(0, columns.size + 1, self.n_codebooks),
            ),
            shape=(n_points, n_words),
        )
        gram = (one_hot.T @ one_hot).toarray()
        gram[np.diag_indices(n_words)] += self.ridge
        # For M = 16 the (M * K, M * K) matrix takes 134 MB; solve in place.
        flat = scipy.linalg.solve(gram, one_hot.T @ x, assume_a="pos",
                                  overwrite_a=True, overwrite_b=True)
        return flat.reshape(self.n_codebooks, self.codebook_size, dim)

    def _keep_better_codes(
        self,
        x: np.ndarray,
        old_codes: np.ndarray,
        new_codes: np.ndarray,
    ) -> np.ndarray:
        """Per vector, keep the old code if beam search found a worse one.

        Beam search is approximate, so without this step the training error
        could go up between iterations.
        """
        old_errors = squared_errors(x, self.decode(old_codes))
        new_errors = squared_errors(x, self.decode(new_codes))
        return np.where((new_errors <= old_errors)[:, None],
                        new_codes, old_codes)


def _mark_duplicates(candidates: np.ndarray) -> np.ndarray:
    """Mark repeated code vectors in every row of candidates.

    candidates has shape (N, T, M) and is sorted by score along axis 1.
    Returns a boolean (N, T) mask that is True for every candidate equal to
    a better-scored candidate of the same row.
    """
    n_points, n_candidates, n_codebooks = candidates.shape
    weights = np.random.default_rng(_HASH_SEED).integers(
        1, 2 ** 62, size=n_codebooks, dtype=np.uint64) | np.uint64(1)
    # Unsigned overflow wraps around, which is fine for hashing.
    keys = (candidates + 1).astype(np.uint64) @ weights

    rows = np.arange(n_points)[:, None]
    order = np.argsort(keys, axis=1, kind="stable")
    sorted_codes = candidates[rows, order]
    # Equal codes have equal keys, so after sorting by key they are
    # neighbours; comparing full codes protects against hash collisions.
    same_as_previous = np.all(sorted_codes[:, 1:] == sorted_codes[:, :-1],
                              axis=2)
    is_duplicate = np.zeros((n_points, n_candidates), dtype=bool)
    is_duplicate[rows, order[:, 1:]] = same_as_previous
    return is_duplicate


class TreeQuantizer(Quantizer):
    """TQ: codebooks on tree vertices, dimensions on tree edges.

    Encoding is exact dynamic programming (min-sum) on the tree. Training
    alternates, as in the paper:
        * M-step: for every pair of codebooks (m, n) and every dimension d
          solve the least-squares problem for the entries c_m[:, d], c_n[:, d]
          with the codes fixed, which gives the error r[(m, n), d]; then
          choose the spanning tree and the dimension-to-edge assignment that
          minimize the total error with an integer linear program;
        * E-step: re-encode the training vectors on the new tree.
    The codes are initialized from PQ, so the training error of TQ is not
    larger than that of PQ.
    """

    def __init__(
        self,
        n_codebooks: int,
        codebook_size: int = 256,
        seed: int = 0,
        n_iterations: int = 10,
        batch_size: int = 64,
        ridge: float = 1e-6,
        ilp_time_limit: float = 60.0,
        ilp_gap: float = 1e-3,
    ) -> None:
        super().__init__(n_codebooks, codebook_size, seed)
        if n_codebooks < 2:
            raise ValueError("A coding tree needs at least two codebooks.")
        self.n_iterations = n_iterations
        self.batch_size = batch_size
        self.ridge = ridge
        self.ilp_time_limit = ilp_time_limit
        self.ilp_gap = ilp_gap
        self.tree_edges: list[tuple[int, int]] = []
        # Index of the tree edge every dimension is assigned to.
        self.dimension_edges = np.zeros(0, dtype=np.int64)
        # Relative optimality gap of the ILP solution at every M-step
        # (0 means the tree is proven optimal for the current codes).
        self.ilp_gaps: list[float] = []

    def fit(
        self,
        x: np.ndarray,
        x_val: np.ndarray | None = None,
    ) -> "TreeQuantizer":
        codes = self._init_from_pq(x, x_val)
        self.tree_edges, self.ilp_gaps = [], []
        for _ in range(self.n_iterations):
            self._update_tree_and_codebooks(x, codes)
            codes = self.encode(x)
            self._record(x, codes, x_val)
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        order, parents = self._root_tree()
        norms = (self.codebooks ** 2).sum(axis=2)
        # Pairwise terms 2 <c_parent[i], c_child[j]> do not depend on x.
        pairwise = {
            child: 2 * self.codebooks[parents[child]]
            @ self.codebooks[child].T
            for child in order[1:]
        }
        flat = self.codebooks.reshape(-1, x.shape[1])
        codes = np.empty((x.shape[0], self.n_codebooks), dtype=np.int64)
        for batch in _batches(x.shape[0], self.batch_size):
            products = (x[batch] @ flat.T).reshape(-1, *norms.shape)
            codes[batch] = self._min_sum(norms - 2 * products, pairwise,
                                         order, parents)
        return codes

    @staticmethod
    def _min_sum(
        unary: np.ndarray,
        pairwise: dict[int, np.ndarray],
        order: list[int],
        parents: dict[int, int],
    ) -> np.ndarray:
        """Exact minimization of sum unary + sum pairwise on a tree.

        Messages go from the leaves to the root (reverse BFS order), then the
        optimal labels are recovered from the root down.
        """
        n_points, n_codebooks, _ = unary.shape
        rows = np.arange(n_points)
        beliefs = unary.copy()
        best_child_label = {}
        for child in reversed(order[1:]):
            parent = parents[child]
            # totals[b, i, j]: parent label i, child label j.
            totals = beliefs[:, child, None, :] + pairwise[child][None]
            best = totals.argmin(axis=2)
            beliefs[:, parent] += np.take_along_axis(
                totals, best[:, :, None], axis=2)[:, :, 0]
            best_child_label[child] = best

        codes = np.empty((n_points, n_codebooks), dtype=np.int64)
        codes[:, order[0]] = beliefs[:, order[0]].argmin(axis=1)
        for child in order[1:]:
            codes[:, child] = best_child_label[child][
                rows, codes[:, parents[child]]]
        return codes

    def _root_tree(self) -> tuple[list[int], dict[int, int]]:
        """BFS order from vertex 0 and the parent of every other vertex."""
        neighbours: dict[int, list[int]] = {
            m: [] for m in range(self.n_codebooks)}
        for m, n in self.tree_edges:
            neighbours[m].append(n)
            neighbours[n].append(m)
        order, parents = [0], {}
        for vertex in order:
            for neighbour in neighbours[vertex]:
                if neighbour != 0 and neighbour not in parents:
                    parents[neighbour] = vertex
                    order.append(neighbour)
        return order, parents

    def _update_tree_and_codebooks(
        self,
        x: np.ndarray,
        codes: np.ndarray,
    ) -> None:
        """M-step: optimal tree, assignment and codebooks for fixed codes."""
        pairs = list(combinations(range(self.n_codebooks), 2))
        costs = np.stack([
            self._solve_pair(x, codes[:, m], codes[:, n])[1]
            for m, n in pairs
        ])

        tree = self._solve_tree_ilp(costs, pairs)
        if self.tree_edges:
            # The ILP may stop at the time limit with a suboptimal tree;
            # never accept a tree that is worse than the current one.
            current = [pairs.index(edge) for edge in self.tree_edges]
            current_cost = costs[current].min(axis=0).sum()
            if current_cost < costs[tree].min(axis=0).sum():
                tree = current

        self.tree_edges = [pairs[p] for p in tree]
        self.dimension_edges = costs[tree].argmin(axis=0)
        self.codebooks = np.zeros(
            (self.n_codebooks, self.codebook_size, x.shape[1]))
        for edge_index, (m, n) in enumerate(self.tree_edges):
            dims = np.flatnonzero(self.dimension_edges == edge_index)
            if dims.size == 0:
                continue
            solution, _ = self._solve_pair(x[:, dims], codes[:, m],
                                           codes[:, n])
            self.codebooks[m][:, dims] = solution[:self.codebook_size]
            self.codebooks[n][:, dims] = solution[self.codebook_size:]

    def _solve_pair(
        self,
        x: np.ndarray,
        codes_m: np.ndarray,
        codes_n: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Least squares x[:, d] ~ c_m[codes_m, d] + c_n[codes_n, d].

        The design matrix has 2K columns and is the same for all dimensions,
        so all of them are solved at once. Returns the (2K, D) solution and
        the (D,) residual sum of squares of every dimension.
        """
        size = self.codebook_size
        counts_m = np.bincount(codes_m, minlength=size)
        counts_n = np.bincount(codes_n, minlength=size)
        joint = np.bincount(codes_m * size + codes_n,
                            minlength=size * size).reshape(size, size)
        gram = np.block([[np.diag(counts_m), joint],
                         [joint.T, np.diag(counts_n)]]).astype(np.float64)
        gram[np.diag_indices(2 * size)] += self.ridge

        n_points = codes_m.shape[0]
        one_hot = scipy.sparse.csr_matrix(
            (np.ones(2 * n_points),
             np.stack([codes_m, size + codes_n], axis=1).ravel(),
             np.arange(0, 2 * n_points + 1, 2)),
            shape=(n_points, 2 * size))
        rhs = one_hot.T @ x
        solution = scipy.linalg.solve(gram, rhs, assume_a="pos")

        # ||x - B w||^2 = ||x||^2 - 2 w^T B^T x + w^T B^T B w, per dimension.
        gram[np.diag_indices(2 * size)] -= self.ridge
        residuals = ((x ** 2).sum(axis=0)
                     - 2 * (solution * rhs).sum(axis=0)
                     + (solution * (gram @ solution)).sum(axis=0))
        return solution, np.maximum(residuals, 0.0)

    def _solve_tree_ilp(
        self,
        costs: np.ndarray,
        pairs: list[tuple[int, int]],
    ) -> list[int]:
        """Choose a spanning tree minimizing sum_d min_{e in tree} costs[e, d].

        Variables: binary e_p (pair p is a tree edge), a_pd in [0, 1]
        (dimension d is assigned to pair p) and flows f on directed pairs.
        The paper keeps the tree connected with subtour elimination
        constraints; here a single-commodity flow from vertex 0 does the same
        with a polynomial number of constraints. For a fixed tree the best
        assignment is integral (each d goes to its cheapest edge), so a_pd
        can be continuous and only e_p has to be integer.
        """
        n_pairs, dim = costs.shape
        n_vertices = self.n_codebooks
        n_edges = n_vertices - 1
        n_assign = n_pairs * dim
        # Variable layout: [e (n_pairs) | a (n_pairs * dim) | f (2 * n_pairs)].
        a_start, f_start = n_pairs, n_pairs + n_assign
        n_vars = f_start + 2 * n_pairs
        a_index = a_start + np.arange(n_assign).reshape(n_pairs, dim)

        objective = np.zeros(n_vars)
        objective[a_start:f_start] = costs.ravel()

        pair_ids = np.arange(n_pairs)
        flow_ids = f_start + np.arange(2 * n_pairs)
        # Flow variable f_start + 2p goes m -> n, f_start + 2p + 1 goes n -> m.
        heads = np.array([[n, m] for m, n in pairs]).ravel()
        tails = np.array([[m, n] for m, n in pairs]).ravel()
        demand = np.ones(n_vertices)
        demand[0] = -n_edges
        constraints = [
            # Every dimension is assigned to exactly one pair.
            _sparse_constraint(
                np.repeat(np.arange(dim), n_pairs), a_index.T.ravel(),
                np.ones(n_assign), (dim, n_vars), 1, 1),
            # a_pd - e_p <= 0: dimensions only go to edges of the tree.
            _sparse_constraint(
                np.tile(np.arange(n_assign), 2),
                np.concatenate([a_index.ravel(), np.repeat(pair_ids, dim)]),
                np.repeat([1.0, -1.0], n_assign), (n_assign, n_vars),
                -np.inf, 0),
            # Exactly M - 1 edges.
            _sparse_constraint(
                np.zeros(n_pairs, dtype=np.int64), pair_ids,
                np.ones(n_pairs), (1, n_vars), n_edges, n_edges),
            # f - (M - 1) e_p <= 0: flow only along chosen edges.
            _sparse_constraint(
                np.tile(np.arange(2 * n_pairs), 2),
                np.concatenate([flow_ids, np.repeat(pair_ids, 2)]),
                np.repeat([1.0, -float(n_edges)], 2 * n_pairs),
                (2 * n_pairs, n_vars), -np.inf, 0),
            # Inflow - outflow: vertex 0 sends one unit to every other
            # vertex, so the chosen edges connect all vertices.
            _sparse_constraint(
                np.concatenate([heads, tails]), np.tile(flow_ids, 2),
                np.repeat([1.0, -1.0], 2 * n_pairs), (n_vertices, n_vars),
                demand, demand),
        ]

        upper = np.ones(n_vars)
        upper[f_start:] = n_edges
        integrality = np.zeros(n_vars)
        integrality[:n_pairs] = 1
        result = milp(
            objective,
            constraints=constraints,
            integrality=integrality,
            bounds=Bounds(np.zeros(n_vars), upper),
            options={"time_limit": self.ilp_time_limit,
                     "mip_rel_gap": self.ilp_gap},
        )
        if result.x is None:
            raise RuntimeError(f"Tree ILP failed: {result.message}")
        self.ilp_gaps.append(float(result.mip_gap))
        tree = [int(p) for p in np.flatnonzero(result.x[:n_pairs] > 0.5)]
        if len(tree) != n_edges:
            raise RuntimeError("Tree ILP returned a graph that is not a tree.")
        return tree


def _sparse_constraint(
    rows: np.ndarray,
    cols: np.ndarray,
    values: np.ndarray,
    shape: tuple[int, int],
    lower: float | np.ndarray,
    upper: float | np.ndarray,
) -> LinearConstraint:
    """Linear constraint lower <= A v <= upper with A given in COO form."""
    matrix = scipy.sparse.csr_matrix((values, (rows, cols)), shape=shape)
    return LinearConstraint(matrix, lower, upper)
