"""Shared statistics/materialization logic for normalized VCS views.

:mod:`vsparse._vcs_norm` (:class:`~vsparse.VCSCArrayNormalized`/:class:`~vsparse.
VCSRArrayNormalized`) wraps a raw VCS array and behaves like a
read-depth-normalized, transformed matrix -- without ever materializing it.
The transform follows the declarative recipe proposed in
https://github.com/meyer-lab/vsparse/issues/40#issuecomment-5546322485::

    y[i, j] = (g(x[i, j] * a[i] * b[j]) - c[j]) * s[j]

where ``a`` is a per-cell scale (depth normalization), ``b`` a per-gene
scale, ``g`` a monotone scalar function with ``g(0) == 0``, ``c`` a per-gene
center, and ``s`` a per-gene post-scale. :data:`RECIPES` collects several
common instantiations of this shape (``"raw"``, ``"cp10k_log1p"``,
``"parafac2"``, ``"scanpy"``, ``"pearson"``).

Three properties of this shape keep it representable as a view rather than a
materialized ``n_rows * n_cols`` array:

1. **Separability** -- ``a`` depends only on the cell index, ``b``/``c``/``s``
   only on the gene index, so the whole state of a normalization is
   ``O(n_cells + n_genes)``, never ``O(n_cells * n_genes)``.
2. **Entrywise independence** -- ``y[i, j]`` depends only on ``x[i, j]``, so
   the transform fuses into any kernel already visiting a nonzero.
3. **Rank-1 dense part** -- because ``g(0) = 0``, every structural (implicit)
   zero maps to exactly ``-c[j] * s[j]``, so the full dense matrix is a rank-1
   "baseline" plus a sparse "delta" that is zero off the stored nonzeros.

Statistics (``a``, ``b``, ``c``, ``s``) are computed once, at construction,
over the whole wrapped array, and cached on the view -- see
:meth:`~NormalizedViewBase.select`/:meth:`_VCSBase.normalized` for how a
subset or an alternate recipe is (re)computed. ``a`` and ``b`` come from the
array's recipe-independent :attr:`~vsparse.VCSCArray.stats` sidecar (see
:mod:`vsparse._stats`) without touching the data. ``c``/``s`` still require a
pass over every nonzero, done with parallel numba kernels below, specialized
per storage format:

- major=columns (VCSC): fully parallel over columns with no cross-thread
  writes -- each column's own elements carry everything needed for its
  ``c``/``s`` (:func:`_column_stats_major_is_col`).
- major=rows (VCSR): a scatter-add across columns from many rows, so it's
  parallelized row-chunked with thread-local partial column arrays, reduced
  by summing across threads (:func:`_gstats_col_sums_vcs`).

These kernels only need ``major_ptr``/``values``/``value_ptr``/``indices``
arrays, from the plain (:mod:`vsparse._base`) array types. The matmul kernels
in :mod:`vsparse._vcs_matmul` walk that same already-materialized ``indices``
array directly. :class:`VCSCArrayNormalized`/:class:`VCSRArrayNormalized`
each supply their own ``__matmul__``/``__rmatmul__`` wired to those kernels.

A view can also be moved onto a CUDA device with
:meth:`NormalizedViewBase.to_gpu`; :mod:`vsparse._cuda` walks the same layout
there with its own kernels, in float32.
"""

from __future__ import annotations

import weakref
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numba
import numpy as np
import numpy.typing as npt

from vsparse._stats import VCSStats

__all__ = [
    "DEFAULT_RECIPE",
    "NORM_CACHE_MAXSIZE",
    "RECIPES",
    "NormalizedViewBase",
    "Recipe",
    "VCSCArrayNormalized",
    "VCSRArrayNormalized",
    "resolve_recipe",
]


# -- recipes ------------------------------------------------------------------

G_IDENTITY = 0
G_LOG1P = 1
G_LOG1P_1000X = 2
G_SQRT = 3


@dataclass(frozen=True, slots=True)
class Recipe:
    """One instantiation of ``y = (g(x * a * b) - c) * s``."""

    name: str
    #: Target used by ``a``: ``None`` -> ``a = 1`` for every cell (no depth
    #: normalization); ``"median"`` -> ``a = median(depth) / depth``;
    #: a float -> ``a = target / depth``.
    depth_target: float | str | None
    #: Whether ``b`` is ``1 / sum_i(x[i, j] * a[i])`` (``True``) or ``1`` (``False``).
    gene_scale: bool
    g_code: int
    center: bool
    post_scale: bool


RECIPES: dict[str, Recipe] = {
    "raw": Recipe("raw", None, False, G_IDENTITY, False, False),
    "cp10k_log1p": Recipe("cp10k_log1p", 1e4, False, G_LOG1P, False, False),
    "parafac2": Recipe("parafac2", "median", True, G_LOG1P_1000X, True, False),
    "scanpy": Recipe("scanpy", 1e4, False, G_LOG1P, True, True),
    "pearson": Recipe("pearson", 1.0, True, G_SQRT, True, True),
}
DEFAULT_RECIPE = "parafac2"


#: Every ``g`` :func:`_g` knows how to apply. A ``Recipe`` carrying anything
#: else would silently fall through to the identity branch, so reject it here.
_G_CODES = frozenset({G_IDENTITY, G_LOG1P, G_LOG1P_1000X, G_SQRT})


def resolve_recipe(view: str | Recipe) -> Recipe:
    if isinstance(view, Recipe):
        if view.g_code not in _G_CODES:
            raise ValueError(
                f"recipe {view.name!r} has unknown g_code {view.g_code!r}; "
                f"choose from {sorted(_G_CODES)}"
            )
        return view
    try:
        return RECIPES[view]
    except KeyError:
        raise ValueError(
            f"unknown normalization view {view!r}; choose from {sorted(RECIPES)}"
        ) from None


# -- cache --------------------------------------------------------------------

#: How many distinct recipes one array keeps statistics for. The cache exists so
#: that switching back and forth between a handful of recipes doesn't repeat the
#: ``O(nnz)`` passes; past that many, the least recently used entry is dropped.
#: Each entry costs ``8 * (n_rows + 3 * n_cols)`` bytes, dominated by
#: ``row_scale`` -- ~800 MB per entry at 100M cells, so this is deliberately small.
NORM_CACHE_MAXSIZE = 4


class _NormCache:
    """Bounded LRU of computed normalizations for one array, keyed by :class:`Recipe`.

    Holds each view's *statistics* strongly and the view itself only weakly,
    so a cache hit never pins a view alive for longer than the caller's own
    references would. The statistics are ``O(n_rows + n_cols)``, so retaining
    those is cheap.

    A hit on a still-live view hands back that exact object, so
    ``recalculate=False`` is identity-stable for as long as the caller holds
    it. A hit on a view that has since been collected rebuilds one from the
    retained statistics -- which is what the cache is actually for, since that
    skips the ``O(nnz)`` passes.
    """

    __slots__ = ("_entries", "maxsize")

    def __init__(self, maxsize: int = NORM_CACHE_MAXSIZE) -> None:
        # recipe -> (weakref to the view, view class, row_scale, gene_scale,
        #            col_mean, col_post_scale, stale). Insertion-ordered, so the
        #            first key is the least recently used.
        self._entries: OrderedDict[Recipe, tuple[Any, ...]] = OrderedDict()
        self.maxsize = maxsize

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, recipe: Recipe) -> bool:
        return recipe in self._entries

    def clear(self) -> None:
        self._entries.clear()

    def get(self, recipe: Recipe, arr: Any) -> Any | None:
        """The cached view for ``recipe`` over ``arr``, or ``None`` if there is none."""
        entry = self._entries.get(recipe)
        if entry is None:
            return None
        self._entries.move_to_end(recipe)
        ref, cls, row_scale, gene_scale, col_mean, col_post_scale, stale = entry
        view = ref()
        if view is not None and view._arr is arr:
            return view
        return cls._from_internal_stats(
            arr,
            recipe,
            row_scale=row_scale,
            gene_scale=gene_scale,
            col_mean=col_mean,
            col_post_scale=col_post_scale,
            stale=stale,
        )

    def put(self, recipe: Recipe, view: Any) -> None:
        self._entries[recipe] = (
            weakref.ref(view),
            type(view),
            view.row_scale,
            view.gene_scale,
            view.col_mean,
            view.col_post_scale,
            view.stale,
        )
        self._entries.move_to_end(recipe)
        while len(self._entries) > self.maxsize:
            self._entries.popitem(last=False)


# -- elementwise transform ----------------------------------------------------


@numba.njit(cache=True, inline="always")
def _g(x: float, g_code: int) -> float:
    if g_code == G_LOG1P:
        return np.log1p(x)
    if g_code == G_LOG1P_1000X:
        return np.log10(1.0 + 1000.0 * x)
    if g_code == G_SQRT:
        return np.sqrt(x) if x > 0.0 else 0.0
    return x


def _g_np(x: np.ndarray, g_code: int) -> np.ndarray:
    """Vectorized (non-numba) counterpart of :func:`_g`, for the ``__getitem__`` path."""
    if g_code == G_LOG1P:
        return np.log1p(x)
    if g_code == G_LOG1P_1000X:
        return np.log10(1.0 + 1000.0 * x)
    if g_code == G_SQRT:
        return np.sqrt(np.clip(x, 0.0, None))
    return x


# -- statistics: major=columns -- fused, no cross-thread writes -------------


@numba.njit(cache=True, parallel=True)
def _column_stats_major_is_col(
    major_ptr, values, value_ptr, indices, row_scale, gene_scale, g_code, n_rows
):
    """Per-column ``g(scaled)`` variance inputs.

    Sums cover the stored entries only; :func:`_finish_variance` folds in the
    implicit zeros. A VCSC column's statistics depend only on its own
    nonzeros, so both loops run within one parallel pass per column.
    """
    n_major = major_ptr.shape[0] - 1
    col_sum = np.zeros(n_major, dtype=np.float64)
    col_m2 = np.zeros(n_major, dtype=np.float64)
    col_corr = np.zeros(n_major, dtype=np.float64)
    col_nnz = np.zeros(n_major, dtype=np.float64)
    for j in numba.prange(n_major):  # ty: ignore[not-iterable]
        gs = gene_scale[j]
        if gs > 0.0:
            s0 = 0.0
            count = 0.0
            for u in range(major_ptr[j], major_ptr[j + 1]):
                v = values[u]
                for k in range(value_ptr[u], value_ptr[u + 1]):
                    s0 += _g(v / row_scale[indices[k]] / gs, g_code)
                    count += 1.0
            col_sum[j] = s0
            col_nnz[j] = count
            # Deviations about the mean, not `sumsq - mean ** 2`: for a
            # column with no spread every deviation is 0 exactly, where the
            # latter subtracts two numbers of size `mean ** 2` and keeps only
            # their rounding error.
            mean = s0 / n_rows if n_rows > 0 else 0.0
            m2 = 0.0
            corr = 0.0
            for u in range(major_ptr[j], major_ptr[j + 1]):
                v = values[u]
                for k in range(value_ptr[u], value_ptr[u + 1]):
                    d = _g(v / row_scale[indices[k]] / gs, g_code) - mean
                    m2 += d * d
                    corr += d
            col_m2[j] = m2
            col_corr[j] = corr
    return col_sum, col_m2, col_corr, col_nnz


# -- statistics: major=rows -- scatter-add passes ----------------------------


@numba.njit(cache=True, parallel=True)
def _gstats_col_sums_vcs(
    major_ptr, values, value_ptr, indices, row_scale, gene_scale, g_code, n_cols, nthreads
):
    """Per-column sum of ``g(scaled)`` over stored entries, and how many there were."""
    n_major = major_ptr.shape[0] - 1
    chunk = (n_major + nthreads - 1) // nthreads
    partial_sum = np.zeros((nthreads, n_cols), dtype=np.float64)
    partial_nnz = np.zeros((nthreads, n_cols), dtype=np.float64)
    for t in numba.prange(nthreads):  # ty: ignore[not-iterable]
        start = t * chunk
        end = min(n_major, start + chunk)
        local_sum = partial_sum[t]
        local_nnz = partial_nnz[t]
        for i in range(start, end):
            rs = row_scale[i]
            for u in range(major_ptr[i], major_ptr[i + 1]):
                v = values[u]
                for k in range(value_ptr[u], value_ptr[u + 1]):
                    c = indices[k]
                    gs = gene_scale[c]
                    if gs > 0.0:
                        local_sum[c] += _g(v / rs / gs, g_code)
                        local_nnz[c] += 1.0
    return partial_sum.sum(axis=0), partial_nnz.sum(axis=0)


@numba.njit(cache=True, parallel=True)
def _gstats_col_deviations_vcs(
    major_ptr, values, value_ptr, indices, row_scale, gene_scale, g_code, col_mean, n_cols, nthreads
):
    """Per-column ``sum(y - mean)`` and ``sum((y - mean) ** 2)`` over stored entries.

    A second walk of the values: on a row-major layout a column's mean is not
    final until every row has been scattered into it.
    """
    n_major = major_ptr.shape[0] - 1
    chunk = (n_major + nthreads - 1) // nthreads
    partial_m2 = np.zeros((nthreads, n_cols), dtype=np.float64)
    partial_corr = np.zeros((nthreads, n_cols), dtype=np.float64)
    for t in numba.prange(nthreads):  # ty: ignore[not-iterable]
        start = t * chunk
        end = min(n_major, start + chunk)
        local_m2 = partial_m2[t]
        local_corr = partial_corr[t]
        for i in range(start, end):
            rs = row_scale[i]
            for u in range(major_ptr[i], major_ptr[i + 1]):
                v = values[u]
                for k in range(value_ptr[u], value_ptr[u + 1]):
                    c = indices[k]
                    gs = gene_scale[c]
                    if gs > 0.0:
                        d = _g(v / rs / gs, g_code) - col_mean[c]
                        local_m2[c] += d * d
                        local_corr[c] += d
    return partial_m2.sum(axis=0), partial_corr.sum(axis=0)


def _finish_variance(col_sum, m2_stored, corr_stored, col_nnz, n_rows):
    """Per-column mean and variance, given either layout's stored-only sums."""
    if n_rows <= 0:
        zeros = np.zeros_like(col_sum)
        return zeros, zeros
    mean = col_sum / n_rows
    # Implicit zeros sit at `g(0) == 0`, so each deviates by exactly `-mean`
    # and their contribution is closed-form rather than iterated.
    n_zero = n_rows - col_nnz
    m2 = m2_stored + n_zero * mean**2
    corr = corr_stored - n_zero * mean
    # `corr ** 2 / n` is the corrected two-pass term (Chan, Golub & LeVeque):
    # the deviations are about the computed mean, not the exact one.
    return mean, np.clip((m2 - corr**2 / n_rows) / n_rows, 0.0, None)


# -- full materialization -----------------------------------------------------
#
# Both kernels start from an ``out`` already filled with ``-col_offset``
# (``col_post_scale * col_mean`` -- the value every implicit structural zero
# takes) and only overwrite the entries that are actually stored -- each
# parallelized over the major axis, which owns disjoint rows (major=rows) or
# columns (major=columns) of ``out``, so there's no cross-thread write.


@numba.njit(cache=True, parallel=True)
def _fill_normalized_major_is_col(
    major_ptr,
    values,
    value_ptr,
    indices,
    row_scale,
    gene_scale,
    col_mean,
    col_post_scale,
    g_code,
    out,
):
    n_major = major_ptr.shape[0] - 1
    for j in numba.prange(n_major):  # ty: ignore[not-iterable]
        gs = gene_scale[j]
        if gs <= 0.0:
            continue
        cm = col_mean[j]
        s = col_post_scale[j]
        for u in range(major_ptr[j], major_ptr[j + 1]):
            v = values[u]
            for k in range(value_ptr[u], value_ptr[u + 1]):
                r = indices[k]
                scaled = v / row_scale[r] / gs
                out[r, j] = (_g(scaled, g_code) - cm) * s


@numba.njit(cache=True, parallel=True)
def _fill_normalized_major_is_row(
    major_ptr,
    values,
    value_ptr,
    indices,
    row_scale,
    gene_scale,
    col_mean,
    col_post_scale,
    g_code,
    out,
):
    n_major = major_ptr.shape[0] - 1
    for i in numba.prange(n_major):  # ty: ignore[not-iterable]
        rs = row_scale[i]
        for u in range(major_ptr[i], major_ptr[i + 1]):
            v = values[u]
            for k in range(value_ptr[u], value_ptr[u + 1]):
                c = indices[k]
                gs = gene_scale[c]
                if gs <= 0.0:
                    continue
                scaled = v / rs / gs
                out[i, c] = (_g(scaled, g_code) - col_mean[c]) * col_post_scale[c]


# -- squared-norm statistics (whole array + per-condition slices) -----------
#
# Both reductions use the same ``||A_norm||_F^2 = sum(Delta^2) - 2 sum(Delta *
# offset[col]) + n_rows * sum(offset^2)`` expansion the *sparse-plus-external-
# means* code path in ``parafac2.utils.calc_norm_sq``/``calc_slice_norms``
# uses, just carried out against ``Delta`` (this view's own uncentered,
# scaled sparse term -- see :mod:`vsparse._vcs_matmul`) instead of a plain
# scipy ``data``/``means`` pair, since ``offset = col_post_scale * col_mean``
# is exactly the external ``means`` that convention expects.
#
# For VCSR (major=rows), a whole major slice belongs to exactly one row, so
# ``sum(Delta^2)``/``sum(Delta * offset)`` are pure scalar (norm_sq) or
# per-condition (slice_norms) reductions with no cross-thread write conflict:
# numba recognizes plain ``+=`` accumulation in a ``prange`` loop as a
# reduction. For VCSC (major=cols), a column's nonzeros span many rows/
# conditions, so ``slice_norms`` needs the same thread-chunked scatter as
# :func:`_gstats_col_sums_vcs`; ``norm_sq`` only ever needs a scalar, so it
# stays reduction-only even there.


@numba.njit(cache=True, parallel=True)
def _norm_sq_terms_major_is_row(
    major_ptr, values, value_ptr, indices, row_scale, gene_scale, col_mean, col_post_scale, g_code
):
    n_major = major_ptr.shape[0] - 1
    total_sq = 0.0
    total_cross = 0.0
    for i in numba.prange(n_major):  # ty: ignore[not-iterable]
        rs = row_scale[i]
        for u in range(major_ptr[i], major_ptr[i + 1]):
            v = values[u]
            for k in range(value_ptr[u], value_ptr[u + 1]):
                col = indices[k]
                gs = gene_scale[col]
                if gs <= 0.0:
                    continue
                s = col_post_scale[col]
                delta = s * _g(v / rs / gs, g_code)
                total_sq += delta * delta
                total_cross += delta * col_mean[col] * s
    return total_sq, total_cross


@numba.njit(cache=True, parallel=True)
def _norm_sq_terms_major_is_col(
    major_ptr, values, value_ptr, indices, row_scale, gene_scale, col_mean, col_post_scale, g_code
):
    n_major = major_ptr.shape[0] - 1
    total_sq = 0.0
    total_cross = 0.0
    for j in numba.prange(n_major):  # ty: ignore[not-iterable]
        gs = gene_scale[j]
        if gs <= 0.0:
            continue
        s = col_post_scale[j]
        offset = col_mean[j] * s
        col_sq = 0.0
        col_sum = 0.0
        for u in range(major_ptr[j], major_ptr[j + 1]):
            v = values[u]
            for k in range(value_ptr[u], value_ptr[u + 1]):
                row = indices[k]
                delta = s * _g(v / row_scale[row] / gs, g_code)
                col_sq += delta * delta
                col_sum += delta
        total_sq += col_sq
        total_cross += col_sum * offset
    return total_sq, total_cross


@numba.njit(cache=True, parallel=True)
def _slice_norm_terms_major_is_row(
    major_ptr,
    values,
    value_ptr,
    indices,
    row_scale,
    gene_scale,
    col_mean,
    col_post_scale,
    g_code,
    condition_idxs,
    n_cond,
    nthreads,
):
    n_major = major_ptr.shape[0] - 1
    chunk = (n_major + nthreads - 1) // nthreads
    partial_sq = np.zeros((nthreads, n_cond), dtype=np.float64)
    partial_cross = np.zeros((nthreads, n_cond), dtype=np.float64)
    for t in numba.prange(nthreads):  # ty: ignore[not-iterable]
        start = t * chunk
        end = min(n_major, start + chunk)
        loc_sq = partial_sq[t]
        loc_cross = partial_cross[t]
        for i in range(start, end):
            rs = row_scale[i]
            cond = condition_idxs[i]
            row_sq = 0.0
            row_cross = 0.0
            for u in range(major_ptr[i], major_ptr[i + 1]):
                v = values[u]
                for k in range(value_ptr[u], value_ptr[u + 1]):
                    col = indices[k]
                    gs = gene_scale[col]
                    if gs <= 0.0:
                        continue
                    s = col_post_scale[col]
                    delta = s * _g(v / rs / gs, g_code)
                    row_sq += delta * delta
                    row_cross += delta * col_mean[col] * s
            loc_sq[cond] += row_sq
            loc_cross[cond] += row_cross
    return partial_sq.sum(axis=0), partial_cross.sum(axis=0)


@numba.njit(cache=True, parallel=True)
def _slice_norm_terms_major_is_col(
    major_ptr,
    values,
    value_ptr,
    indices,
    row_scale,
    gene_scale,
    col_mean,
    col_post_scale,
    g_code,
    condition_idxs,
    n_cond,
    nthreads,
):
    n_major = major_ptr.shape[0] - 1
    chunk = (n_major + nthreads - 1) // nthreads
    partial_sq = np.zeros((nthreads, n_cond), dtype=np.float64)
    partial_cross = np.zeros((nthreads, n_cond), dtype=np.float64)
    for t in numba.prange(nthreads):  # ty: ignore[not-iterable]
        start = t * chunk
        end = min(n_major, start + chunk)
        loc_sq = partial_sq[t]
        loc_cross = partial_cross[t]
        for j in range(start, end):
            gs = gene_scale[j]
            if gs <= 0.0:
                continue
            s = col_post_scale[j]
            cm = col_mean[j]
            for u in range(major_ptr[j], major_ptr[j + 1]):
                v = values[u]
                for k in range(value_ptr[u], value_ptr[u + 1]):
                    row = indices[k]
                    cond = condition_idxs[row]
                    delta = s * _g(v / row_scale[row] / gs, g_code)
                    loc_sq[cond] += delta * delta
                    loc_cross[cond] += delta * cm * s
    return partial_sq.sum(axis=0), partial_cross.sum(axis=0)


# -- uncentered sparse materialization ---------------------------------------
#
# Unlike ``toarray``'s dense fill, these write only the structural nonzeros
# (``Delta``, see :mod:`vsparse._vcs_matmul`) into a flat ``nnz``-length
# buffer, in exactly the position ``indices`` already gives each one -- so
# ``(data, indices, value_ptr[major_ptr])`` is directly a valid scipy CSR/CSC
# triple with the same sparsity pattern as the underlying raw array. The
# per-gene mean correction (:attr:`NormalizedViewBase.means`) is left for the
# caller to subtract externally, matching the convention
# ``parafac2.utils.calc_norm_sq``/``calc_W`` already use for a sparse ``X``
# plus a separate ``means`` vector.


@numba.njit(cache=True, parallel=True)
def _materialize_delta_major_is_row(
    major_ptr, values, value_ptr, indices, row_scale, gene_scale, col_post_scale, g_code, data
):
    n_major = major_ptr.shape[0] - 1
    for i in numba.prange(n_major):  # ty: ignore[not-iterable]
        rs = row_scale[i]
        for u in range(major_ptr[i], major_ptr[i + 1]):
            v = values[u]
            for k in range(value_ptr[u], value_ptr[u + 1]):
                col = indices[k]
                gs = gene_scale[col]
                data[k] = col_post_scale[col] * _g(v / rs / gs, g_code) if gs > 0.0 else 0.0


@numba.njit(cache=True, parallel=True)
def _materialize_delta_major_is_col(
    major_ptr, values, value_ptr, indices, row_scale, gene_scale, col_post_scale, g_code, data
):
    n_major = major_ptr.shape[0] - 1
    for j in numba.prange(n_major):  # ty: ignore[not-iterable]
        gs = gene_scale[j]
        s = col_post_scale[j]
        for u in range(major_ptr[j], major_ptr[j + 1]):
            v = values[u]
            for k in range(value_ptr[u], value_ptr[u + 1]):
                row = indices[k]
                data[k] = s * _g(v / row_scale[row] / gs, g_code) if gs > 0.0 else 0.0


def _prep_key(key: Any) -> Any:
    """Turn a bare int into a length-1 list, so fancy indexing never drops that axis."""
    if isinstance(key, int | np.integer):
        return [int(key)]
    return key


def _depth_target(stats: VCSStats, recipe: Recipe) -> float | None:
    """The depth every row is scaled to, or ``None`` for no depth normalization (``a = 1``)."""
    if recipe.depth_target is None:
        return None
    if recipe.depth_target == "median":
        row_sums = stats.row_sums
        target = float(np.median(row_sums)) if row_sums.shape[0] else 0.0
    else:
        target = float(recipe.depth_target)
    return target if target > 0.0 else None


def _row_gene_scales(stats: VCSStats, recipe: Recipe) -> tuple[np.ndarray, np.ndarray]:
    """``row_scale``/``gene_scale`` (``1 / a``/``1 / b``), from the array's stats sidecar alone."""
    n_rows, n_cols = stats.shape
    target = _depth_target(stats, recipe)
    if target is None:
        row_scale = np.ones(n_rows, dtype=np.float64)
        col_scaled_sums = stats.col_sums
    else:
        row_scale = stats.row_sums / target
        # Rows with no counts: avoid div-by-zero (unused otherwise).
        row_scale[row_scale == 0.0] = 1.0
        col_scaled_sums = target * stats.col_depth_sums
    if not recipe.gene_scale:
        return row_scale, np.ones(n_cols, dtype=np.float64)
    return row_scale, np.array(col_scaled_sums, dtype=np.float64)


def _is_constant_column(variance: np.ndarray, mean: np.ndarray, n_rows: int) -> np.ndarray:
    """Whether each column's variance is indistinguishable from zero."""
    # A constant column has no unit-variance scaling to be put on, and
    # dividing by whatever the arithmetic left behind amplifies rounding noise
    # into an arbitrary O(1) value. Bound from scikit-learn's
    # `_is_constant_feature` (Chan, Golub & LeVeque), sized to the error
    # `_finish_variance` can leave.
    eps = np.finfo(np.float64).eps
    return variance <= n_rows * eps * variance + (n_rows * mean * eps) ** 2


def _column_gstats(arr, row_scale, gene_scale, g_code, n_rows, n_cols):
    """The stored-only sum/m2/corr/nnz of ``g(scaled)`` feeding :func:`_finish_variance`.

    Dispatches on ``arr._format``: VCSC runs one pass per column (see
    :func:`_column_stats_major_is_col`); VCSR needs two separate scatter
    passes, since a column's mean isn't final until every row has scattered
    into it.
    """
    kernel_args = (arr.major_ptr, arr.values, arr.value_ptr, arr.indices, row_scale, gene_scale)
    if arr._format == "csc":
        return _column_stats_major_is_col(*kernel_args, g_code, n_rows)

    nthreads = numba.get_num_threads()
    col_sum, col_nnz = _gstats_col_sums_vcs(*kernel_args, g_code, n_cols, nthreads)
    col_mean = col_sum / n_rows if n_rows > 0 else np.zeros(n_cols, dtype=np.float64)
    col_m2, col_corr = _gstats_col_deviations_vcs(*kernel_args, g_code, col_mean, n_cols, nthreads)
    return col_sum, col_m2, col_corr, col_nnz


def _column_mean_scale(arr, recipe, row_scale, gene_scale):
    """Per-column ``col_mean``/``col_post_scale``, or the recipe's no-op defaults."""
    n_rows, n_cols = arr.shape
    zeros = np.zeros(n_cols, dtype=np.float64)
    ones = np.ones(n_cols, dtype=np.float64)
    if not (recipe.center or recipe.post_scale):
        return zeros, ones

    col_sum, col_m2, col_corr, col_nnz = _column_gstats(
        arr, row_scale, gene_scale, recipe.g_code, n_rows, n_cols
    )
    mean, variance = _finish_variance(col_sum, col_m2, col_corr, col_nnz, n_rows)
    col_mean = mean if recipe.center else zeros
    if not recipe.post_scale:
        return col_mean, ones

    std = np.sqrt(variance)
    with np.errstate(divide="ignore", invalid="ignore"):
        col_post_scale = np.where(_is_constant_column(variance, mean, n_rows), 1.0, 1.0 / std)
    return col_mean, col_post_scale


def _scipy_index_dtype(nnz: int, shape: tuple[int, ...]) -> type[np.signedinteger]:
    """``np.int32`` when ``nnz`` and every dimension fit in it, else ``np.int64``.

    int32 halves index memory and is what MKL's default LP64 interface needs.
    """
    return np.int32 if max(nnz, *shape) <= np.iinfo(np.int32).max else np.int64


class NormalizedViewBase:
    """Shared implementation for the normalized VCSC/VCSR views.

    Subclasses fix ``_format`` (``"csc"``/``"csr"``) and supply
    ``__matmul__``/``__rmatmul__`` wired to :mod:`vsparse._vcs_matmul`.

    Internally, ``row_scale``/``gene_scale`` hold ``1 / a``/``1 / b`` (the
    reciprocals of the recipe's ``a``/``b``) -- that's the form the numba
    kernels above divide by. ``a``/``b`` (as named in the recipe) are exposed
    via the :attr:`a`/:attr:`b` properties.
    """

    _format: str

    __array_ufunc__ = None

    __slots__ = (
        "__weakref__",  # so _NormCache can hold a view without pinning it
        "_arr",
        "col_mean",
        "col_post_scale",
        "gene_scale",
        "recipe",
        "row_scale",
        "stale",
    )

    def __init__(
        self, arr: Any, recipe: str | Recipe = DEFAULT_RECIPE, *, stale: bool = False
    ) -> None:
        if arr._format != self._format:
            raise ValueError(
                f"{type(self).__name__} wraps a {self._format!r}-format array, "
                f"got {type(arr).__name__}"
            )
        self._arr = arr
        self.recipe = resolve_recipe(recipe)
        self.stale = stale

        self.row_scale, self.gene_scale = _row_gene_scales(arr.stats, self.recipe)
        self.col_mean, self.col_post_scale = _column_mean_scale(
            arr, self.recipe, self.row_scale, self.gene_scale
        )

    @classmethod
    def from_stats(
        cls,
        arr: Any,
        recipe: str | Recipe,
        a: np.ndarray,
        b: np.ndarray,
        c: np.ndarray,
        s: np.ndarray,
        *,
        stale: bool = True,
    ) -> NormalizedViewBase:
        """Build directly from precomputed ``a``/``b``/``c``/``s``, skipping the ``O(nnz)`` passes.

        Used to carry a previously-computed normalization (e.g. from
        ``.obs``/``.varm``) onto a (possibly different) array without
        recalculating -- see ``recalculate=False`` on
        :meth:`vsparse._base._VCSBase.normalized`. Defaults to marking the
        result :attr:`stale`, since the caller is asserting these statistics
        rather than deriving them from ``arr`` itself.
        """
        if arr._format != cls._format:
            raise ValueError(
                f"{cls.__name__} wraps a {cls._format!r}-format array, got {type(arr).__name__}"
            )
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        return cls._from_internal_stats(
            arr,
            resolve_recipe(recipe),
            row_scale=np.where(a > 0.0, 1.0 / a, 0.0),
            gene_scale=np.where(b > 0.0, 1.0 / b, 0.0),
            col_mean=np.asarray(c, dtype=np.float64),
            col_post_scale=np.asarray(s, dtype=np.float64),
            stale=stale,
        )

    @classmethod
    def _from_internal_stats(
        cls,
        arr: Any,
        recipe: Recipe,
        *,
        row_scale: np.ndarray,
        gene_scale: np.ndarray,
        col_mean: np.ndarray,
        col_post_scale: np.ndarray,
        stale: bool,
    ) -> NormalizedViewBase:
        """Attach already-computed *internal* statistics to a fresh view.

        The reciprocals :attr:`a`/:attr:`b` expose are not exactly involutive in
        float64, so anything restoring a view it built earlier (see
        :class:`_NormCache`) has to carry these arrays rather than round-trip
        through ``a``/``b``.
        """
        self = object.__new__(cls)
        self._arr = arr
        self.recipe = recipe
        self.stale = stale
        self.row_scale = row_scale
        self.gene_scale = gene_scale
        self.col_mean = col_mean
        self.col_post_scale = col_post_scale
        return self

    # -- recipe-facing statistics (a/b/c/s, as named in the issue) -------------

    @property
    def a(self) -> np.ndarray:
        """Per-cell scale -- ``1 / row_scale``."""
        return np.where(self.row_scale > 0.0, 1.0 / self.row_scale, 0.0)

    @property
    def b(self) -> np.ndarray:
        """Per-gene scale -- ``1 / gene_scale``."""
        return np.where(self.gene_scale > 0.0, 1.0 / self.gene_scale, 0.0)

    @property
    def c(self) -> np.ndarray:
        """Per-gene center."""
        return self.col_mean

    @property
    def s(self) -> np.ndarray:
        """Per-gene post-scale."""
        return self.col_post_scale

    @property
    def means(self) -> np.ndarray:
        """Per-gene mean-correction vector, ``col_post_scale * col_mean``.

        This is the ``means`` a caller following the ``parafac2``-style
        convention (a sparse/uncentered matrix plus a separate per-column
        ``means`` vector) should subtract externally: ``self.toarray() ==
        self.to_scipy_sparse().toarray() - self.means``.
        """
        return self.col_mean * self.col_post_scale

    @property
    def shape(self) -> tuple[int, int]:
        return self._arr.shape

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.float64)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        stale = " stale=True" if self.stale else ""
        return f"<{type(self).__name__} shape={self.shape} dtype={self.dtype} recipe={self.recipe.name!r}{stale}>"

    # -- materialization ------------------------------------------------------

    def toarray(self) -> np.ndarray:
        """The full normalized matrix, densely."""
        n_rows, n_cols = self.shape
        baseline = -self.col_mean * self.col_post_scale
        out = np.broadcast_to(baseline, (n_rows, n_cols)).copy()
        arr = self._arr
        if self._format == "csc":
            _fill_normalized_major_is_col(
                arr.major_ptr,
                arr.values,
                arr.value_ptr,
                arr.indices,
                self.row_scale,
                self.gene_scale,
                self.col_mean,
                self.col_post_scale,
                self.recipe.g_code,
                out,
            )
        else:
            _fill_normalized_major_is_row(
                arr.major_ptr,
                arr.values,
                arr.value_ptr,
                arr.indices,
                self.row_scale,
                self.gene_scale,
                self.col_mean,
                self.col_post_scale,
                self.recipe.g_code,
                out,
            )
        return out

    def to_scipy_sparse(self, dtype: npt.DTypeLike = np.float64) -> Any:
        """The uncentered, scaled sparse ``Delta`` term, as a real scipy sparse array.

        **Not the normalized matrix when the recipe centers.** It omits
        :attr:`means`, the value every structural zero carries once centered;
        ``parafac2``, ``scanpy`` and ``pearson`` all center. The whole matrix
        is ``to_scipy_sparse().toarray() - means``, or :meth:`toarray`.

        Same sparsity pattern as the underlying raw array (a ``csr_array``
        for a VCSR-backed view, ``csc_array`` for VCSC), with :attr:`means`
        left to subtract externally -- see :attr:`means`. Useful for handing
        this view to code (such as ``parafac2``'s CuPy/MLX GPU backends)
        that only knows how to move a plain NumPy/SciPy array onto a device,
        rather than this view's own ``__matmul__``/``__rmatmul__``.

        Parameters
        ----------
        dtype : numpy dtype-like, default ``np.float64``
            Dtype of the returned array's ``data`` (values only; the index
            arrays are always the smallest of int32/int64 that fits ``nnz``
            and the shape, chosen automatically). Pass e.g. ``np.float32`` to
            materialize directly in a lower-precision dtype instead of
            materializing at float64 and downcasting afterwards, which
            briefly holds both the float64 and downcast copies in memory at
            once for no benefit when the caller only ever wanted the
            smaller dtype (e.g. to match a GPU backend's own float32
            working precision).
        """
        import scipy.sparse as sp

        arr = self._arr
        data = np.empty(arr.nnz, dtype=dtype)
        if self._format == "csc":
            _materialize_delta_major_is_col(
                arr.major_ptr,
                arr.values,
                arr.value_ptr,
                arr.indices,
                self.row_scale,
                self.gene_scale,
                self.col_post_scale,
                self.recipe.g_code,
                data,
            )
            ctor = sp.csc_array
        else:
            _materialize_delta_major_is_row(
                arr.major_ptr,
                arr.values,
                arr.value_ptr,
                arr.indices,
                self.row_scale,
                self.gene_scale,
                self.col_post_scale,
                self.recipe.g_code,
                data,
            )
            ctor = sp.csr_array

        # scipy promotes indices and indptr to a common width, so both must be
        # narrowed together for int32 to survive; ``astype(copy=False)`` leaves
        # ``arr.indices`` shared (no copy) when it is already the right width.
        idx_dtype = _scipy_index_dtype(arr.nnz, self.shape)
        indptr = arr.value_ptr[arr.major_ptr].astype(idx_dtype, copy=False)
        indices = arr.indices.astype(idx_dtype, copy=False)
        return ctor((data, indices, indptr), shape=self.shape)

    def to_gpu(self) -> Any:
        """This view, moved onto the current CUDA device -- see :mod:`vsparse._cuda`.

        Returns a :class:`~vsparse._cuda.CudaNormalizedView`, which keeps the
        value-compressed layout on the device (no one-float-per-nonzero
        expansion) and supports the same ``@``/``__rmatmul__`` this view does,
        in float32. Requires CuPy: ``pip install vsparse[cuda]``.
        """
        from vsparse._cuda import to_gpu

        return to_gpu(self)

    def norm_sq(self) -> float:
        """Squared Frobenius norm of the full normalized matrix, in ``O(nnz + n_cols)``."""
        arr = self._arr
        args = (
            arr.major_ptr,
            arr.values,
            arr.value_ptr,
            arr.indices,
            self.row_scale,
            self.gene_scale,
            self.col_mean,
            self.col_post_scale,
            self.recipe.g_code,
        )
        if self._format == "csc":
            total_sq, total_cross = _norm_sq_terms_major_is_col(*args)
        else:
            total_sq, total_cross = _norm_sq_terms_major_is_row(*args)

        n_rows = self.shape[0]
        offset_sq_sum = float(np.sum(self.means**2))
        return float(total_sq - 2.0 * total_cross + n_rows * offset_sq_sum)

    def slice_norms(self, condition_idxs: Any, n_cond: int) -> np.ndarray:
        """Per-condition Frobenius norm of the normalized matrix's rows.

        Parameters
        ----------
        condition_idxs : array-like of int
            Condition index (in ``[0, n_cond)``) for each row.
        n_cond : int
            The total number of conditions.

        Returns
        -------
        np.ndarray
            Length-``n_cond`` array of each condition's rows' Frobenius norm.
        """
        idxs = np.asarray(condition_idxs, dtype=np.int64)
        arr = self._arr
        nthreads = numba.get_num_threads()
        args = (
            arr.major_ptr,
            arr.values,
            arr.value_ptr,
            arr.indices,
            self.row_scale,
            self.gene_scale,
            self.col_mean,
            self.col_post_scale,
            self.recipe.g_code,
            idxs,
            n_cond,
            nthreads,
        )
        if self._format == "csc":
            total_sq, total_cross = _slice_norm_terms_major_is_col(*args)
        else:
            total_sq, total_cross = _slice_norm_terms_major_is_row(*args)

        counts = np.bincount(idxs, minlength=n_cond).astype(np.float64)
        offset_sq_sum = float(np.sum(self.means**2))
        sq = total_sq - 2.0 * total_cross + counts * offset_sq_sum
        return np.sqrt(np.clip(sq, 0.0, None))

    def sum(self, axis: int | None = None) -> np.ndarray | float:
        """Sum of the normalized matrix along ``axis`` (0=rows, 1=columns), or overall if ``None``."""
        n_rows, n_cols = self.shape
        view: Any = self
        if axis is None:
            if n_rows == 0 or n_cols == 0:
                return 0.0
            if self._format == "csr":
                return float(np.sum(view @ np.ones(n_cols, dtype=np.float64)))
            return float(np.sum(np.ones(n_rows, dtype=np.float64) @ view))
        if axis == 0:
            return np.asarray(np.ones(n_rows, dtype=np.float64) @ view, dtype=np.float64)
        if axis == 1:
            return np.asarray(view @ np.ones(n_cols, dtype=np.float64), dtype=np.float64)
        raise ValueError(f"axis must be None, 0, or 1, got {axis!r}")

    def mean(self, axis: int | None = None) -> np.ndarray | float:
        """Mean of the normalized matrix along ``axis`` (0=rows, 1=columns), or overall if ``None``."""
        n_rows, n_cols = self.shape
        if axis is None:
            total = n_rows * n_cols
            return float(self.sum()) / total if total else float("nan")
        if axis not in (0, 1):
            raise ValueError(f"axis must be None, 0, or 1, got {axis!r}")
        denom = n_rows if axis == 0 else n_cols
        out_len = n_cols if axis == 0 else n_rows
        return (
            np.asarray(self.sum(axis=axis), dtype=np.float64) / denom
            if denom
            else np.full(out_len, float("nan"))
        )

    def as_linear_operator(self) -> Any:
        """Wrap this normalized view in a :class:`scipy.sparse.linalg.LinearOperator`."""
        from scipy.sparse.linalg import LinearOperator

        op_cls: Any = LinearOperator
        view: Any = self
        return op_cls(
            shape=self.shape,
            dtype=np.dtype(np.float64),
            matvec=lambda x: view @ x,
            rmatvec=lambda x: x @ view,
            matmat=lambda X: view @ X,
            rmatmat=lambda Y: (Y.T @ view).T,
        )

    # -- zero-copy block slicing (#77) & selection (#78) ----------------------

    def major_slice(self, start: int, end: int) -> Any:
        """Zero-copy normalized view of contiguous major-axis slices ``[start, end)``.

        Shares ``values``/``indices`` and per-minor statistics with ``self``;
        slices only the per-major statistic(s).
        """
        sub = self._arr.major_slice(start, end)
        n_major = self._arr.n_major
        s = int(start) + n_major if int(start) < 0 else int(start)
        e = int(end) + n_major if int(end) < 0 else int(end)
        if self._format == "csr":
            return type(self)._from_internal_stats(
                sub,
                self.recipe,
                row_scale=self.row_scale[s:e],
                gene_scale=self.gene_scale,
                col_mean=self.col_mean,
                col_post_scale=self.col_post_scale,
                stale=self.stale,
            )
        return type(self)._from_internal_stats(
            sub,
            self.recipe,
            row_scale=self.row_scale,
            gene_scale=self.gene_scale[s:e],
            col_mean=self.col_mean[s:e],
            col_post_scale=self.col_post_scale[s:e],
            stale=self.stale,
        )

    def nnz_blocks(self, max_nnz: int) -> list[tuple[int, int]]:
        """Partition the major axis into ``(start, end)`` ranges of at most ``max_nnz`` nonzeros."""
        return self._arr.nnz_blocks(max_nnz)

    def iter_blocks(self, max_nnz: int, *, gpu: bool = False):
        """Yield zero-copy block views (or GPU block views if ``gpu=True``) covering ``self``."""
        for start, end in self.nnz_blocks(max_nnz):
            block = self.major_slice(start, end)
            yield block.to_gpu() if gpu else block

    def select(
        self, rows: Any = slice(None), cols: Any = slice(None), *, recalculate: bool = True
    ) -> Any:
        """A normalized view of the selected sub-array.

        Returns a view, not a dense array, so it still composes with
        ``@``/:meth:`toarray` without ever materializing the selection.

        Parameters
        ----------
        recalculate
            If ``True`` (the default), statistics are recomputed fresh from
            the selected sub-array -- a column selection then re-derives
            read depth from only the selected columns, which is rarely what
            a caller wants (select genes first and normalize after if it
            matters). If ``False``, this view's *existing* statistics are
            reused instead: ``row_scale``/``a`` sliced by ``rows`` (a
            per-cell quantity, so subsetting is exact, not an
            approximation), and the per-gene statistics (``gene_scale``/
            ``col_mean``/``col_post_scale``, i.e. ``b``/``c``/``s``) sliced
            by ``cols`` unchanged. This is the right choice for evaluating a
            model fit on a held-out slice against statistics computed on
            the whole (or a different) array -- e.g. bi-cross-validation
            scoring a test block against train-derived statistics -- and,
            unlike bracket indexing (:meth:`__getitem__`), stays a lazy view
            no matter how large the selection is: nothing gets materialized
            until (and unless) the caller calls :meth:`toarray` or `@`s it,
            and even then the O(nnz) work is bounded, not an eager dense
            allocation sized to the selection.
        """
        row_key, col_key = _prep_key(rows), _prep_key(cols)
        sub: Any = self._arr[row_key, col_key]
        if not isinstance(sub, type(self._arr)):
            sub = type(self._arr).from_scipy(sub)
        if not recalculate:
            return type(self)._from_internal_stats(
                sub,
                self.recipe,
                row_scale=np.asarray(self.row_scale)[row_key],
                gene_scale=np.asarray(self.gene_scale)[col_key],
                col_mean=np.asarray(self.col_mean)[col_key],
                col_post_scale=np.asarray(self.col_post_scale)[col_key],
                stale=self.stale,
            )
        return type(self)(sub, self.recipe)

    # -- on-the-fly elementwise access ------------------------------------------

    def __getitem__(self, key: Any) -> np.ndarray:
        """``toarray()[key]``, computed on the fly without materializing the full matrix.

        Applies this view's statistics, so it is not the same as normalizing
        the selected sub-matrix; use :meth:`select` for that.
        """
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError(f"{type(self).__name__} arrays are 2-D")
            row_key, col_key = key
        else:
            row_key, col_key = key, slice(None)

        row_key = _prep_key(row_key)
        col_key = _prep_key(col_key)

        dense_raw = self._arr[row_key, col_key].toarray().astype(np.float64)
        rs = np.asarray(self.row_scale)[row_key].reshape(-1, 1)
        gs = np.asarray(self.gene_scale)[col_key].reshape(1, -1)
        cm = np.asarray(self.col_mean)[col_key].reshape(1, -1)
        s = np.asarray(self.col_post_scale)[col_key].reshape(1, -1)

        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = np.where(gs > 0.0, dense_raw / rs / gs, 0.0)
        return (_g_np(scaled, self.recipe.g_code) - cm) * s

    # -- matrix products ------------------------------------------------------

    def __matmul__(self, other: Any) -> Any:
        """``self @ other`` for a dense ``other`` -- see :mod:`vsparse._vcs_matmul`."""
        from vsparse._vcs_matmul import normalized_at_dense

        return normalized_at_dense(self, other)

    def __rmatmul__(self, other: Any) -> Any:
        """``other @ self`` for a dense ``other`` -- see :mod:`vsparse._vcs_matmul`."""
        from vsparse._vcs_matmul import dense_at_normalized

        return dense_at_normalized(self, other)

    # -- explicitly-unsupported operations ------------------------------------

    def _unsupported(self, op: str) -> Any:
        raise RuntimeError(
            f"{op} is not supported on {type(self).__name__}. Call .toarray() first if you need it."
        )

    def __add__(self, other: Any) -> Any:
        return self._unsupported("addition")

    __radd__ = __add__

    def __sub__(self, other: Any) -> Any:
        return self._unsupported("subtraction")

    def __mul__(self, other: Any) -> Any:
        return self._unsupported("multiplication")

    __rmul__ = __mul__


class VCSCArrayNormalized(NormalizedViewBase):
    """Read-depth-normalized, log-transformed, mean-centered view of a :class:`~vsparse.VCSCArray`."""

    __slots__ = ()
    _format = "csc"


class VCSRArrayNormalized(NormalizedViewBase):
    """Read-depth-normalized, log-transformed, mean-centered view of a :class:`~vsparse.VCSRArray`."""

    __slots__ = ()
    _format = "csr"
