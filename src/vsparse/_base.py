"""Value-Compressed Sparse Column/Row array types.

VCSC/VCSR are compressed-sparse layouts, inspired by IVSparse's VCSC
(https://github.com/Seth-Wolfgang/IVSparse), that additionally deduplicate
the stored values within each major-axis slice (columns for VCSC, rows for
VCSR). Instead of one stored value per nonzero, each unique value in a
slice is stored once alongside the list of minor-axis indices that share
it. This is a strict win in memory whenever values repeat heavily within a
slice, as is common for integer count matrices (e.g. single-cell RNA-seq
counts).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

from vsparse import _construct, _ops, _stats
from vsparse._indexutils import is_full_slice as _is_full_slice
from vsparse._indexutils import normalize_major_idx as _normalize_major_idx
from vsparse._indexutils import smallest_index_dtype as _smallest_index_dtype
from vsparse._norm_common import DEFAULT_RECIPE as _DEFAULT_RECIPE
from vsparse._norm_common import Recipe as _Recipe
from vsparse._norm_common import _NormCache

__all__ = ["VCSCArray", "VCSRArray"]


class _VCSBase:
    """Shared implementation for :class:`VCSCArray` and :class:`VCSRArray`.

    Subclasses fix ``_format`` to ``"csc"`` or ``"csr"``, which determines
    whether the major axis (the axis whose slices are value-compressed) is
    columns or rows.
    """

    _format: str

    # Tell numpy to defer binary operators (e.g. ndarray @ VCSCArray) to our
    # __rmatmul__/__rmul__ instead of trying to broadcast us as an ndarray.
    __array_ufunc__ = None

    __slots__ = ("_norm_cache", "_stats", "indices", "major_ptr", "shape", "value_ptr", "values")

    def __init__(
        self,
        shape: tuple[int, int],
        major_ptr: np.ndarray,
        values: np.ndarray,
        value_ptr: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        n_major, n_minor = self._swap(shape)
        major_ptr = np.asarray(major_ptr, dtype=np.int64)
        value_ptr = np.asarray(value_ptr, dtype=np.int64)
        values = np.asarray(values)
        indices = np.asarray(indices)

        if major_ptr.shape[0] != n_major + 1:
            raise ValueError(f"major_ptr has length {major_ptr.shape[0]}, expected {n_major + 1}")
        if value_ptr.shape[0] != values.shape[0] + 1:
            raise ValueError("value_ptr must have length len(values) + 1")
        if major_ptr[-1] != values.shape[0]:
            raise ValueError("major_ptr[-1] must equal len(values)")
        if value_ptr[-1] != indices.shape[0]:
            raise ValueError("value_ptr[-1] must equal len(indices)")
        if not _ops.indices_in_bounds(indices, n_minor):
            raise ValueError("indices out of bounds for the given shape")

        # Narrow after the bounds check above, so an out-of-range index is
        # rejected rather than silently truncated by the cast.
        idx_dtype = _smallest_index_dtype(n_minor)
        if idx_dtype.itemsize < indices.dtype.itemsize:
            indices = indices.astype(idx_dtype, copy=False)

        self.shape = (int(shape[0]), int(shape[1]))
        self.major_ptr = major_ptr
        self.values = values
        self.value_ptr = value_ptr
        self.indices = indices
        self._norm_cache = _NormCache()
        self._stats: _stats.VCSStats | None = None

    @classmethod
    def _from_validated(
        cls,
        shape: tuple[int, int],
        major_ptr: np.ndarray,
        values: np.ndarray,
        value_ptr: np.ndarray,
        indices: np.ndarray,
    ) -> _VCSBase:
        """Build without re-scanning ``indices`` for bounds (for internal ops on validated arrays)."""
        self = object.__new__(cls)
        self.shape = (int(shape[0]), int(shape[1]))
        self.major_ptr = major_ptr
        self.values = values
        self.value_ptr = value_ptr
        self.indices = indices
        self._norm_cache = _NormCache()
        self._stats = None
        return self

    # -- axis bookkeeping ------------------------------------------------

    @classmethod
    def _swap(cls, shape: tuple[int, int]) -> tuple[int, int]:
        """Return ``(n_major, n_minor)`` for the given ``(n_rows, n_cols)``."""
        n_rows, n_cols = shape
        return (n_cols, n_rows) if cls._format == "csc" else (n_rows, n_cols)

    @property
    def n_major(self) -> int:
        return self._swap(self.shape)[0]

    @property
    def n_minor(self) -> int:
        return self._swap(self.shape)[1]

    @property
    def nnz(self) -> int:
        return int(self.indices.shape[0])

    @property
    def dtype(self) -> np.dtype:
        return self.values.dtype

    @property
    def n_unique(self) -> int:
        """Number of stored (major-slice, unique-value) entries."""
        return int(self.values.shape[0])

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        cls = type(self).__name__
        return (
            f"<{cls} shape={self.shape} dtype={self.dtype} nnz={self.nnz} n_unique={self.n_unique}>"
        )

    @property
    def stats(self) -> _stats.VCSStats:
        """Per-row/per-column totals and nonzero counts -- see :mod:`vsparse._stats`.

        Computed on first access (``O(nnz)``) and kept, or restored from the
        sidecar of a file written by :meth:`~vsparse.VCSCAnnData.write_h5ad`/
        :meth:`~vsparse.VCSCAnnData.write_zarr`. Normalization reads its
        per-cell/per-gene scales (``a``/``b``) from here.
        """
        if self._stats is None:
            self._stats = _stats.compute_stats(self)
        return self._stats

    def copy(self):
        out = type(self)(
            self.shape,
            self.major_ptr.copy(),
            self.values.copy(),
            self.value_ptr.copy(),
            self.indices.copy(),
        )
        out._stats = self._stats  # same data, so the same (read-only) statistics
        return out

    # -- construction / conversion ---------------------------------------

    @classmethod
    def from_scipy(cls, mat) -> _VCSBase:
        """Build from any scipy sparse array/matrix (converted internally)."""
        mat = mat.tocsc() if cls._format == "csc" else mat.tocsr()
        n_major, n_minor = cls._swap(mat.shape)
        major_ptr, values, value_ptr, indices = _construct.compress(
            mat.indptr, mat.indices, mat.data, n_major, n_minor
        )
        return cls(mat.shape, major_ptr, values, value_ptr, indices)

    def to_scipy(self):
        """Decompress to the equivalent scipy ``csc_array``/``csr_array``."""
        n_major, _n_minor = self._swap(self.shape)
        major_ptr, indices, data = _construct.decompress(
            self.major_ptr, self.values, self.value_ptr, self.indices, n_major
        )
        cls = sp.csc_array if self._format == "csc" else sp.csr_array
        return cls((data, indices, major_ptr), shape=self.shape)

    def to_csc(self) -> sp.csc_array:
        return self.to_scipy().tocsc()

    def to_csr(self) -> sp.csr_array:
        return self.to_scipy().tocsr()

    def toarray(self) -> np.ndarray:
        return self.to_scipy().toarray()

    def astype(self, dtype: Any, copy: bool = True) -> _VCSBase:
        """Cast the stored values to ``dtype``. Structural zeros stay zero implicitly."""
        dtype = np.dtype(dtype)
        if not copy and dtype == self.dtype:
            return self
        return type(self)(
            self.shape,
            self.major_ptr.copy(),
            self.values.astype(dtype),
            self.value_ptr.copy(),
            self.indices.copy(),
        )

    # -- structural ops ----------------------------------------------------

    @property
    def T(self) -> _VCSBase:
        """Transpose. Free: shares buffers and swaps the VCSC/VCSR dual class."""
        other_cls = VCSRArray if self._format == "csc" else VCSCArray
        return other_cls(
            (self.shape[1], self.shape[0]),
            self.major_ptr,
            self.values,
            self.value_ptr,
            self.indices,
        )

    def transpose(self) -> _VCSBase:
        return self.T

    def _transpose_major(self) -> _VCSBase:
        """Convert to the other VCS format (VCSC<->VCSR) of the *same* shape.

        Unlike :attr:`T` (free: reinterprets the same buffers as the
        transposed matrix), this physically re-groups the stored values by
        the other axis -- see :func:`vsparse._construct.transpose_major`. Used
        to give a major-aligned (parallel-safe, no scatter) kernel something
        to run against, in the direction the array wasn't built for.
        """
        other_cls = VCSRArray if self._format == "csc" else VCSCArray
        major_ptr, values, value_ptr, indices = _construct.transpose_major(
            self.major_ptr, self.values, self.value_ptr, self.indices, self.n_minor
        )
        return other_cls(self.shape, major_ptr, values, value_ptr, indices)

    def normalized(self, view: str | _Recipe = _DEFAULT_RECIPE, *, recalculate: bool = True) -> Any:
        """A normalized *view* of this array -- see :mod:`vsparse._vcs_norm`/:mod:`vsparse._norm_common`.

        Parameters
        ----------
        view
            Which normalization recipe to apply: the name of one of
            :data:`vsparse._norm_common.RECIPES` (``"raw"``, ``"cp10k_log1p"``,
            ``"parafac2"`` (the default), ``"scanpy"``, ``"pearson"``), or a
            :class:`~vsparse._norm_common.Recipe` built by the caller.
        recalculate
            If ``True`` (the default), (re)compute the recipe's statistics
            fresh from this array. If ``False``, reuse a previously computed
            view for ``view`` on this same array, if one exists (from an
            earlier ``.normalized(view, ...)`` call, with any value of
            ``recalculate``) -- this is how switching between recipes avoids
            recomputing each one every time. If no such view has been
            computed yet, one is still computed (there is nothing to reuse).
            The cache holds at most
            :data:`~vsparse._norm_common.NORM_CACHE_MAXSIZE` recipes, and holds
            each view weakly -- see :class:`~vsparse._norm_common._NormCache`.
        """
        from vsparse._norm_common import resolve_recipe
        from vsparse._vcs_norm import VCSCArrayNormalized, VCSRArrayNormalized

        recipe = resolve_recipe(view)
        cache = self._norm_cache
        if not recalculate:
            cached = cache.get(recipe, self)
            if cached is not None:
                return cached

        cls = VCSCArrayNormalized if self._format == "csc" else VCSRArrayNormalized
        result = cls(self, recipe)
        cache.put(recipe, result)
        return result

    def log1p(self) -> _VCSBase:
        """Elementwise ``log1p``. Structural zeros stay zero implicitly."""
        return type(self)(
            self.shape,
            self.major_ptr.copy(),
            np.log1p(self.values),
            self.value_ptr.copy(),
            self.indices.copy(),
        )

    # -- reductions -----------------------------------------------------------

    def _major_sums(self) -> np.ndarray:
        """Per-major-slice totals -- cheap, doesn't touch ``indices``."""
        group_sizes = np.diff(self.value_ptr)
        weighted = self.values.astype(np.float64) * group_sizes
        group_of_major = np.repeat(np.arange(self.n_major, dtype=np.int64), np.diff(self.major_ptr))
        return np.bincount(group_of_major, weights=weighted, minlength=self.n_major)

    def _minor_sums(self) -> np.ndarray:
        """A parallel scatter-add over every nonzero to get per-minor-index totals."""
        return _ops.minor_sums(
            self.values,
            self.value_ptr,
            self.indices,
            self.n_minor,
            _ops.accumulator_threads(self.n_minor),
        )

    def sum(self, axis: int | None = None) -> np.ndarray | float:
        """Sum of (structural) values along ``axis`` (0=rows, 1=columns), or overall if ``None``."""
        if axis is None:
            group_sizes = np.diff(self.value_ptr)
            return float(np.sum(self.values.astype(np.float64) * group_sizes))
        if axis not in (0, 1):
            raise ValueError(f"axis must be None, 0, or 1, got {axis!r}")
        # axis=0 reduces over rows (column totals); axis=1 reduces over
        # columns (row totals). Major-slice totals are column totals for
        # VCSC (major=columns) and row totals for VCSR (major=rows).
        major_axis = 0 if self._format == "csc" else 1
        return self._major_sums() if axis == major_axis else self._minor_sums()

    def _major_nnz(self) -> np.ndarray:
        """Per-major-slice stored-element counts -- doesn't touch ``indices``."""
        return (self.value_ptr[self.major_ptr[1:]] - self.value_ptr[self.major_ptr[:-1]]).astype(
            np.int64
        )

    def _minor_nnz(self) -> np.ndarray:
        """A parallel scatter over every nonzero to get per-minor-index counts."""
        return _ops.minor_counts(
            self.value_ptr,
            self.indices,
            self.n_minor,
            _ops.accumulator_threads(self.n_minor),
        )

    def getnnz(self, axis: int | None = None) -> np.ndarray | int:
        """Count of stored elements along ``axis``, or overall if ``None``."""
        if axis is None:
            return self.nnz
        if axis not in (0, 1):
            raise ValueError(f"axis must be None, 0, or 1, got {axis!r}")
        major_axis = 0 if self._format == "csc" else 1
        return self._major_nnz() if axis == major_axis else self._minor_nnz()

    def count_nonzero(self) -> int:
        """Count of stored elements that are actually nonzero (unlike :attr:`nnz`/``getnnz``)."""
        group_sizes = np.diff(self.value_ptr)
        return int(np.sum(group_sizes[self.values != 0]))

    def mean(self, axis: int | None = None) -> np.ndarray | float:
        """Mean of (structural + implicit-zero) values along ``axis``, or overall if ``None``."""
        if axis is None:
            total = self.shape[0] * self.shape[1]
            return self.sum() / total if total else float("nan")
        if axis not in (0, 1):
            raise ValueError(f"axis must be None, 0, or 1, got {axis!r}")
        denom = self.shape[0] if axis == 0 else self.shape[1]
        return self.sum(axis=axis) / denom if denom else np.full(0, float("nan"))

    def sampled_dot(self, u: Any, v: Any, *, gpu: bool = False) -> np.ndarray:
        """Sampled dense-dense dot product ``u[i] @ v[j]`` at every stored nonzero.

        Returns a 1-D array of length :attr:`nnz` aligned with :attr:`indices`.
        """
        return sampled_dot(self, u, v, gpu=gpu)

    def as_linear_operator(self) -> Any:
        """Wrap this array in a :class:`scipy.sparse.linalg.LinearOperator`."""
        from scipy.sparse.linalg import LinearOperator

        op_cls: Any = LinearOperator
        return op_cls(
            shape=self.shape,
            dtype=np.dtype(self.dtype),
            matvec=lambda x: self @ x,
            rmatvec=lambda x: x @ self,
            matmat=lambda X: self @ X,
            rmatmat=lambda Y: (Y.T @ self).T,
        )

    # -- grouped (per-condition) reductions ---------------------------------

    def group_sum(
        self, group_idxs: Any, n_groups: int, axis: int = 0, *, total: bool = False
    ) -> np.ndarray:
        """Sum of values within each group of rows (``axis=0``) or columns (``axis=1``).

        The grouped counterpart of :meth:`sum`: where ``sum(axis=0)``
        collapses every row into one, ``group_sum(group_idxs, n_groups,
        axis=0)`` collapses the rows into ``n_groups`` bins, one per label --
        e.g. per-condition (per-sample) gene totals given each cell's
        condition. See :mod:`vsparse._grouped` for the kernels.

        Grouping along the major axis (rows for :class:`VCSRArray`, columns
        for :class:`VCSCArray`) with ``total=True`` never reads ``indices``,
        like :meth:`sum`'s major-axis path, so per-condition depth is nearly
        free.

        Parameters
        ----------
        group_idxs : array-like of int
            Group label, in ``[0, n_groups)``, of each row (``axis=0``,
            length ``shape[0]``) or column (``axis=1``, length ``shape[1]``).
            Labels need not be sorted or contiguous, and groups may be empty.
        n_groups : int
            The total number of groups.
        axis : {0, 1}, default 0
            The axis that ``group_idxs`` labels and that is collapsed into
            groups.
        total : bool, default False
            If ``True``, also sum over the other axis, giving each group's
            grand total.

        Returns
        -------
        np.ndarray
            ``float64``. With ``total=False``, shape ``(n_groups, shape[1])``
            for ``axis=0`` or ``(shape[0], n_groups)`` for ``axis=1``; with
            ``total=True``, shape ``(n_groups,)``.

        Examples
        --------
        >>> import numpy as np, scipy.sparse as sp
        >>> from vsparse import VCSRArray
        >>> x = VCSRArray.from_scipy(sp.csr_array(np.array([[1, 0], [2, 3], [0, 4]])))
        >>> x.group_sum([0, 1, 0], 2)  # rows 0 and 2 form group 0
        array([[1., 4.],
               [2., 3.]])
        >>> x.group_sum([0, 1, 0], 2, total=True)
        array([5., 5.])
        """
        from vsparse import _grouped

        groups, n_groups, axis = _grouped.validate_groups(self, group_idxs, n_groups, axis)
        return _grouped.group_reduce(self, groups, n_groups, axis, total=total, count=False)

    def group_nnz(
        self, group_idxs: Any, n_groups: int, axis: int = 0, *, total: bool = False
    ) -> np.ndarray:
        """Count of stored elements within each group of rows (``axis=0``) or columns (``axis=1``).

        The grouped counterpart of :meth:`getnnz` -- e.g. per-condition
        n-cells-by-counts for each gene. Takes the same arguments as
        :meth:`group_sum` and returns the same shapes, as ``int64``. Like
        :meth:`getnnz`, explicitly stored zeros are counted.
        """
        from vsparse import _grouped

        groups, n_groups, axis = _grouped.validate_groups(self, group_idxs, n_groups, axis)
        out = _grouped.group_reduce(self, groups, n_groups, axis, total=total, count=True)
        return out.astype(np.int64)

    def group_mean(
        self, group_idxs: Any, n_groups: int, axis: int = 0, *, total: bool = False
    ) -> np.ndarray:
        """Mean (including implicit zeros) within each group of rows (``axis=0``) or columns (``axis=1``).

        The grouped counterpart of :meth:`mean`: :meth:`group_sum` divided by
        the number of rows (or columns) in each group, and with
        ``total=True`` also by the length of the other axis. Takes the same
        arguments as :meth:`group_sum` and returns the same shapes. An empty
        group's mean is ``nan``.
        """
        from vsparse import _grouped

        groups, n_groups, axis = _grouped.validate_groups(self, group_idxs, n_groups, axis)
        sums = _grouped.group_reduce(self, groups, n_groups, axis, total=total, count=False)
        denom = _grouped.group_counts(groups, n_groups).astype(np.float64)
        if total:
            denom *= self.shape[1 - axis]
        elif axis == 0:
            denom = denom[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            return sums / denom

    def _reduce_initial(self, kind: str) -> Any:
        """Identity element for a max/min reduction over ``self.values.dtype``."""
        dt = self.values.dtype
        if np.issubdtype(dt, np.integer):
            return np.iinfo(dt).min if kind == "max" else np.iinfo(dt).max
        return -np.inf if kind == "max" else np.inf

    def _major_reduce(self, ufunc: np.ufunc, initial: Any) -> np.ndarray:
        """Per-major-slice max/min, accounting for implicit zeros in sparse slices."""
        out = np.full(self.n_major, initial, dtype=self.values.dtype)
        group_of_major = np.repeat(np.arange(self.n_major, dtype=np.int64), np.diff(self.major_ptr))
        ufunc.at(out, group_of_major, self.values)
        nnz_per_major = self.value_ptr[self.major_ptr[1:]] - self.value_ptr[self.major_ptr[:-1]]
        not_dense = nnz_per_major < self.n_minor
        out[not_dense] = ufunc(out[not_dense], 0)
        return out

    def _minor_reduce(self, ufunc: np.ufunc, initial: Any) -> np.ndarray:
        """Per-minor-index max/min, accounting for implicit zeros in sparse slices."""
        out, counts = _ops.minor_extrema(
            self.values, self.value_ptr, self.indices, self.n_minor, initial, ufunc is np.maximum
        )
        # A minor index missing from some major slice has a structural zero
        # competing in the reduction.
        not_dense = counts < self.n_major
        out[not_dense] = ufunc(out[not_dense], 0)
        return out

    def _reduce(self, ufunc: np.ufunc, kind: str, axis: int | None) -> np.ndarray | Any:
        initial = self._reduce_initial(kind)
        if axis is None:
            m = ufunc.reduce(self.values, initial=initial) if self.values.size else initial
            if self.nnz < self.shape[0] * self.shape[1]:
                m = ufunc(m, 0)
            return m.item() if hasattr(m, "item") else m
        if axis not in (0, 1):
            raise ValueError(f"axis must be None, 0, or 1, got {axis!r}")
        major_axis = 0 if self._format == "csc" else 1
        return (
            self._major_reduce(ufunc, initial)
            if axis == major_axis
            else self._minor_reduce(ufunc, initial)
        )

    def max(self, axis: int | None = None) -> np.ndarray | Any:
        """Maximum value (including implicit zeros) along ``axis``, or overall if ``None``."""
        return self._reduce(np.maximum, "max", axis)

    def min(self, axis: int | None = None) -> np.ndarray | Any:
        """Minimum value (including implicit zeros) along ``axis``, or overall if ``None``."""
        return self._reduce(np.minimum, "min", axis)

    # -- elementwise arithmetic ----------------------------------------------

    def _elementwise(self, other: Any, op_name: str) -> _VCSBase | np.ndarray:
        """Fall back to scipy to compute an elementwise binary op, re-wrapping a sparse result."""
        other_arg = other.to_scipy() if isinstance(other, _VCSBase) else other
        self_scipy = self.to_scipy()
        if op_name == "multiply":
            result = self_scipy.multiply(other_arg)
        else:
            result = getattr(self_scipy, op_name)(other_arg)
        if result is NotImplemented:
            return NotImplemented
        if sp.issparse(result):
            return type(self).from_scipy(result)
        return np.asarray(result)

    def __add__(self, other):
        if np.isscalar(other):
            if other == 0:
                return self.copy()
            raise NotImplementedError("adding a nonzero scalar to a sparse array is not supported")
        return self._elementwise(other, "__add__")

    __radd__ = __add__

    def __sub__(self, other):
        if np.isscalar(other):
            if other == 0:
                return self.copy()
            raise NotImplementedError(
                "subtracting a nonzero scalar from a sparse array is not supported"
            )
        return self._elementwise(other, "__sub__")

    def __rsub__(self, other):
        if np.isscalar(other):
            if other == 0:
                return -self
            raise NotImplementedError(
                "subtracting a sparse array from a nonzero scalar is not supported"
            )
        other_arg = other.to_scipy() if isinstance(other, _VCSBase) else other
        result = other_arg - self.to_scipy()
        if sp.issparse(result):
            return type(self).from_scipy(result)
        return np.asarray(result)

    def multiply(self, other) -> _VCSBase | np.ndarray:
        """Elementwise multiplication (matches scipy's sparse-array ``.multiply``)."""
        return self * other

    # -- scalar arithmetic --------------------------------------------------

    def _empty_like(self) -> _VCSBase:
        n_major, _ = self._swap(self.shape)
        return type(self)(
            self.shape,
            np.zeros(n_major + 1, dtype=np.int64),
            np.empty(0, dtype=self.values.dtype),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=self.indices.dtype),
        )

    def __mul__(self, other):
        if np.isscalar(other):
            if other == 0:
                return self._empty_like()
            return type(self)(
                self.shape,
                self.major_ptr.copy(),
                self.values * other,
                self.value_ptr.copy(),
                self.indices.copy(),
            )
        return self._elementwise(other, "multiply")

    __rmul__ = __mul__

    def __truediv__(self, other):
        if np.isscalar(other):
            return type(self)(
                self.shape,
                self.major_ptr.copy(),
                self.values / other,
                self.value_ptr.copy(),
                self.indices.copy(),
            )
        return self._elementwise(other, "__truediv__")

    def __neg__(self):
        return self * -1

    # -- matrix products -----------------------------------------------------

    def _dot_right(self, x: np.ndarray) -> np.ndarray:
        """Compute ``self @ x`` for 1-D ``x`` of length ``n_cols``."""
        n_major, n_minor = self._swap(self.shape)
        args = (self.major_ptr, self.values, self.value_ptr, self.indices)
        if self._format == "csc":
            return _ops.major_matvec(*args, x, n_major, n_minor)
        return _ops.minor_matvec(*args, x, n_major)

    def _dot_left(self, x: np.ndarray) -> np.ndarray:
        """Compute ``x @ self`` for 1-D ``x`` of length ``n_rows``."""
        n_major, _n_minor = self._swap(self.shape)
        args = (self.major_ptr, self.values, self.value_ptr, self.indices)
        if self._format == "csc":
            return _ops.minor_matvec(*args, x, n_major)
        return _ops.major_matvec(*args, x, n_major, self.shape[1])

    def _dot_right_mat(self, b: np.ndarray) -> np.ndarray:
        n_major, n_minor = self._swap(self.shape)
        args = (self.major_ptr, self.values, self.value_ptr, self.indices)
        if self._format == "csc":
            return _ops.major_matmat(*args, b, n_major, n_minor)
        return _ops.minor_matmat(*args, b.T, n_major).T

    def _dot_left_mat(self, b: np.ndarray) -> np.ndarray:
        n_major, n_minor = self._swap(self.shape)
        args = (self.major_ptr, self.values, self.value_ptr, self.indices)
        if self._format == "csc":
            return _ops.minor_matmat(*args, b, n_major)
        return _ops.major_matmat(*args, b.T, n_major, n_minor).T

    def __matmul__(self, other):
        other_arr = np.asarray(other)
        if other_arr.ndim == 1:
            if other_arr.shape[0] != self.shape[1]:
                raise ValueError(f"shapes {self.shape} and {other_arr.shape} not aligned")
            return self._dot_right(other_arr)
        if other_arr.ndim == 2:
            if other_arr.shape[0] != self.shape[1]:
                raise ValueError(f"shapes {self.shape} and {other_arr.shape} not aligned")
            return self._dot_right_mat(other_arr)
        return NotImplemented

    def __rmatmul__(self, other):
        other_arr = np.asarray(other)
        if other_arr.ndim == 1:
            if other_arr.shape[0] != self.shape[0]:
                raise ValueError(f"shapes {other_arr.shape} and {self.shape} not aligned")
            return self._dot_left(other_arr)
        if other_arr.ndim == 2:
            if other_arr.shape[1] != self.shape[0]:
                raise ValueError(f"shapes {other_arr.shape} and {self.shape} not aligned")
            return self._dot_left_mat(other_arr)
        return NotImplemented

    # -- zero-copy block slicing (#77) ----------------------------------------

    def major_slice(self, start: int, end: int) -> _VCSBase:
        """Zero-copy view of contiguous major-axis slices ``[start, end)``.

        Shares ``values`` and ``indices`` buffers with ``self`` (no copy),
        rebasing only the slice's ``major_ptr`` and ``value_ptr`` offsets.
        """
        n_major = self.n_major
        s = int(start)
        e = int(end)
        if s < 0:
            s += n_major
        if e < 0:
            e += n_major
        if not (0 <= s <= e <= n_major):
            raise IndexError(f"major_slice bounds ({start}, {end}) out of range for {n_major}")

        g0 = int(self.major_ptr[s])
        g1 = int(self.major_ptr[e])
        k0 = int(self.value_ptr[g0])
        k1 = int(self.value_ptr[g1])

        new_major_ptr = self.major_ptr[s : e + 1] - g0
        new_values = self.values[g0:g1]
        new_value_ptr = self.value_ptr[g0 : g1 + 1] - k0
        new_indices = self.indices[k0:k1]
        new_shape = (self.n_minor, e - s) if self._format == "csc" else (e - s, self.n_minor)
        return type(self)._from_validated(
            new_shape, new_major_ptr, new_values, new_value_ptr, new_indices
        )

    def nnz_blocks(self, max_nnz: int) -> list[tuple[int, int]]:
        """Partition the major axis into ``(start, end)`` ranges of at most ``max_nnz`` nonzeros.

        If a single major slice exceeds ``max_nnz`` nonzeros, it is placed in
        its own single-slice block ``(i, i + 1)``.
        """
        if max_nnz <= 0:
            raise ValueError(f"max_nnz must be positive, got {max_nnz}")
        n_major = self.n_major
        if n_major == 0:
            return []
        slice_nnz = self.value_ptr[self.major_ptr]
        blocks: list[tuple[int, int]] = []
        pos = 0
        while pos < n_major:
            target = int(slice_nnz[pos]) + max_nnz
            nxt = int(np.searchsorted(slice_nnz, target, side="right") - 1)
            if nxt <= pos:
                nxt = pos + 1
            blocks.append((pos, nxt))
            pos = nxt
        return blocks

    # -- indexing (#78) -------------------------------------------------------

    def _select_major(self, key: Any) -> _VCSBase:
        idx = np.ascontiguousarray(_normalize_major_idx(key, self.n_major), dtype=np.int64)
        starts = self.major_ptr[idx]
        ends = self.major_ptr[idx + 1]
        counts = ends - starts
        new_major_ptr = np.zeros(idx.shape[0] + 1, dtype=np.int64)
        np.cumsum(counts, out=new_major_ptr[1:])

        slice_nnz = self.value_ptr[ends] - self.value_ptr[starts]
        slice_idx_offsets = np.zeros(idx.shape[0] + 1, dtype=np.int64)
        np.cumsum(slice_nnz, out=slice_idx_offsets[1:])

        n_slots = int(new_major_ptr[-1])
        total_nnz = int(slice_idx_offsets[-1])
        new_values = np.empty(n_slots, dtype=self.values.dtype)
        new_value_ptr = np.empty(n_slots + 1, dtype=np.int64)
        new_indices = np.empty(total_nnz, dtype=self.indices.dtype)

        _ops.major_select_fill(
            self.major_ptr,
            self.values,
            self.value_ptr,
            self.indices,
            idx,
            new_major_ptr,
            slice_idx_offsets,
            new_values,
            new_value_ptr,
            new_indices,
        )
        new_shape = (
            (self.n_minor, idx.shape[0]) if self._format == "csc" else (idx.shape[0], self.n_minor)
        )
        return type(self)._from_validated(
            new_shape, new_major_ptr, new_values, new_value_ptr, new_indices
        )

    def _select_both(self, major_key: Any, minor_key: Any) -> _VCSBase:
        """Combined major + minor selection in one pass without materializing the intermediate."""
        maj_idx = np.ascontiguousarray(
            _normalize_major_idx(major_key, self.n_major), dtype=np.int64
        )
        min_idx = np.ascontiguousarray(
            _normalize_major_idx(minor_key, self.n_minor), dtype=np.int64
        )
        n_minor_new = min_idx.shape[0]

        slot_offsets = np.zeros(maj_idx.shape[0] + 1, dtype=np.int64)
        np.cumsum(self.major_ptr[maj_idx + 1] - self.major_ptr[maj_idx], out=slot_offsets[1:])

        fanout = np.bincount(min_idx, minlength=self.n_minor)
        offsets = np.zeros(self.n_minor + 1, dtype=np.int64)
        np.cumsum(fanout, out=offsets[1:])
        positions = np.argsort(min_idx, kind="stable").astype(np.int64, copy=False)

        slot_ids, slot_counts = _ops.combined_select_counts(
            self.major_ptr, self.value_ptr, self.indices, maj_idx, slot_offsets, fanout
        )
        nonempty = slot_counts > 0
        kept_slots = slot_ids[nonempty]
        new_values = self.values[kept_slots]

        new_value_ptr = np.zeros(kept_slots.shape[0] + 1, dtype=np.int64)
        np.cumsum(slot_counts[nonempty], out=new_value_ptr[1:])
        new_indices = np.empty(int(new_value_ptr[-1]), dtype=self.indices.dtype)
        _ops.combined_select_fill(
            self.value_ptr,
            self.indices,
            offsets,
            positions,
            kept_slots,
            new_value_ptr,
            new_indices,
        )

        nonempty_before = np.zeros(slot_counts.shape[0] + 1, dtype=np.int64)
        np.cumsum(nonempty, out=nonempty_before[1:])
        new_major_ptr = nonempty_before[slot_offsets]
        new_shape = (
            (n_minor_new, maj_idx.shape[0])
            if self._format == "csc"
            else (maj_idx.shape[0], n_minor_new)
        )
        return type(self)._from_validated(
            new_shape, new_major_ptr, new_values, new_value_ptr, new_indices
        )

    def select(self, rows: Any = slice(None), cols: Any = slice(None)) -> _VCSBase:
        """Select ``rows`` and ``cols`` (single-pass when both axes are subset)."""
        major_key, minor_key = (cols, rows) if self._format == "csc" else (rows, cols)
        full_major = _is_full_slice(major_key)
        full_minor = _is_full_slice(minor_key)
        if full_major and full_minor:
            return self.copy()
        if full_minor:
            return self._select_major(major_key)
        if full_major:
            return self._select_minor(minor_key)
        return self._select_both(major_key, minor_key)

    def _select_minor(self, key: Any) -> _VCSBase:
        """Select along the minor axis (rows for VCSC, columns for VCSR).

        A key may name the same index more than once, so this is a fan-out
        rather than a remap and one stored element can appear in several
        output positions.
        """
        idx = _normalize_major_idx(key, self.n_minor)
        n_minor_new = idx.shape[0]

        # Output positions grouped by the original index they came from.
        fanout = np.bincount(idx, minlength=self.n_minor)
        offsets = np.zeros(self.n_minor + 1, dtype=np.int64)
        np.cumsum(fanout, out=offsets[1:])
        positions = np.argsort(idx, kind="stable").astype(np.int64, copy=False)

        slot_counts = _ops.minor_select_counts(self.value_ptr, self.indices, fanout)
        kept_slots = np.flatnonzero(slot_counts)

        new_values = self.values[kept_slots]
        new_value_ptr = np.zeros(kept_slots.shape[0] + 1, dtype=np.int64)
        np.cumsum(slot_counts[kept_slots], out=new_value_ptr[1:])

        # Keep the parent's index dtype, as every other structural op does.
        new_indices = np.empty(int(new_value_ptr[-1]), dtype=self.indices.dtype)
        _ops.minor_select_fill(
            self.value_ptr,
            self.indices,
            offsets,
            positions,
            kept_slots,
            new_value_ptr,
            new_indices,
        )

        # Slots keep their original order, so each major slice owns a
        # contiguous run of them.
        major_of_slot = np.searchsorted(self.major_ptr, kept_slots, side="right") - 1
        major_counts = np.bincount(major_of_slot, minlength=self.n_major)
        new_major_ptr = np.zeros(self.n_major + 1, dtype=np.int64)
        np.cumsum(major_counts, out=new_major_ptr[1:])

        new_shape = (
            (n_minor_new, self.n_major) if self._format == "csc" else (self.n_major, n_minor_new)
        )
        return type(self)._from_validated(
            new_shape, new_major_ptr, new_values, new_value_ptr, new_indices
        )

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("VCSC/VCSR arrays are 2-D")
            row_key, col_key = key
        else:
            row_key, col_key = key, slice(None)

        # A bare int on *both* axes must collapse to a scalar, which a 2-D
        # VCSC/VCSR array can't represent -- only that case needs to convert.
        if isinstance(row_key, int | np.integer) and isinstance(col_key, int | np.integer):
            return self.to_scipy()[row_key, col_key]

        return self.select(row_key, col_key)


class VCSCArray(_VCSBase):
    """Value-Compressed Sparse Column array. Values are deduplicated per column."""

    __slots__ = ()
    _format = "csc"


class VCSRArray(_VCSBase):
    """Value-Compressed Sparse Row array. Values are deduplicated per row."""

    __slots__ = ()
    _format = "csr"


def sampled_dot(x: Any, u: Any, v: Any, *, gpu: bool = False) -> np.ndarray:
    """Sampled dense-dense dot product ``u[i] @ v[j]`` at every stored nonzero of ``x``.

    Supports :class:`VCSRArray`, :class:`VCSCArray`, and SciPy sparse arrays/matrices.
    Returns a 1-D NumPy array of length ``x.nnz`` aligned with ``x.indices``
    (for SciPy CSR, aligned with ``x.data``). Pass ``gpu=True`` to run on CUDA
    via CuPy without allocating an ``(nnz, k)`` temporary.
    """
    u_arr = np.ascontiguousarray(u)
    v_arr = np.ascontiguousarray(v)
    if u_arr.ndim != 2 or v_arr.ndim != 2:
        raise ValueError(f"u and v must be 2-D, got shapes {u_arr.shape} and {v_arr.shape}")
    if u_arr.shape[0] != x.shape[0] or v_arr.shape[0] != x.shape[1]:
        raise ValueError(
            f"Factor shapes {u_arr.shape} and {v_arr.shape} do not match matrix shape {x.shape}"
        )
    if u_arr.shape[1] != v_arr.shape[1]:
        raise ValueError(
            f"Inner dimensions of u ({u_arr.shape[1]}) and v ({v_arr.shape[1]}) must match"
        )

    out_dtype = np.result_type(u_arr.dtype, v_arr.dtype)
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.dtype(np.float64)
    u_arr = np.ascontiguousarray(u_arr, dtype=out_dtype)
    v_arr = np.ascontiguousarray(v_arr, dtype=out_dtype)

    if isinstance(x, _VCSBase):
        if x.nnz == 0:
            return np.empty(0, dtype=out_dtype)
        if gpu:
            from vsparse._cuda import cuda_sampled_dot_vcs

            return cuda_sampled_dot_vcs(x, u_arr, v_arr)
        out = np.empty(x.nnz, dtype=out_dtype)
        if x._format == "csr":
            return _ops.sampled_dot_vcs_major_is_row(
                x.major_ptr, x.value_ptr, x.indices, u_arr, v_arr, out
            )
        return _ops.sampled_dot_vcs_major_is_col(
            x.major_ptr, x.value_ptr, x.indices, u_arr, v_arr, out
        )

    if sp.issparse(x):
        x_csr = x if x.format == "csr" else x.tocsr()
        if x_csr.nnz == 0:
            return np.empty(0, dtype=out_dtype)
        if gpu:
            from vsparse._cuda import cuda_sampled_dot_csr

            return cuda_sampled_dot_csr(x_csr, u_arr, v_arr)
        out = np.empty(x_csr.nnz, dtype=out_dtype)
        return _ops.sampled_dot_csr(x_csr.indptr, x_csr.indices, u_arr, v_arr, out)

    raise TypeError(
        f"sampled_dot expects a VCSRArray, VCSCArray, or SciPy sparse matrix, got {type(x)}"
    )
