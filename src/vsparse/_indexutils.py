"""Tiny indexing helpers shared by the VCS and IVCS array types."""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["is_full_slice", "nnz_blocks", "normalize_major_idx", "smallest_index_dtype"]

_INT32_MAX = np.iinfo(np.int32).max
# The largest axis whose positions (0 .. n - 1) all fit in a uint16.
_UINT16_AXIS_MAX = np.iinfo(np.uint16).max + 1


def smallest_index_dtype(n: int) -> np.dtype:
    """Narrowest integer dtype that can address an axis of length ``n``.

    ``uint16`` for axes up to 65,536 long (every gene axis in the single-cell
    datasets we target), halving the bytes of ``indices`` against ``int32``;
    otherwise the signed ``int32``/``int64``, so wider axes keep signed
    arithmetic on indices safe.
    """
    if n <= _UINT16_AXIS_MAX:
        return np.dtype(np.uint16)
    return np.dtype(np.int32) if n <= _INT32_MAX else np.dtype(np.int64)


def is_full_slice(key: Any) -> bool:
    return isinstance(key, slice) and key.start is None and key.stop is None and key.step is None


def normalize_major_idx(key: Any, n_major: int) -> np.ndarray:
    """Turn a major-axis index (slice/int/bool mask/int array) into a plain int array."""
    if isinstance(key, slice):
        return np.arange(*key.indices(n_major))
    if isinstance(key, int | np.integer):
        idx = int(key)
        if idx < 0:
            idx += n_major
        if not (0 <= idx < n_major):
            raise IndexError(f"index {key} out of bounds for axis of size {n_major}")
        return np.array([idx])
    arr = np.asarray(key)
    if arr.dtype == bool:
        if arr.shape[0] != n_major:
            raise IndexError("boolean index does not match major axis length")
        return np.nonzero(arr)[0]
    arr = arr.astype(np.int64)
    arr = np.where(arr < 0, arr + n_major, arr)
    if arr.size and ((arr < 0).any() or (arr >= n_major).any()):
        raise IndexError("index out of bounds for major axis")
    return arr


def nnz_blocks(major_ptr: np.ndarray, value_ptr: np.ndarray, max_nnz: int) -> list[tuple[int, int]]:
    """Partition the major axis into ``(start, end)`` ranges of at most ``max_nnz`` nonzeros.

    If a single major slice exceeds ``max_nnz`` nonzeros, it is placed in its
    own single-slice block ``(i, i + 1)``.
    """
    if max_nnz <= 0:
        raise ValueError(f"max_nnz must be positive, got {max_nnz}")
    n_major = major_ptr.shape[0] - 1
    if n_major == 0:
        return []
    slice_nnz = value_ptr[major_ptr]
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
