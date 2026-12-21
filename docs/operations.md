# Operations Reference

`vsparse` exposes four array/view types that trade off generality, memory footprint, and
device residency. This page summarizes what each type supports so you can choose the right
representation without digging through source files.

## Capability matrix

| Operation | `VCSRArray` / `VCSCArray` (CPU) | `VCSRArrayNormalized` / `VCSCArrayNormalized` (CPU) | `CudaNormalizedView` (GPU) | `CudaStreamedView` (GPU streaming) |
|---|---|---|---|---|
| `A @ B` (matvec / matmat) | Yes (`float64`/native) | Yes (`float64`) | Yes (`float32`) | Yes (`float32`) |
| `B @ A` (rmatvec / rmatmat) | Yes (`float64`/native) | Yes (`float64`) | Yes (`float32`) | Yes (`float32`) |
| Single-pass `matmul_both(B, C)` | — | — | — | Yes (`float32`) |
| `sum(axis=None\|0\|1)` / `mean(...)` | Yes | Yes | Yes | — |
| `min` / `max` / `getnnz` | Yes | — | — | — |
| `group_sum` / `group_mean` / `group_nnz` | Yes | — | — | — |
| `norm_sq()` / `slice_norms(cond, K)` | — | Yes (`float64`) | Yes (`float64` acc.) | Yes (`float64` acc., one streamed pass) |
| `sampled_dot(U, V)` (SDDMM) | Yes (CPU & `gpu=True`) | — | — | — |
| `as_linear_operator()` | Yes | Yes | Yes (NumPy-facing) | — |
| Zero-copy `major_slice` / `iter_blocks` | Yes | Yes | — | — |
| Fancy `select(rows, cols)` | Yes | Yes (`recalculate=True\|False`) | — | — |
| `to_scipy()` / `to_scipy_sparse(dtype=)` | Yes (`to_scipy`) | Yes (`to_scipy_sparse` + `means`) | `to_cupy_sparse` | — |
| `toarray()` | Yes | Yes | — | — |
| `.T` (zero-copy transpose) | Yes | — | — | — |

---

## Matrix products and orientation

Every compressed layout has an **aligned** (gather, deterministic, lock-free) direction and a
**misaligned** (scatter) direction:

| Layout | Aligned (fastest) | Misaligned (scatter) |
|---|---|---|
| `VCSRArray` / `VCSRArrayNormalized` | `A @ B` (cells × genes @ genes × k) | `B @ A` (k × cells @ cells × genes) |
| `VCSCArray` / `VCSCArrayNormalized` | `B @ A` (k × cells @ cells × genes) | `A @ B` (cells × genes @ genes × k) |

On CPU, all four directions are parallelized with Numba using nonzero-balanced chunking. On
GPU, the aligned directions are deterministic and free of atomics; the misaligned directions
use `atomicAdd`. Because VCSR/VCSC uses only ~2.2 bytes/nonzero on device, holding **both**
orientations when an iterative algorithm needs both `A @ B` and `B @ A` still uses less VRAM
than a single `float32`/`int32` CSR matrix.

---

## Reductions

- **Whole-matrix reductions:** `sum`, `mean`, `min`, `max`, and `getnnz` accept
  `axis=None | 0 | 1` on `VCSRArray` and `VCSCArray`. Major-axis reductions read only the
  deduplicated `values` array and never touch `indices`.
- **Normalized-view reductions:** `NormalizedViewBase` and `CudaNormalizedView` implement
  `sum(axis=None | 0 | 1)`, `mean(axis=None | 0 | 1)`, `norm_sq()`, and
  `slice_norms(condition_idxs, n_cond)` without materializing the dense or transformed matrix.
  `CudaStreamedView` implements `norm_sq()` and `slice_norms(condition_idxs, n_cond)` as well,
  each reading the matrix in a single streamed pass over the row blocks (see
  [GPU streaming](gpu_streaming.md)).
- **Grouped reductions:** `group_sum`, `group_mean`, and `group_nnz` collapse rows
  (`axis=0`) or columns (`axis=1`) into `n_groups` bins in a single parallel pass—useful for
  per-sample pseudobulk sums, per-condition library depth (`total=True`), or gene-set scores.

---

## Sampled dot product (SDDMM)

`vsparse.sampled_dot(x, u, v, *, gpu=False)` (also available as `arr.sampled_dot(u, v)`)
computes the inner product `u[i] @ v[j]` at every stored nonzero `(i, j)` of `x`:

```python
import numpy as np
import vsparse

u = np.random.default_rng(0).standard_normal((arr.shape[0], 16)).astype(np.float32)
v = np.random.default_rng(1).standard_normal((arr.shape[1], 16)).astype(np.float32)

# Aligned with arr.indices (or x_csr.data for SciPy CSR inputs)
dots_cpu = arr.sampled_dot(u, v)
dots_gpu = arr.sampled_dot(u, v, gpu=True)
```

Unlike naive gather-multiply-sum implementations (`np.sum(u[rows] * v[cols], axis=1)`), both
the Numba CPU kernel and the CUDA kernel accumulate directly in registers without allocating
an `(nnz, k)` intermediate buffer.

---

## SciPy `LinearOperator` integration (SVD, PCA, LOBPCG)

`VCSRArray`, `VCSCArray`, `VCSRArrayNormalized`, `VCSCArrayNormalized`, and
`CudaNormalizedView` all provide `.as_linear_operator()`, returning a
`scipy.sparse.linalg.LinearOperator` implementing `matvec`, `rmatvec`, `matmat`, and
`rmatmat`:

```python
from scipy.sparse.linalg import svds

nv = arr.normalized("parafac2")
lo = nv.to_gpu().as_linear_operator()  # runs SpMM on GPU, returns NumPy arrays
u, s, vt = svds(lo, k=20, solver="lobpcg")
```

Passing a block solver (`lobpcg`, PRIMME `svds`, or randomized/block Lanczos) exercises
`matmat`/`rmatmat` (SpMM), which amortizes sparse memory reads across columns and hits
`vsparse`'s fastest kernel path.

---

## Slicing, selection, and block iteration

- **Zero-copy contiguous major slicing:** `arr.major_slice(start, end)` and
  `nv.major_slice(start, end)` share the underlying `values`/`indices` buffers.
- **Nonzero-balanced block iteration:** `nv.iter_blocks(max_nnz, gpu=True)` yields zero-copy
  row-block views (optionally uploaded to GPU one block at a time).
- **General fancy selection:** `arr[row_idx, col_idx]` and `nv.select(rows, cols, recalculate=...)`
  support boolean masks, integer arrays, and slices natively in parallel. Set
  `recalculate=False` on a normalized view to keep the parent view's normalization statistics
  (e.g., for held-out cross-validation scoring).
