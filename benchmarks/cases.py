from __future__ import annotations

import gc
from collections.abc import Callable

import numpy as np

from benchmarks.harness import (
    best_cpu_time,
    best_gpu_time,
    best_time,
    integer_counts_csr,
    load_ibdverse_rows,
    load_ibdverse_top_genes,
    ratio_vs_scipy,
    require_ibdverse,
    skewed_counts_csr,
)

FAST: dict[str, Callable[[], dict[str, float]]] = {}
SLOW: dict[str, Callable[[], dict[str, float]]] = {}
DOWNSTREAM: dict[str, Callable[[], dict[str, float]]] = {}
CUDA: dict[str, Callable[[], dict[str, float]]] = {}


def fast(fn):
    FAST[fn.__name__] = fn
    return fn


def slow(fn):
    SLOW[fn.__name__] = fn
    return fn


def downstream(fn):
    DOWNSTREAM[fn.__name__] = fn
    return fn


def cuda(fn):
    CUDA[fn.__name__] = fn
    return fn


# -- layout size -------------------------------------------------------------


@fast
def layout_bytes_per_nonzero() -> dict[str, float]:
    """Bytes the layout holds per stored nonzero, and the same for ``indices`` alone."""
    from vsparse import VCSRArray

    mat = integer_counts_csr(20_000, 2_000, density=0.05)
    v = VCSRArray.from_scipy(mat)
    stored = v.major_ptr.nbytes + v.values.nbytes + v.value_ptr.nbytes + v.indices.nbytes
    scipy_bytes = mat.indptr.nbytes + mat.indices.nbytes + mat.data.nbytes
    return {
        "bytes_per_nonzero": stored / v.nnz,
        "indices_bytes_per_nonzero": v.indices.nbytes / v.nnz,
        "vs_scipy_ratio": stored / scipy_bytes,
    }


# -- throughput, relative to scipy -------------------------------------------


@fast
def matvec_vs_scipy() -> dict[str, float]:
    """Aligned-direction matrix-vector product, against scipy's CSR."""
    from vsparse import VCSRArray

    mat = integer_counts_csr(20_000, 2_000, density=0.05)
    v = VCSRArray.from_scipy(mat)
    rng = np.random.default_rng(0)
    x = rng.normal(size=mat.shape[1])
    return {"time_ratio_vs_scipy": ratio_vs_scipy(lambda: v @ x, lambda: mat @ x)}


@fast
def matmat_vs_scipy() -> dict[str, float]:
    """Aligned-direction matrix-matrix product, against scipy's CSR."""
    from vsparse import VCSRArray

    mat = integer_counts_csr(20_000, 2_000, density=0.05)
    v = VCSRArray.from_scipy(mat)
    rng = np.random.default_rng(0)
    B = rng.normal(size=(mat.shape[1], 8))
    return {"time_ratio_vs_scipy": ratio_vs_scipy(lambda: v @ B, lambda: mat @ B)}


# -- normalized views (issue #40 recipes): view-op vs materialize-then-op ---
#
# For every recipe, the view-based matmul/matvec should be faster than fully
# materializing the (dense, implicit-zero-filling) normalized matrix and
# multiplying that -- the whole point of a *view*.
# ``time_ratio_view_over_materialize`` < 1 is the expectation for every case
# below. The matching memory claim is asserted as a ceiling in
# ``tests/test_minor_axis_matmul.py`` rather than recorded here.


def _normalized_bench(recipe: str, *, vector: bool) -> Callable[[], dict[str, float]]:
    def bench() -> dict[str, float]:
        from vsparse import VCSRArray

        mat = integer_counts_csr(20_000, 2_000, density=0.05)
        v = VCSRArray.from_scipy(mat)
        nv = v.normalized(recipe)
        rng = np.random.default_rng(0)
        B = rng.normal(size=mat.shape[1]) if vector else rng.normal(size=(mat.shape[1], 8))

        def via_view() -> np.ndarray:
            return nv @ B

        def via_materialize() -> np.ndarray:
            return nv.toarray() @ B

        return {
            "time_ratio_view_over_materialize": best_time(via_view) / best_time(via_materialize),
        }

    bench.__name__ = f"normalized_{recipe}_{'matvec' if vector else 'matmat'}_vs_materialize"
    return bench


def _normalized_rbench(recipe: str, *, vector: bool) -> Callable[[], dict[str, float]]:
    def bench() -> dict[str, float]:
        from vsparse import VCSCArray

        mat = integer_counts_csr(20_000, 2_000, density=0.05)
        v = VCSCArray.from_scipy(mat)
        nv = v.normalized(recipe)
        rng = np.random.default_rng(0)
        B = rng.normal(size=mat.shape[0]) if vector else rng.normal(size=(8, mat.shape[0]))

        def via_view() -> np.ndarray:
            return B @ nv

        def via_materialize() -> np.ndarray:
            return B @ nv.toarray()

        return {
            "time_ratio_view_over_materialize": best_time(via_view) / best_time(via_materialize),
        }

    bench.__name__ = f"normalized_{recipe}_{'rmatvec' if vector else 'rmatmat'}_vs_materialize"
    return bench


def _register_normalized_benchmarks() -> None:
    from vsparse import RECIPES

    for recipe in sorted(RECIPES):
        for vector in (False, True):
            fast(_normalized_bench(recipe, vector=vector))
            fast(_normalized_rbench(recipe, vector=vector))


_register_normalized_benchmarks()


# -- normalized views vs the *sparse* baseline -------------------------------
#
# The cases above compare against `nv.toarray() @ B`, a dense materialization
# nobody would actually perform -- it makes the view look good for a reason
# that has nothing to do with the kernels. The honest baseline is the one the
# prototype benchmarks used: build the sparse delta once, multiply that with
# scipy, and add the same rank-1 correction the view adds. Both sides then do
# identical arithmetic and the ratio isolates the kernel.
#
# CPU, not just wall, is the point here. Our kernels are `parallel=True` and
# scipy's are single-threaded, so wall time hides a per-nonzero cost that a
# shared workstation still pays -- and every recipe but "raw" applies a
# transcendental to every stored nonzero.


def _sparse_delta(nv, mat):
    """``Delta`` as scipy CSR: what ``to_csr()`` on the view would return.

    ``Delta[i, j] = s[j] * g(x[i, j] / row_scale[i] / gene_scale[j])`` on the
    stored nonzeros and exactly zero off them, so
    ``A_norm = Delta + 1 (x) (-c * s)``.
    """
    import scipy.sparse as sp

    from vsparse._norm_common import _g_np

    coo = mat.tocoo()
    gs = nv.gene_scale[coo.col]
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(gs > 0.0, coo.data / nv.row_scale[coo.row] / gs, 0.0)
    data = nv.col_post_scale[coo.col] * _g_np(scaled, nv.recipe.g_code)
    return sp.csr_array((data, (coo.row, coo.col)), shape=mat.shape)


def _normalized_vs_sparse(recipe: str, *, vector: bool) -> Callable[[], dict[str, float]]:
    def bench() -> dict[str, float]:
        from vsparse import VCSRArray

        mat = integer_counts_csr(20_000, 2_000, density=0.05)
        v = VCSRArray.from_scipy(mat)
        nv = v.normalized(recipe)
        rng = np.random.default_rng(0)
        B = rng.normal(size=mat.shape[1]) if vector else rng.normal(size=(mat.shape[1], 8))

        delta = _sparse_delta(nv, mat)
        offset = -(nv.col_mean * nv.col_post_scale)

        def via_view() -> np.ndarray:
            return nv @ B

        def via_sparse() -> np.ndarray:
            return delta @ B + (offset @ B)

        np.testing.assert_allclose(via_view(), via_sparse(), rtol=1e-9, atol=1e-9)

        # Context, and core-count dependent: the kernel is `parallel=True`
        # against a single-threaded scipy. The gated, machine-portable CPU
        # comparison lives in `normalized_cpu_vs_sparse_1t` below, which is
        # also the only case here that pays for CPU timing -- doing it in
        # every case doubled the suite's runtime for a number nothing gates.
        return {
            "wall_ratio_view_over_sparse": best_time(via_view) / best_time(via_sparse),
        }

    bench.__name__ = f"normalized_{recipe}_{'matvec' if vector else 'matmat'}_vs_sparse"
    return bench


def _register_sparse_baseline_benchmarks() -> None:
    from vsparse import RECIPES

    for recipe in sorted(RECIPES):
        for vector in (False, True):
            fast(_normalized_vs_sparse(recipe, vector=vector))


_register_sparse_baseline_benchmarks()


@fast
def normalized_cpu_vs_sparse_1t() -> dict[str, float]:
    """Per-nonzero CPU cost of each recipe's kernel, against the same math in scipy.

    Runs with numba pinned to one thread -- `benchmarks.run` gives any case
    whose name ends in `_1t` a `NUMBA_NUM_THREADS=1` subprocess, which has to
    happen before numba is imported. Capping the pool from inside the process
    is not enough: the idle workers still spin, and `process_time()` counts
    every thread, which made the ratio swing by 2x between runs.

    Pinned, both sides are single-threaded and the ratio isolates what a
    nonzero costs us over scipy -- almost entirely `g`. It is stable to well
    under a percent between runs and does not depend on the runner's core
    count, which is what makes it gateable.
    """
    from vsparse import RECIPES, VCSRArray

    # Deliberately larger than the cases above (6M nonzeros, not 2M). Both
    # sides here land within a small multiple of each other, so the ratio only
    # settles once each measurement is long enough to swamp scheduling jitter.
    mat = integer_counts_csr(60_000, 2_000, density=0.05)
    v = VCSRArray.from_scipy(mat)
    rng = np.random.default_rng(0)
    B = rng.normal(size=(mat.shape[1], 8))

    out: dict[str, float] = {}
    for recipe in sorted(RECIPES):
        # Each recipe builds its own 6M-nonzero delta (~150 MB). Left to the
        # allocator, the recipes measured last ran against a progressively more
        # fragmented heap and their ratios swung by 2x; dropping the previous
        # one first keeps every recipe on the same footing.
        gc.collect()
        nv = v.normalized(recipe)
        delta = _sparse_delta(nv, mat)
        offset = -(nv.col_mean * nv.col_post_scale)

        def via_view(nv=nv):
            return nv @ B

        def via_sparse(delta=delta, offset=offset):
            return delta @ B + (offset @ B)

        np.testing.assert_allclose(via_view(), via_sparse(), rtol=1e-9, atol=1e-9)
        # repeat=15: the identity-transform kernels land within ~1.5x of scipy,
        # so at the default repeat count run-to-run jitter was a large share of
        # the ratio and the gate was not reproducible across processes.
        out[f"cpu_ratio_1t_{recipe}"] = best_cpu_time(via_view, repeat=15) / best_cpu_time(
            via_sparse, repeat=15
        )
        del nv, delta, via_view, via_sparse

    return out


# -- misaligned direction of the *core* matmul path --------------------------
#
# `matvec_vs_scipy`/`matmat_vs_scipy` above run VCSR in its aligned direction.
# These run the other one -- the scatter path in `_ops` -- which is where the
# array's layout works against the product and where the serial kernel used to
# lose to scipy by up to 4x.


@fast
def misaligned_matvec_vs_scipy() -> dict[str, float]:
    """``VCSC @ x``: iterate columns, scatter into rows."""
    import scipy.sparse as sp

    from vsparse import VCSCArray

    mat = integer_counts_csr(60_000, 2_000, density=0.05)
    v = VCSCArray.from_scipy(mat)
    csc = sp.csc_array(mat)
    x = np.random.default_rng(0).normal(size=mat.shape[1])
    return {"time_ratio_vs_scipy": ratio_vs_scipy(lambda: v @ x, lambda: csc @ x)}


@fast
def misaligned_matmat_vs_scipy() -> dict[str, float]:
    """``VCSC @ B``, width 8 -- the case where the accumulator is widest."""
    import scipy.sparse as sp

    from vsparse import VCSCArray

    mat = integer_counts_csr(60_000, 2_000, density=0.05)
    v = VCSCArray.from_scipy(mat)
    csc = sp.csc_array(mat)
    B = np.random.default_rng(0).normal(size=(mat.shape[1], 8))
    return {"time_ratio_vs_scipy": ratio_vs_scipy(lambda: v @ B, lambda: csc @ B)}


@fast
def misaligned_rmatmat_vs_scipy() -> dict[str, float]:
    """``B @ VCSR``: same scatter, reached from the other side."""
    import scipy.sparse as sp

    from vsparse import VCSRArray

    mat = integer_counts_csr(60_000, 2_000, density=0.05)
    v = VCSRArray.from_scipy(mat)
    csr = sp.csr_array(mat)
    B = np.random.default_rng(0).normal(size=(8, mat.shape[0]))
    return {"time_ratio_vs_scipy": ratio_vs_scipy(lambda: B @ v, lambda: B @ csr)}


# -- larger, for the scheduled job -------------------------------------------


@slow
def large_layout_and_matmul() -> dict[str, float]:
    """The same measurements an order of magnitude up."""
    from vsparse import VCSRArray

    mat = integer_counts_csr(200_000, 3_000, density=0.02)
    v = VCSRArray.from_scipy(mat)
    rng = np.random.default_rng(0)
    B = rng.normal(size=(mat.shape[1], 8))
    stored = v.major_ptr.nbytes + v.values.nbytes + v.value_ptr.nbytes + v.indices.nbytes
    v @ B
    return {
        "bytes_per_nonzero": stored / v.nnz,
        "time_ratio_vs_scipy": ratio_vs_scipy(lambda: v @ B, lambda: mat @ B),
    }


@slow
def subset_load_vs_full_load() -> dict[str, float]:
    """Reading ``X`` subset as it's unpacked, against reading all of it, from a zstd IVCSR file.

    Random selections of 0.1/1/10% of cells, a "clustered" 1% (one contiguous
    run, as selecting a single sample tends to be), and 1% of cells with 10%
    of genes. Each ratio is that read's time over a full read of ``X``. Every
    packed byte is still read either way, so reading the stream is the floor.
    Whole ``load_packed`` calls also read ``obs``/``var``, which is recorded
    separately since it costs the same either way (and, with a string index of
    this many cells, more than ``X`` does).
    """
    import tempfile
    from pathlib import Path

    import anndata as ad
    import h5py
    import pandas as pd

    from vsparse import VCSCAnnData, VCSRArray, load_packed
    from vsparse._io import read_vcs_subset

    n_obs, n_vars = 400_000, 3_000
    mat = integer_counts_csr(n_obs, n_vars, density=0.02)
    adata = VCSCAnnData(
        X=VCSRArray.from_scipy(mat),
        obs=pd.DataFrame(index=np.arange(n_obs).astype(str)),
        var=pd.DataFrame(index=np.arange(n_vars).astype(str)),
    )
    del mat
    rng = np.random.default_rng(0)
    start = n_obs // 3
    selections = {
        f"random_{frac:g}": (np.flatnonzero(rng.random(n_obs) < frac), None)
        for frac in (0.001, 0.01, 0.1)
    }
    selections["clustered_0.01"] = (np.arange(start, start + n_obs // 100), None)
    selections["cells_0.01_genes_0.1"] = (
        np.flatnonzero(rng.random(n_obs) < 0.01),
        np.flatnonzero(rng.random(n_vars) < 0.1),
    )
    out: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.ivcsr.h5ad"
        adata.write_h5ad(path)
        del adata
        with h5py.File(path, "r") as f:
            full = best_time(lambda: ad.io.read_elem(f["X"]), repeat=5)
            out["full_x_seconds"] = full
            for name, (rows, cols) in selections.items():
                t = best_time(lambda rows=rows, cols=cols: read_vcs_subset(f["X"], rows, cols), 5)
                out[f"time_ratio_{name}"] = t / full
        out["full_load_packed_seconds"] = best_time(lambda: load_packed(path), repeat=3)
    return out


# -- CUDA kernels vs materializing to a sparse matrix ------------------------
#
# The question `vsparse._cuda` exists to answer: is walking the
# value-compressed layout on the device with our own kernels actually
# competitive with expanding it to one float per nonzero and handing the
# product to cuSPARSE -- which is what `to_cupy_sparse()` does, and the device
# twin of the `to_scipy_sparse()` path a caller would otherwise take.
#
# Two numbers matter and they pull opposite ways:
#
# `cuda_time_ratio_kernel_over_csr` -- steady-state throughput, our kernel over
# cuSPARSE on the already-built CSR. A ratio above 1 would be defensible: we
# recompute `g` on every nonzero at every call where the CSR baked it in once,
# against a heavily tuned library. In practice every direction measures below
# 1, because the kernel reads ~40% less memory (the layout is the whole point)
# and this is a bandwidth-bound problem -- and `dense @ sparse` is a shape
# cuSPARSE handles particularly poorly, where we measured 0.17x-0.32x.
#
# `cuda_device_bytes_ratio_vs_csr` -- device memory held, ours over the CSR's.
# This is what the layout buys, it is deterministic, and it is the reason the
# throughput comes out where it does, so unlike the timing it is gated tightly.
#
# The one-time materialization is reported as `cuda_materialize_in_matmuls`:
# how many of our matmuls the caller pays up front to reach the CSR baseline at
# all. These run only on a GPU runner (`--set cuda`).

_CUDA_ROWS, _CUDA_COLS, _CUDA_WIDTH = 60_000, 2_000, 16


def _cuda_setup(cls_name: str, recipe: str, *, skewed: bool = False):
    """``(gpu_view, csr, means, mat)`` for a CUDA case.

    The baseline is deliberately the *best* materialized option, not the
    cheapest one to produce, so the ratio is not a strawman: CSR in every case
    (including for a VCSC-backed view, whose natural materialization is CSC --
    `B @ csc` measured ~5x `B @ csr`), and index-sorted, which
    `to_cupy_sparse` does by default (unsorted measured ~6x slower again).
    `cuda_materialize_in_matmuls` times that same full call, so both the
    conversion and the sort are counted where a caller would pay them.
    """
    import vsparse

    mat = (
        skewed_counts_csr(_CUDA_ROWS, _CUDA_COLS, mean_nnz_per_row=100)
        if skewed
        else integer_counts_csr(_CUDA_ROWS, _CUDA_COLS, density=0.05)
    )
    nv = getattr(vsparse, cls_name).from_scipy(mat).normalized(recipe)
    gpu = nv.to_gpu()
    return gpu, gpu.to_cupy_sparse(format="csr"), gpu.means, mat


def _csr_device_bytes(csr) -> int:
    return int(csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes)


def _cuda_metrics(gpu, csr, via_kernel, via_csr) -> dict[str, float]:
    """Time both sides, check they agree, and report the three metrics."""
    import cupy as cp

    cp.testing.assert_allclose(via_kernel(), via_csr(), rtol=2e-4, atol=2e-4)
    kernel_time = best_gpu_time(via_kernel)
    return {
        "cuda_time_ratio_kernel_over_csr": kernel_time / best_gpu_time(via_csr),
        "cuda_device_bytes_ratio_vs_csr": gpu.nbytes / _csr_device_bytes(csr),
        "cuda_materialize_in_matmuls": best_gpu_time(lambda: gpu.to_cupy_sparse(format="csr"))
        / kernel_time,
    }


def _cuda_matmul_case(
    cls_name: str, recipe: str, *, skewed: bool = False
) -> Callable[[], dict[str, float]]:
    """``gpu @ B`` against ``csr @ B`` plus the same rank-1 correction."""

    def bench() -> dict[str, float]:
        import cupy as cp

        gpu, csr, means, mat = _cuda_setup(cls_name, recipe, skewed=skewed)
        B = cp.asarray(
            np.random.default_rng(0).normal(size=(mat.shape[1], _CUDA_WIDTH)), dtype=cp.float32
        )
        return _cuda_metrics(gpu, csr, lambda: gpu @ B, lambda: csr @ B + (-means) @ B)

    direction = "matmul" if cls_name == "VCSRArray" else "matmul_misaligned"
    bench.__name__ = f"cuda_{recipe}_{direction}{'_skewed' if skewed else ''}_vs_csr"
    return bench


def _cuda_rmatmul_case(
    cls_name: str, recipe: str, *, skewed: bool = False
) -> Callable[[], dict[str, float]]:
    """``B @ gpu`` against ``B @ csr`` plus the same rank-1 correction."""

    def bench() -> dict[str, float]:
        import cupy as cp

        gpu, csr, means, mat = _cuda_setup(cls_name, recipe, skewed=skewed)
        B = cp.asarray(
            np.random.default_rng(0).normal(size=(_CUDA_WIDTH, mat.shape[0])), dtype=cp.float32
        )
        correction = B.sum(axis=1)[:, None] * (-means)[None, :]
        return _cuda_metrics(gpu, csr, lambda: B @ gpu, lambda: B @ csr + correction)

    direction = "rmatmul" if cls_name == "VCSCArray" else "rmatmul_misaligned"
    bench.__name__ = f"cuda_{recipe}_{direction}{'_skewed' if skewed else ''}_vs_csr"
    return bench


def _register_cuda_benchmarks() -> None:
    from vsparse import RECIPES

    # Every recipe in the aligned direction, since the recipes differ only in
    # `g` and that is a per-nonzero cost the kernel pays and the CSR does not.
    for recipe in sorted(RECIPES):
        cuda(_cuda_matmul_case("VCSRArray", recipe))
    # One recipe is enough for the other three directions: they exercise the
    # kernel's structure (register accumulation vs atomicAdd), not `g`.
    cuda(_cuda_rmatmul_case("VCSCArray", "parafac2"))
    cuda(_cuda_matmul_case("VCSCArray", "parafac2"))
    cuda(_cuda_rmatmul_case("VCSRArray", "parafac2"))
    # Real count matrices are skewed (a few genes in most cells), which leaves a
    # VCSC with a few giant slices; the uniform matrix above cannot show that.
    for skewed_case in (_cuda_rmatmul_case, _cuda_matmul_case):
        cuda(skewed_case("VCSCArray", "parafac2", skewed=True))


_register_cuda_benchmarks()


# -- downstream workloads on IBDverse (issue #82) ----------------------------
#
# Real single-cell counts from IBDverse (1.19M cells x 33,538 genes, 3.65B nnz,
# /opt/IVCSC/full_IBD_cohort.ivcsc.h5ad) exercising the hot paths from 4D-RISE,
# BAL-Pf2, and cccRISE. Run on the self-hosted runner via `--set downstream`
# (CPU) and `--set cuda` (RTX 5080).

_IBD_200M_ROWS = 64_595  # ~200M nnz prefix of IBDverse
_IBD_600M_ROWS = 181_069  # ~600M nnz prefix of IBDverse (4D-RISE block scale)
_IBD_WIDTH = 16


@downstream
def downstream_ibdverse_norm_matmul_cpu() -> dict[str, float]:
    """CPU normalized-view matmul & rmatmul at >10% density (~1.19M cells, BAL-Pf2)."""
    v = load_ibdverse_top_genes(n_genes=1_000)
    nv = v.normalized("parafac2")
    delta = nv.to_scipy_sparse(dtype=np.float32)
    offset = -nv.means
    rng = np.random.default_rng(0)
    B = rng.normal(size=(v.shape[1], _IBD_WIDTH))
    Bl = rng.normal(size=(_IBD_WIDTH, v.shape[0]))
    corr_rmat = Bl.sum(axis=1)[:, None] * offset[None, :]

    def view_mm() -> np.ndarray:
        return nv @ B

    def scipy_mm() -> np.ndarray:
        return delta @ B + (offset @ B)

    def view_rmm() -> np.ndarray:
        return Bl @ nv

    def scipy_rmm() -> np.ndarray:
        return Bl @ delta + corr_rmat

    np.testing.assert_allclose(view_mm(), scipy_mm(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(view_rmm(), scipy_rmm(), rtol=1e-4, atol=1e-4)

    t_view_mm = best_time(view_mm, repeat=3)
    t_scipy_mm = best_time(scipy_mm, repeat=3)
    t_view_rmm = best_time(view_rmm, repeat=3)
    t_scipy_rmm = best_time(scipy_rmm, repeat=3)
    return {
        "matmul_ratio_vs_scipy": t_view_mm / t_scipy_mm,
        "rmatmul_ratio_vs_scipy": t_view_rmm / t_scipy_rmm,
        "density": v.nnz / (v.shape[0] * v.shape[1]),
        "matmul_seconds": t_view_mm,
        "rmatmul_seconds": t_view_rmm,
    }


@downstream
def downstream_ibdverse_load_packed_subset() -> dict[str, float]:
    """High-selectivity ``load_packed(obs_idx=, var_idx=)`` vs full load + slice (~1.19M cells)."""
    from vsparse import load_packed

    path = require_ibdverse()
    n_obs, n_vars = 1_185_861, 33_538
    rng = np.random.default_rng(0)
    obs_01 = np.sort(rng.choice(n_obs, size=n_obs // 1000, replace=False))
    obs_1 = np.sort(rng.choice(n_obs, size=n_obs // 100, replace=False))
    var_10 = np.sort(rng.choice(n_vars, size=n_vars // 10, replace=False))
    start = n_obs // 3
    clustered_1 = np.arange(start, start + n_obs // 100, dtype=np.int64)

    def full_and_slice():
        ad_full = load_packed(path)
        assert ad_full.X is not None
        return ad_full.X[obs_1, :][:, var_10]

    t_full = best_time(full_and_slice, repeat=2)
    t_obs_01 = best_time(lambda: load_packed(path, obs_idx=obs_01), repeat=3)
    t_obs1_var10 = best_time(lambda: load_packed(path, obs_idx=obs_1, var_idx=var_10), repeat=3)
    t_clustered = best_time(lambda: load_packed(path, obs_idx=clustered_1), repeat=3)
    return {
        "subset_load_ratio_obs_0.1pct": t_obs_01 / t_full,
        "subset_load_ratio_obs_1pct_var_10pct": t_obs1_var10 / t_full,
        "subset_load_ratio_clustered_1pct": t_clustered / t_full,
        "full_load_seconds": t_full,
    }


@downstream
def downstream_ibdverse_subsetting() -> dict[str, float]:
    """Row and column fancy subsetting of VCSR and VCSC on ~200M nnz of IBDverse."""
    import scipy.sparse as sp

    from vsparse import VCSCArray

    vcsr = load_ibdverse_rows(_IBD_200M_ROWS)
    csr = vcsr.to_scipy()
    vcsc = VCSCArray.from_scipy(csr)
    csc = sp.csc_array(csr)

    rng = np.random.default_rng(0)
    row_idx = np.sort(rng.choice(vcsr.shape[0], size=vcsr.shape[0] // 10, replace=False))
    col_idx = np.sort(rng.choice(vcsr.shape[1], size=vcsr.shape[1] // 10, replace=False))

    assert vcsr[row_idx, :].nnz == csr[row_idx, :].nnz
    assert vcsr[:, col_idx].nnz == csr[:, col_idx].nnz
    assert vcsc[:, col_idx].nnz == csc[:, col_idx].nnz
    assert vcsc[row_idx, :].nnz == csc[row_idx, :].nnz

    return {
        "vcsr_row_subset_ratio_vs_scipy": ratio_vs_scipy(
            lambda: vcsr[row_idx, :], lambda: csr[row_idx, :], repeat=5
        ),
        "vcsr_col_subset_ratio_vs_scipy": ratio_vs_scipy(
            lambda: vcsr[:, col_idx], lambda: csr[:, col_idx], repeat=5
        ),
        "vcsc_col_subset_ratio_vs_scipy": ratio_vs_scipy(
            lambda: vcsc[:, col_idx], lambda: csc[:, col_idx], repeat=5
        ),
        "vcsc_row_subset_ratio_vs_scipy": ratio_vs_scipy(
            lambda: vcsc[row_idx, :], lambda: csc[row_idx, :], repeat=5
        ),
    }


@downstream
def downstream_ibdverse_sum_axes() -> dict[str, float]:
    """Major-axis (cells) and minor-axis (genes) ``.sum()`` on ~200M nnz of IBDverse."""
    vcsr = load_ibdverse_rows(_IBD_200M_ROWS)
    csr = vcsr.to_scipy()

    np.testing.assert_allclose(
        vcsr.sum(axis=1), np.asarray(csr.sum(axis=1, dtype=np.float64)).ravel(), rtol=1e-6
    )
    np.testing.assert_allclose(
        vcsr.sum(axis=0), np.asarray(csr.sum(axis=0, dtype=np.float64)).ravel(), rtol=1e-6
    )

    t_v_major = best_time(lambda: vcsr.sum(axis=1), repeat=5)
    t_s_major = best_time(lambda: csr.sum(axis=1, dtype=np.float64), repeat=5)
    t_v_minor = best_time(lambda: vcsr.sum(axis=0), repeat=5)
    t_s_minor = best_time(lambda: csr.sum(axis=0, dtype=np.float64), repeat=5)
    return {
        "sum_major_ratio_vs_scipy": t_v_major / t_s_major,
        "sum_minor_ratio_vs_scipy": t_v_minor / t_s_minor,
        "sum_major_seconds": t_v_major,
        "sum_minor_seconds": t_v_minor,
    }


@downstream
def downstream_ibdverse_to_scipy_f32() -> dict[str, float]:
    """``to_scipy_sparse(dtype=float32)`` with int32 narrowing (cccRISE path)."""
    vcsr = load_ibdverse_rows(_IBD_200M_ROWS)
    nv = vcsr.normalized("parafac2")

    s32 = nv.to_scipy_sparse(dtype=np.float32)
    assert s32.data.dtype == np.float32
    assert s32.indices.dtype == np.int32
    assert s32.indptr.dtype == np.int32
    del s32

    def f64_then_narrow():
        s = nv.to_scipy_sparse(dtype=np.float64)
        s.data = s.data.astype(np.float32)
        s.indices = s.indices.astype(np.int32, copy=False)
        s.indptr = s.indptr.astype(np.int32, copy=False)
        return s

    t_f32 = best_time(lambda: nv.to_scipy_sparse(dtype=np.float32), repeat=5)
    t_f64_cast = best_time(f64_then_narrow, repeat=5)
    t_raw = best_time(lambda: vcsr.to_scipy(), repeat=5)
    return {
        "to_scipy_f32_ratio_vs_f64_cast": t_f32 / t_f64_cast,
        "to_scipy_f32_ratio_vs_raw": t_f32 / t_raw,
        "to_scipy_f32_seconds": t_f32,
    }


@downstream
def downstream_ibdverse_parafac2_contract() -> dict[str, float]:
    """``slice_norms`` and ``means`` (view construction) on ~200M nnz of IBDverse."""
    vcsr = load_ibdverse_rows(_IBD_200M_ROWS)
    nv = vcsr.normalized("parafac2")
    n_cond = 64
    cond = np.random.default_rng(0).integers(0, n_cond, size=vcsr.shape[0], dtype=np.int64)

    delta = nv.to_scipy_sparse(dtype=np.float64)
    means = nv.means
    counts = np.bincount(cond, minlength=n_cond).astype(np.float64)
    offset_sq_sum = float(np.sum(means**2))

    def scipy_slice_norms() -> np.ndarray:
        row_nnz = np.diff(delta.indptr)
        row_sq = np.bincount(
            np.repeat(np.arange(delta.shape[0], dtype=np.int64), row_nnz),
            weights=delta.data * delta.data,
            minlength=delta.shape[0],
        )
        row_cross = delta @ means
        total_sq = np.bincount(cond, weights=row_sq, minlength=n_cond)
        total_cross = np.bincount(cond, weights=row_cross, minlength=n_cond)
        sq = total_sq - 2.0 * total_cross + counts * offset_sq_sum
        return np.sqrt(np.clip(sq, 0.0, None))

    np.testing.assert_allclose(nv.slice_norms(cond, n_cond), scipy_slice_norms(), rtol=1e-6)

    t_sn = best_time(lambda: nv.slice_norms(cond, n_cond), repeat=5)
    t_scipy_sn = best_time(scipy_slice_norms, repeat=3)
    t_init_means = best_time(lambda: vcsr.normalized("parafac2").means, repeat=5)
    t_raw_to_scipy = best_time(lambda: vcsr.to_scipy(), repeat=5)
    return {
        "slice_norms_ratio_vs_scipy": t_sn / t_scipy_sn,
        "norm_init_means_ratio_vs_to_scipy": t_init_means / t_raw_to_scipy,
        "slice_norms_seconds": t_sn,
        "norm_init_means_seconds": t_init_means,
    }


@cuda
def cuda_ibdverse_row_block_600m() -> dict[str, float]:
    """GPU row-block ``block @ B`` and ``Bl @ block`` (~600M nnz, 4D-RISE ``StreamedMatrix``)."""
    import cupy as cp
    import cupyx.scipy.sparse as cpsp

    vcsr = load_ibdverse_rows(_IBD_600M_ROWS)
    nv = vcsr.normalized("parafac2")
    gpu = nv.to_gpu()

    # Build the sorted float32/int32 CSR baseline on host and move once so peak
    # VRAM stays ~6.1 GB (1.3 GB VCSR + 4.8 GB CSR), fitting easily on a 16 GB 5080.
    s32 = nv.to_scipy_sparse(dtype=np.float32)
    s32.sort_indices()
    csr = cpsp.csr_matrix(s32)
    del s32

    means = gpu.means
    rng = np.random.default_rng(0)
    B = cp.asarray(rng.normal(size=(vcsr.shape[1], _IBD_WIDTH)), dtype=cp.float32)
    Bl = cp.asarray(rng.normal(size=(_IBD_WIDTH, vcsr.shape[0])), dtype=cp.float32)
    corr_rmat = Bl.sum(axis=1)[:, None] * (-means)[None, :]

    def via_kernel_mm():
        return gpu @ B

    def via_csr_mm():
        return csr @ B + (-means) @ B

    def via_kernel_rmm():
        return Bl @ gpu

    def via_csr_rmm():
        return Bl @ csr + corr_rmat

    cp.testing.assert_allclose(via_kernel_mm(), via_csr_mm(), rtol=2e-4, atol=2e-4)
    cp.testing.assert_allclose(via_kernel_rmm(), via_csr_rmm(), rtol=2e-4, atol=2e-4)

    t_k_mm = best_gpu_time(via_kernel_mm)
    t_c_mm = best_gpu_time(via_csr_mm)
    t_k_rmm = best_gpu_time(via_kernel_rmm)
    t_c_rmm = best_gpu_time(via_csr_rmm)
    return {
        "cuda_time_ratio_kernel_over_csr": t_k_mm / t_c_mm,
        "cuda_rmatmul_ratio_kernel_over_csr": t_k_rmm / t_c_rmm,
        "cuda_device_bytes_ratio_vs_csr": gpu.nbytes / _csr_device_bytes(csr),
        "matmul_ms": t_k_mm * 1e3,
        "rmatmul_ms": t_k_rmm * 1e3,
    }


ALL: dict[str, Callable[[], dict[str, float]]] = {**FAST, **SLOW, **DOWNSTREAM, **CUDA}
