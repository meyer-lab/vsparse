"""GPU tests for block-streamed & VRAM-compressed IVCSR v2 views (#76)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from vsparse import VCSCAnnData, VCSRArray, cuda_is_available, open_gpu_stream

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not cuda_is_available(), reason="CUDA device or CuPy not available"),
]


def _write_vcsr_h5ad(tmp_path, n_obs=300, n_vars=500, density=0.08, seed=0):
    rng = np.random.default_rng(seed)
    mat = sp.random_array((n_obs, n_vars), density=density, format="lil", random_state=rng)
    mat[:5] = 0
    mat[120:125] = 0
    mat[-3:] = 0
    mat[:, 10:20] = 0
    csr = mat.tocsr()
    csr.data = rng.integers(1, 25, size=csr.nnz).astype(np.float32)
    va = VCSCAnnData(
        X=VCSRArray.from_scipy(csr),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(n_vars)]),
    )
    path = tmp_path / f"stream_{seed}.h5ad"
    va.write_h5ad(path)
    return path, va


@pytest.mark.parametrize("recipe", ["raw", "cp10k_log1p", "parafac2", "scanpy", "pearson"])
@pytest.mark.parametrize(
    ("budget", "max_block_nnz"),
    [
        ("1GB", 2000),  # all blocks resident compressed in VRAM
        (1, 1500),  # forced disk streaming (0 resident blocks)
        (1, 1),  # single-row blocks
    ],
    ids=["resident", "streamed", "single_row"],
)
def test_gpu_stream_matches_to_gpu(tmp_path, recipe, budget, max_block_nnz):
    import cupy as cp

    path, va = _write_vcsr_h5ad(tmp_path)
    assert va.X is not None
    ref = va.X.normalized(recipe).to_gpu()

    rng = np.random.default_rng(11)
    B = rng.normal(size=(va.shape[1], 16)).astype(np.float32)
    C = rng.normal(size=(8, va.shape[0])).astype(np.float32)
    v_right = rng.normal(size=(va.shape[1],)).astype(np.float32)
    v_left = rng.normal(size=(va.shape[0],)).astype(np.float32)

    with open_gpu_stream(
        path, recipe=recipe, device_budget=budget, max_block_nnz=max_block_nnz
    ) as gv:
        assert gv.shape == va.shape
        assert gv.nnz == va.X.nnz
        if budget == "1GB":
            assert gv.n_resident_blocks == gv.n_blocks
        else:
            assert gv.n_resident_blocks == 0

        np.testing.assert_allclose(
            cp.asnumpy(gv.means), cp.asnumpy(ref.means), rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(cp.asnumpy(gv @ B), cp.asnumpy(ref @ B), rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(cp.asnumpy(C @ gv), cp.asnumpy(C @ ref), rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(
            cp.asnumpy(gv @ v_right), cp.asnumpy(ref @ v_right), rtol=1e-4, atol=1e-3
        )
        np.testing.assert_allclose(
            cp.asnumpy(v_left @ gv), cp.asnumpy(v_left @ ref), rtol=1e-4, atol=1e-3
        )

        ab, ca = gv.matmul_both(B, C)
        np.testing.assert_allclose(cp.asnumpy(ab), cp.asnumpy(ref @ B), rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(cp.asnumpy(ca), cp.asnumpy(C @ ref), rtol=1e-4, atol=1e-3)


def test_gpu_stream_large_escaped_gaps(tmp_path):
    """Verify GPU Huffman decoder handles gaps >= 255 (multi-byte LEB128 escapes)."""
    import cupy as cp

    rng = np.random.default_rng(7)
    n_obs, n_vars = 80, 5000
    mat = sp.random_array((n_obs, n_vars), density=0.005, format="csr", random_state=rng)
    mat.data = rng.integers(1, 10, size=mat.nnz).astype(np.float32)
    va = VCSCAnnData(
        X=VCSRArray.from_scipy(mat),
        obs=pd.DataFrame(index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(n_vars)]),
    )
    path = tmp_path / "sparse_wide.h5ad"
    va.write_h5ad(path)

    assert va.X is not None
    ref = va.X.normalized("parafac2").to_gpu()
    B = rng.normal(size=(n_vars, 8)).astype(np.float32)
    with open_gpu_stream(path, recipe="parafac2", max_block_nnz=300) as gv:
        np.testing.assert_allclose(cp.asnumpy(gv @ B), cp.asnumpy(ref @ B), rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("recipe", ["raw", "cp10k_log1p", "parafac2", "pearson"])
@pytest.mark.parametrize(
    ("budget", "max_block_nnz"),
    [
        ("1GB", 2000),  # all blocks resident compressed in VRAM
        (1, 1500),  # forced disk streaming (0 resident blocks)
        (1, 1),  # single-row blocks
    ],
    ids=["resident", "streamed", "single_row"],
)
def test_gpu_stream_norms_match_to_gpu(tmp_path, recipe, budget, max_block_nnz):
    """``norm_sq``/``slice_norms`` on a streamed view match the in-memory GPU view."""
    import cupy as cp

    path, va = _write_vcsr_h5ad(tmp_path)
    assert va.X is not None
    ref = va.X.normalized(recipe).to_gpu()

    n_cond = 6
    rng = np.random.default_rng(23)
    # Conditions 0..n_cond-2 are populated; condition n_cond-1 is left empty.
    cond = rng.integers(0, n_cond - 1, size=va.shape[0]).astype(np.int32)
    assert not np.any(cond == n_cond - 1)
    assert len(np.unique(cond)) == n_cond - 1

    with open_gpu_stream(
        path, recipe=recipe, device_budget=budget, max_block_nnz=max_block_nnz
    ) as gv:
        if budget == "1GB":
            assert gv.n_resident_blocks == gv.n_blocks
        else:
            assert gv.n_resident_blocks == 0

        np.testing.assert_allclose(gv.norm_sq(), ref.norm_sq(), rtol=1e-4, atol=1e-4)

        got = gv.slice_norms(cond, n_cond)
        assert got.dtype == cp.float64
        assert got.shape == (n_cond,)
        np.testing.assert_allclose(
            cp.asnumpy(got), cp.asnumpy(ref.slice_norms(cond, n_cond)), rtol=1e-4, atol=1e-4
        )
        assert float(got[n_cond - 1]) == 0.0


def test_gpu_stream_norms_all_rows_one_condition(tmp_path):
    """``slice_norms`` with a single condition reduces to ``sqrt(norm_sq())``."""
    import cupy as cp

    path, va = _write_vcsr_h5ad(tmp_path)
    cond = np.zeros(va.shape[0], dtype=np.int32)
    with open_gpu_stream(path, recipe="parafac2", device_budget=1, max_block_nnz=900) as gv:
        one = cp.asnumpy(gv.slice_norms(cond, 1))
        np.testing.assert_allclose(one[0], np.sqrt(gv.norm_sq()), rtol=1e-5, atol=1e-5)


def _busy_current_stream(cp, n_iter=200_000_000):
    """Queue a long kernel on the current stream so default-stream work finishes late."""
    spin = cp.RawKernel(
        r"""
        extern "C" __global__ void spin(long long n, float* out) {
            float acc = 0.0f;
            for (long long i = 0; i < n; ++i) { acc = acc * 0.999999f + 1.0f; }
            if (acc == -1.0f) { out[0] = acc; }
        }
        """,
        "spin",
    )
    sink = cp.zeros(1, dtype=cp.float32)
    spin((1,), (1,), (np.int64(n_iter), sink))


def test_gpu_stream_orders_after_current_stream(tmp_path):
    """Products and norms wait for operands/outputs prepared on the current stream (#122).

    Some blocks are resident (decoded at once, with no host read to stall on) and the
    rest are streamed; a long kernel queued before each call widens the window in which
    the pipeline streams could otherwise read half-copied operands or unzeroed outputs.
    """
    import cupy as cp

    path, va = _write_vcsr_h5ad(tmp_path, n_obs=2000, n_vars=800, density=0.05)
    assert va.X is not None
    ref = va.X.normalized("parafac2").to_gpu()

    rng = np.random.default_rng(5)
    B = rng.normal(size=(va.shape[1], 32))  # NumPy float64: host copy + cast per call
    C = rng.normal(size=(32, va.shape[0]))
    cond = rng.integers(0, 4, size=va.shape[0]).astype(np.int32)
    want_ab = cp.asnumpy(ref @ B.astype(np.float32))
    want_ca = cp.asnumpy(C.astype(np.float32) @ ref)
    want_norm = ref.norm_sq()
    want_slices = cp.asnumpy(ref.slice_norms(cond, 4))

    with open_gpu_stream(path, recipe="parafac2", device_budget=200_000, max_block_nnz=500) as gv:
        assert 0 < gv.n_resident_blocks < gv.n_blocks

        for _ in range(3):
            _busy_current_stream(cp)
            np.testing.assert_allclose(cp.asnumpy(C @ gv), want_ca, rtol=1e-5, atol=1e-4)
            _busy_current_stream(cp)
            np.testing.assert_allclose(cp.asnumpy(gv @ B), want_ab, rtol=1e-5, atol=1e-4)
            _busy_current_stream(cp)
            ab, ca = gv.matmul_both(B, C)
            np.testing.assert_allclose(cp.asnumpy(ab), want_ab, rtol=1e-5, atol=1e-4)
            np.testing.assert_allclose(cp.asnumpy(ca), want_ca, rtol=1e-5, atol=1e-4)
            _busy_current_stream(cp)
            np.testing.assert_allclose(gv.norm_sq(), want_norm, rtol=1e-5)
            _busy_current_stream(cp)
            np.testing.assert_allclose(cp.asnumpy(gv.slice_norms(cond, 4)), want_slices, rtol=1e-5)
