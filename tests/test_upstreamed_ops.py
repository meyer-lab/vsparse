"""Tests for upstreamed sc-factor-bench ops: sum/mean, GPU norm_sq/slice_norms, sampled_dot, LinearOperator."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import vsparse


def _make_vcs(cls, shape=(45, 20), density=0.35, seed=0):
    rng = np.random.default_rng(seed)
    dense = rng.integers(0, 6, size=shape).astype(np.float64)
    dense[rng.random(shape) < (1.0 - density)] = 0.0
    # Leave one empty row to exercise empty-slice handling.
    dense[0, :] = 0.0
    return cls.from_scipy(sp.csr_array(dense)), dense


@pytest.mark.parametrize("cls", [vsparse.VCSRArray, vsparse.VCSCArray])
@pytest.mark.parametrize("recipe", sorted(vsparse.RECIPES))
def test_normalized_view_sum_and_mean_cpu(cls, recipe):
    arr, _ = _make_vcs(cls, seed=1)
    nv = arr.normalized(recipe)
    dense = nv.toarray()

    np.testing.assert_allclose(nv.sum(), dense.sum(), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(nv.sum(axis=0), dense.sum(axis=0), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(nv.sum(axis=1), dense.sum(axis=1), rtol=1e-11, atol=1e-11)

    np.testing.assert_allclose(nv.mean(), dense.mean(), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(nv.mean(axis=0), dense.mean(axis=0), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(nv.mean(axis=1), dense.mean(axis=1), rtol=1e-11, atol=1e-11)

    with pytest.raises(ValueError, match="axis"):
        nv.sum(axis=2)
    with pytest.raises(ValueError, match="axis"):
        nv.mean(axis=2)


@pytest.mark.parametrize("cls", [vsparse.VCSRArray, vsparse.VCSCArray])
def test_as_linear_operator_cpu(cls):
    rng = np.random.default_rng(2)
    arr, raw_dense = _make_vcs(cls, seed=2)
    v = rng.standard_normal(arr.shape[1])
    w = rng.standard_normal(arr.shape[0])
    V2 = rng.standard_normal((arr.shape[1], 4))
    W2 = rng.standard_normal((arr.shape[0], 3))

    lo_raw = arr.as_linear_operator()
    np.testing.assert_allclose(lo_raw.matvec(v), raw_dense @ v, rtol=1e-11)
    np.testing.assert_allclose(lo_raw.rmatvec(w), raw_dense.T @ w, rtol=1e-11)
    np.testing.assert_allclose(lo_raw.matmat(V2), raw_dense @ V2, rtol=1e-11)
    np.testing.assert_allclose(lo_raw.rmatmat(W2), raw_dense.T @ W2, rtol=1e-11)

    nv = arr.normalized("parafac2")
    nv_dense = nv.toarray()
    lo_nv = nv.as_linear_operator()
    np.testing.assert_allclose(lo_nv.matvec(v), nv_dense @ v, rtol=1e-11)
    np.testing.assert_allclose(lo_nv.rmatvec(w), nv_dense.T @ w, rtol=1e-11)
    np.testing.assert_allclose(lo_nv.matmat(V2), nv_dense @ V2, rtol=1e-11)
    np.testing.assert_allclose(lo_nv.rmatmat(W2), nv_dense.T @ W2, rtol=1e-11)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sampled_dot_cpu(dtype):
    rng = np.random.default_rng(3)
    vcsr, raw_dense = _make_vcs(vsparse.VCSRArray, shape=(40, 18), seed=3)
    vcsc = vsparse.VCSCArray.from_scipy(sp.csc_array(raw_dense))
    csr = sp.csr_array(raw_dense)

    u = rng.standard_normal((40, 6)).astype(dtype)
    v = rng.standard_normal((18, 6)).astype(dtype)
    uv = u @ v.T

    # VCSR: aligned with vcsr.indices
    got_csr_vcs = vcsr.sampled_dot(u, v)
    rows_vcs = np.repeat(np.arange(40), np.diff(vcsr.value_ptr[vcsr.major_ptr]))
    np.testing.assert_allclose(got_csr_vcs, uv[rows_vcs, vcsr.indices], rtol=1e-5)

    # VCSC: aligned with vcsc.indices
    got_csc_vcs = vcsc.sampled_dot(u, v)
    cols_vcs = np.repeat(np.arange(18), np.diff(vcsc.value_ptr[vcsc.major_ptr]))
    np.testing.assert_allclose(got_csc_vcs, uv[vcsc.indices, cols_vcs], rtol=1e-5)

    # SciPy CSR: aligned with csr.data
    got_scipy = vsparse.sampled_dot(csr, u, v)
    rows_sp = np.repeat(np.arange(40), np.diff(csr.indptr))
    np.testing.assert_allclose(got_scipy, uv[rows_sp, csr.indices], rtol=1e-5)

    # Empty matrix
    empty = vsparse.VCSRArray.from_scipy(sp.csr_array((5, 4)))
    assert empty.sampled_dot(np.ones((5, 2), dtype), np.ones((4, 2), dtype)).shape == (0,)


@pytest.mark.cuda
@pytest.mark.skipif(not vsparse.cuda_is_available(), reason="no CUDA device")
@pytest.mark.parametrize("cls", [vsparse.VCSRArray, vsparse.VCSCArray])
@pytest.mark.parametrize("recipe", sorted(vsparse.RECIPES))
def test_cuda_norm_sq_slice_norms_sum_mean(cls, recipe):
    import cupy as cp

    arr, _ = _make_vcs(cls, shape=(60, 24), seed=4)
    nv = arr.normalized(recipe)
    gv = nv.to_gpu()

    np.testing.assert_allclose(gv.norm_sq(), nv.norm_sq(), rtol=1e-4, atol=1e-4)

    cond = np.random.default_rng(4).integers(0, 5, size=arr.shape[0])
    np.testing.assert_allclose(
        cp.asnumpy(gv.slice_norms(cond, 5)), nv.slice_norms(cond, 5), rtol=1e-4, atol=1e-4
    )

    np.testing.assert_allclose(gv.sum(), nv.sum(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cp.asnumpy(gv.sum(axis=0)), nv.sum(axis=0), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cp.asnumpy(gv.sum(axis=1)), nv.sum(axis=1), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gv.mean(), nv.mean(), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cp.asnumpy(gv.mean(axis=0)), nv.mean(axis=0), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(cp.asnumpy(gv.mean(axis=1)), nv.mean(axis=1), rtol=1e-4, atol=1e-4)


@pytest.mark.cuda
@pytest.mark.skipif(not vsparse.cuda_is_available(), reason="no CUDA device")
def test_cuda_as_linear_operator_and_sampled_dot():
    rng = np.random.default_rng(5)
    vcsr, raw_dense = _make_vcs(vsparse.VCSRArray, shape=(50, 20), seed=5)
    vcsc = vsparse.VCSCArray.from_scipy(sp.csc_array(raw_dense))
    csr = sp.csr_array(raw_dense)

    nv = vcsr.normalized("parafac2")
    gv = nv.to_gpu()
    lo = gv.as_linear_operator()
    v = rng.standard_normal(20)
    w = rng.standard_normal(50)
    V2 = rng.standard_normal((20, 4))
    W2 = rng.standard_normal((50, 3))
    dense = nv.toarray()
    np.testing.assert_allclose(lo.matvec(v), dense @ v, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(lo.rmatvec(w), dense.T @ w, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(lo.matmat(V2), dense @ V2, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(lo.rmatmat(W2), dense.T @ W2, rtol=1e-4, atol=1e-4)

    for dtype in (np.float32, np.float64):
        u_f = rng.standard_normal((50, 8)).astype(dtype)
        v_f = rng.standard_normal((20, 8)).astype(dtype)
        np.testing.assert_allclose(
            vcsr.sampled_dot(u_f, v_f, gpu=True), vcsr.sampled_dot(u_f, v_f), rtol=1e-5
        )
        np.testing.assert_allclose(
            vcsc.sampled_dot(u_f, v_f, gpu=True), vcsc.sampled_dot(u_f, v_f), rtol=1e-5
        )
        np.testing.assert_allclose(
            vsparse.sampled_dot(csr, u_f, v_f, gpu=True),
            vsparse.sampled_dot(csr, u_f, v_f),
            rtol=1e-5,
        )
