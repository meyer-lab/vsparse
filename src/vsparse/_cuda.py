"""CUDA transfer and matmul kernels for the normalized VCS views.

:meth:`~vsparse._norm_common.NormalizedViewBase.to_gpu` moves a normalized
view onto an NVIDIA GPU as a :class:`CudaNormalizedView`, which supports the
same ``@``/``__rmatmul__`` the CPU view does. The array keeps its
value-compressed layout on the device -- the transfer is the same five arrays
the host holds (``major_ptr``/``values``/``value_ptr``/``indices`` plus the
``O(n_rows + n_cols)`` statistics), never an expanded one-float-per-nonzero
copy. That matters more on a GPU than on a host, since device memory is the
scarcer resource: the whole reason to hold a count matrix in VCS form is that
the expanded form does not fit.

Keeping the layout is also what forces custom kernels. cuSPARSE speaks CSR and
CSC only, so nothing in CuPy can walk the two-level
``major_ptr -> (values, value_ptr) -> indices`` structure; the four kernels
below do, and :meth:`CudaNormalizedView.to_cupy_sparse` is the expanded
alternative they are measured against (see ``benchmarks/cases.py``).

Everything floating-point on the device is ``float32``
-- see :data:`DEVICE_DTYPE` and the precision note on :func:`to_gpu`.

Kernel structure
----------------

As on the host (:mod:`vsparse._vcs_matmul`), ``A_norm = Delta + 1 (x) (-c*s)``
with ``Delta`` nonzero only on the stored entries, so only ``Delta @ B`` /
``B @ Delta`` need a kernel; the rank-1 term is a CuPy one-liner.

Each of the four kernels is one warp per major slice, grid-strided (or per
*chunk* of a slice, see below). The warp's 32 lanes split two ways: ``ww`` lanes
(the smallest power of two at or above the dense width, capped at 32) cover the width, and the remaining
``groups = 32 / ww`` lane-groups walk the slice's nonzeros in stride. A
PARAFAC2-shaped width of 8 would otherwise leave 24 of 32 lanes idle on every
nonzero; splitting recovers them.

The four are the two independent binary choices the host kernels also make:

- *which axis the statistics hang off* -- VCSR's major slice is a row, so
  ``row_scale`` is uniform across the slice and ``gene_scale``/``col_post_scale``
  vary per nonzero; VCSC is the reverse.
- *aligned or not* -- when the output's disjoint axis is the major axis
  (VCSR for ``self @ B``, VCSC for ``B @ self``) each warp owns its output row
  outright, so it accumulates in registers, reduces across lane-groups with
  ``__shfl_down_sync``, and stores once. In the misaligned direction the output
  index varies per nonzero, so the kernel ``atomicAdd``s instead.

The host's answer to that misaligned direction -- a private per-thread
accumulator, capped by :func:`~vsparse._ops.accumulator_threads` -- has no
analogue here and needs none: ``nthreads`` on a GPU is in the tens of
thousands, so a private copy each is out of the question, while float32
``atomicAdd`` is a single hardware instruction and contention is low when the
scattered index is a cell id. The cost is that the misaligned kernels sum in
nondeterministic order, so repeated runs can differ in the last bits. The
aligned kernels are deterministic.

Two things are chosen per launch, not per kernel, from profiling these kernels
on a 60,000 x 2,000 matrix at 5% density (see ``benchmarks/cases.py``):

- *Accumulators.* An aligned kernel keeps ``acc`` partial sums per lane, enough
  for the width to be covered in one pass (:func:`_accumulators`). It used to
  always keep four, predicated off past the width: at a width of 16 that was
  three dead multiply-adds per nonzero and enough registers (50) to cap the SM
  at four blocks, where one accumulator fits in 40 and allows six. The kernels
  are compiled once per accumulator count in use, so each width gets its own.
- *Chunks.* Two things leave warps idle: a matrix with few major slices -- a
  few thousand genes in a VCSC -- launches under one wave, and a skewed one
  (a gene expressed in most cells) has a few giant slices whose single warp
  sets the kernel's tail while the rest of the device waits. :func:`_chunk_nnz`
  picks a chunk size and every slice is cut into ``ceil(nnz / chunk)`` chunks,
  one warp each, so work is balanced by nonzeros rather than by slice count;
  the work list is built once per chunk size (:func:`_build_plan`). The aligned
  kernels then write one partial row per cut slice, summed afterwards in a fixed
  order, so they stay deterministic; the misaligned ones just ``atomicAdd`` as
  they already did. When no slice is cut the original one-warp-per-slice
  kernel runs, a separate compilation, because the chunk bounds cost ~25% at the
  widest widths where they do nothing.
- *Vector loads.* The aligned kernels gather one dense-operand row per nonzero,
  and when the width is a multiple of four they do it with ``float4`` loads
  (:data:`_VECTOR_WIDTH`), so ``width / 4`` lanes cover the width. That is a
  third compilation axis, and it shifts what "lanes across the width" means for
  the accumulator count and the split threshold, which are both expressed in the
  vector units actually loaded.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from vsparse._norm_common import _G_CODES, G_IDENTITY, G_LOG1P, G_LOG1P_1000X, G_SQRT

if TYPE_CHECKING:
    from vsparse._norm_common import NormalizedViewBase

__all__ = ["DEVICE_DTYPE", "CudaNormalizedView", "cuda_is_available", "to_gpu"]

#: Every floating-point array on the device, without exception: values, the
#: statistics, the dense operand and the result.
DEVICE_DTYPE = np.float32

#: Threads per block, as (lanes, warps). One warp handles one major slice.
_WARP = 32
_WARPS_PER_BLOCK = 8

#: Width accumulators each lane may hold in the aligned kernels. A warp covers
#: ``ww * _ACC_MAX`` columns of the dense operand per pass over the slice, so
#: any width up to 128 is a single pass; wider needs one pass per chunk. This
#: is only the cap: the kernels are compiled once per accumulator count
#: actually needed (see :func:`_accumulators`), so a width that needs one
#: accumulator pays for one, not for four predicated-off ones.
_ACC_MAX = 4

#: Blocks to launch. Capped rather than one-per-slice so a matrix with millions
#: of cells doesn't build an enormous grid for slices that are mostly empty;
#: the kernels grid-stride, so any cap is correct.
_MAX_BLOCKS = 4096

#: Cutting major slices into chunks, one warp each. Two reasons, one mechanism.
#: A matrix with few slices (a 2,000-gene VCSC) otherwise launches under a
#: single wave, and kernels that spend their time waiting on gathers need many
#: resident warps to hide that. And a skewed matrix has a few giant slices (a
#: gene in most cells) whose single warp sets the kernel's tail while the rest
#: of the device idles. :func:`_chunk_nnz` picks a chunk size that gives about
#: ``_TARGET_WARPS_PER_SM`` work items per SM (a couple of waves, so the tail
#: balances), never below ``_MIN_CHUNK_NNZ`` nonzeros, where the per-chunk setup
#: (a binary search) would cost more than the parallelism buys; every slice is
#: then cut into ``ceil(nnz_slice / chunk)`` chunks, so big slices get many and
#: small ones stay whole. When ``ww`` (the lanes covering the width) is below
#: ``_MIN_SPLIT_WW`` the other ``32 / ww`` lane-groups already walk nonzeros
#: side by side, so the warp is not short of loads in flight and cutting slices
#: only to add warps measured 10-15% slower at widths 1-4; the chunk is then
#: ``_NARROW_CHUNK_FACTOR`` times larger, enough to bound a giant slice's tail
#: without touching an ordinary one.
_TARGET_WARPS_PER_SM = 128
_MIN_CHUNK_NNZ = 256
_MIN_SPLIT_WW = 8
_NARROW_CHUNK_FACTOR = 8

#: The aligned kernels gather each dense-operand row with ``float4`` loads when
#: the width is a multiple of this: a quarter of the load instructions, which
#: measured 1.5-2.4x faster at widths 8-64 and ~10-30% at 128-256. CuPy
#: allocations are 256-byte aligned, so with ``width * 4`` a multiple of 16
#: bytes every row is too. Other widths keep scalar loads. The misaligned
#: kernels stay scalar: ``atomicAdd(float4*)`` needs sm_90 and gained <10%,
#: since the atomics, not the ``B`` loads, dominate them.
_VECTOR_WIDTH = 4


def cuda_is_available() -> bool:
    """Whether CuPy is importable and a CUDA device is actually present."""
    try:
        import cupy as cp
    except ImportError:
        return False
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # pragma: no cover - driver present but unusable
        return False


def _require_cupy() -> Any:
    try:
        import cupy as cp
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ImportError(
            "vsparse CUDA support requires CuPy; install it with `pip install vsparse[cuda]`"
        ) from exc
    return cp


# -- kernel source ------------------------------------------------------------
#
# Assembled from fragments rather than written out four times: the four kernels
# differ only in the two substitutions described in the module docstring, and
# spelling each one out in full would be ~200 lines of near-identical CUDA.

_APPLY_G_SRC = f"""
__device__ __forceinline__ float apply_g(const float x, const int g_code) {{
    if (g_code == {G_LOG1P}) return log1pf(x);
    if (g_code == {G_LOG1P_1000X}) return log10f(1.0f + 1000.0f * x);
    if (g_code == {G_SQRT}) return x > 0.0f ? sqrtf(x) : 0.0f;
    return x;
}}
"""

_PREAMBLE = (
    "#define FULL_MASK 0xffffffffu\n"
    + _APPLY_G_SRC
    + """
// The aligned kernels' inner loop is written once over a vector type VT: a
// plain float, or a float4 when the width is a multiple of four (see VEC).
__device__ __forceinline__ void fma_into(float& a, const float d, const float b) { a += d * b; }
__device__ __forceinline__ void fma_into(float4& a, const float d, const float4 b) {
    a.x += d * b.x; a.y += d * b.y; a.z += d * b.z; a.w += d * b.w;
}
__device__ __forceinline__ float zero_of(float*) { return 0.0f; }
__device__ __forceinline__ float4 zero_of(float4*) { return make_float4(0.f, 0.f, 0.f, 0.f); }
__device__ __forceinline__ float shfl_down(const float a, const int off) {
    return __shfl_down_sync(FULL_MASK, a, off);
}
__device__ __forceinline__ float4 shfl_down(const float4 a, const int off) {
    return make_float4(__shfl_down_sync(FULL_MASK, a.x, off), __shfl_down_sync(FULL_MASK, a.y, off),
                       __shfl_down_sync(FULL_MASK, a.z, off), __shfl_down_sync(FULL_MASK, a.w, off));
}
__device__ __forceinline__ void add_into(float& a, const float b) { a += b; }
__device__ __forceinline__ void add_into(float4& a, const float4 b) {
    a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
}
"""
)

#: The transforms ``apply_g`` implements. A ``g_code`` missing from here would
#: fall through its final ``return x`` and silently compute the identity, so
#: this asserts against the host's own set instead: adding a transform to
#: :data:`~vsparse._norm_common.RECIPES` without teaching the kernels about it
#: fails at import, not in someone's results.
_CUDA_G_CODES = frozenset({G_IDENTITY, G_LOG1P, G_LOG1P_1000X, G_SQRT})
if _CUDA_G_CODES != _G_CODES:
    raise RuntimeError(
        f"vsparse._cuda's apply_g implements {sorted(_CUDA_G_CODES)} but "
        f"vsparse._norm_common defines {sorted(_G_CODES)}; add the missing "
        "transform to the CUDA _PREAMBLE"
    )

#: Arguments, identical for all four kernels. ``B``/``out`` are both
#: ``(*, width)`` and C-contiguous, whichever direction the product runs in.
_SIGNATURE = """
extern "C" __global__ void {name}(
    const ptr_t* __restrict__ major_ptr,
    const float* __restrict__ values,
    const ptr_t* __restrict__ value_ptr,
    const idx_t* __restrict__ indices,
    const float* __restrict__ row_scale,
    const float2* __restrict__ gene_stats,
    const int g_code,
    const float* __restrict__ B,
    float* __restrict__ out,
    const long long n_major,
    const int width,
    const int ww,
    const int groups{extra})
"""

#: What a chunked kernel takes beyond the whole one's arguments: the work list
#: (see :class:`_Plan`) and the scratch the multi-chunk slices write partial
#: rows to. In a chunked launch ``n_major`` counts work items, not slices.
_CHUNKED_ARGS = """,
    const int* __restrict__ item_maj,
    const ptr_t* __restrict__ item_ks,
    const ptr_t* __restrict__ item_ke,
    const int* __restrict__ item_row,
    float* __restrict__ scratch"""

#: Per-warp lane bookkeeping, shared by every variant. ``wl`` indexes the
#: width, ``nl`` the lane-group.
_WARP_HEAD = """
{
    const int lane = threadIdx.x;
    const int wl = lane & (ww - 1);
    const int nl = lane / ww;
    const long long stride = (long long)gridDim.x * blockDim.y;
"""

#: Two ways to hand slices to warps, and the two walks that go with them. Each
#: variant is a ``(slices, walk, orow)`` triple of source fragments; a kernel is
#: compiled for one of them (see :func:`_build_source`).
#:
#: *Whole*: one warp per major slice, grid-strided -- the original scheme, and
#: the right one whenever there are enough slices to fill the device.
#:
#: *Chunked*: a warp's unit of work is a (major slice, chunk) pair, ``split``
#: chunks to a slice, so a matrix with few slices still fills the device. The
#: chunk is a contiguous share ``[ks, ke)`` of the slice's *flat* index range,
#: split by position rather than by value-run because the runs are wildly
#: uneven (a count matrix is mostly one value). ``ustart`` is the run containing
#: ``ks``, found by binary search over the slice's ``value_ptr`` entries; chunk
#: 0 starts at the slice start and skips the search.
#:
#: They are separate kernels, not one with ``split == 1`` as the fast case,
#: because the chunk bounds are not free: clipping every run to ``[ks, ke)`` and
#: carrying ``ks``/``ke``/``ustart`` through the loop measured ~25% slower at a
#: width of 128 (four accumulators, so register pressure shows), for a split of
#: one where it does nothing.
_SLICES_WHOLE = """
    for (long long maj = (long long)blockIdx.x * blockDim.y + threadIdx.y;
         maj < n_major; maj += stride) {
        const long long mstart = major_ptr[maj];
        const long long mstop = major_ptr[maj + 1];
"""

_SLICES_CHUNKED = """
    for (long long item = (long long)blockIdx.x * blockDim.y + threadIdx.y;
         item < n_major; item += stride) {
        const long long maj = item_maj[item];
        const long long mstart = major_ptr[maj];
        const long long mstop = major_ptr[maj + 1];
        const long long kbeg = value_ptr[mstart];
        const long long ks = item_ks[item];
        const long long ke = item_ke[item];
        long long ustart = mstart;
        if (ks > kbeg) {
            long long lo = mstart, hi = mstop - 1;
            while (lo < hi) {
                const long long mid = lo + (hi - lo + 1) / 2;
                if (value_ptr[mid] <= ks) lo = mid; else hi = mid - 1;
            }
            ustart = lo;
        }
"""

#: VCSR: the major slice is a row, so ``row_scale`` is uniform over it and the
#: per-gene statistics are looked up per nonzero (and a zero-variance gene is
#: skipped one nonzero at a time).
_SCALES_MAJOR_IS_ROW = {
    "hoist": """
        const float rs = row_scale[maj];
""",
    "delta": """
            const float2 gp = gene_stats[mi];
            const float gs = gp.x;
            if (!(gs > 0.0f)) continue;
            const float d = gp.y * apply_g(v / rs / gs, g_code);
""",
}

#: VCSC: the major slice is a gene, so the per-gene statistics are uniform over
#: it -- including the zero-variance test, which skips the whole slice -- and
#: ``row_scale`` is the per-nonzero lookup.
_SCALES_MAJOR_IS_COL = {
    "hoist": """
        const float2 gp = gene_stats[maj];
        const float gs = gp.x;
        if (!(gs > 0.0f)) continue;
        const float s = gp.y;
""",
    "delta": """
            const float d = s * apply_g(v / row_scale[mi] / gs, g_code);
""",
}

#: The per-nonzero walk itself, shared by both bodies so the two cannot drift
#: apart in how they stride the layout. Opens two loops -- over the slice's
#: unique values, then over the indices sharing each -- which ``_WALK_CLOSE``
#: closes, and leaves ``mi`` (the minor index) and ``d`` (the ``Delta`` entry)
#: in scope between them. Lane-group ``nl`` starts ``nl`` into each run and
#: steps by ``groups``, so the groups split the run between them.
_WALK_WHOLE = """
            for (long long u = mstart; u < mstop; ++u) {{
                const float v = values[u];
                const long long kstop = value_ptr[u + 1];
                for (long long kk = value_ptr[u] + nl; kk < kstop; kk += groups) {{
                    const unsigned int mi = indices[kk];
{delta}"""

#: The same walk over this warp's chunk ``[ks, ke)`` only: it starts at the run
#: containing ``ks``, stops at the first run starting at or past ``ke``, and
#: clips the runs at either end to the chunk.
_WALK_CHUNKED = """
            for (long long u = ustart; u < mstop; ++u) {{
                const long long ubeg = value_ptr[u];
                if (ubeg >= ke) break;
                const float v = values[u];
                const long long kbegin = ubeg > ks ? ubeg : ks;
                const long long uend = value_ptr[u + 1];
                const long long kstop = uend < ke ? uend : ke;
                for (long long kk = kbegin + nl; kk < kstop; kk += groups) {{
                    const int mi = indices[kk];
{delta}"""

#: Where an aligned warp stores its row. A slice with one chunk owns its output
#: row; one with several writes a partial row to scratch (``item_row`` is the
#: scratch row's complement), summed into the output row afterwards.
_OROW_WHOLE = "out + maj * (long long)width"
_OROW_CHUNKED = (
    "item_row[item] >= 0 ? out + (long long)item_row[item] * width"
    " : scratch + (long long)(~item_row[item]) * width"
)

_WALK_CLOSE = """
                }}
            }}"""

#: Aligned: the warp owns output row ``maj`` (or, chunked, one partial row of
#: it, ``split`` of them to a slice, summed afterwards in a fixed order), so it
#: accumulates the width in registers, reduces across lane-groups, and stores
#: once. The dense operand is indexed by the per-nonzero minor index.
_BODY_ALIGNED = """
{hoist}
        // VT is float, or float4 when VEC == 4: `width` is then a multiple of
        // four and every row of B and of the output is 16-byte aligned, so each
        // gather is one 128-bit load instead of four 32-bit ones. `wv` is the
        // width in VT's, and `ww` counts lanes across those.
        VT* const orow = (VT*)({orow_ptr});
        const VT* const Bv = (const VT*)B;
        const int wv = width / VEC;
        for (int cbase = 0; cbase < wv; cbase += ww * ACC_MAX) {{
            VT acc[ACC_MAX];
            #pragma unroll
            for (int a = 0; a < ACC_MAX; ++a) acc[a] = zero_of((VT*)0);
{walk_open}
                    const VT* const brow = Bv + (long long)mi * wv;
                    #pragma unroll
                    for (int a = 0; a < ACC_MAX; ++a) {{
                        const int c = cbase + a * ww + wl;
                        if (c < wv) fma_into(acc[a], d, brow[c]);
                    }}{walk_close}

            // Lanes sharing a `wl` sit `ww` apart, so folding by ww, 2*ww, ...
            // lands each column's total in the nl == 0 group.
            #pragma unroll
            for (int a = 0; a < ACC_MAX; ++a) {{
                for (int off = ww; off < {warp}; off <<= 1)
                    add_into(acc[a], shfl_down(acc[a], off));
            }}
            if (nl == 0) {{
                #pragma unroll
                for (int a = 0; a < ACC_MAX; ++a) {{
                    const int c = cbase + a * ww + wl;
                    if (c < wv) orow[c] = acc[a];
                }}
            }}
        }}
    }}
}}
"""

#: Misaligned: the output row varies per nonzero, so there is nothing to
#: accumulate in a register and the kernel scatters with atomicAdd. The dense
#: operand is the one indexed by ``maj`` here, so its row is loop-invariant.
_BODY_MISALIGNED = """
{hoist}
        const float* const brow = B + maj * (long long)width;
{walk_open}
                    float* const orow = out + (long long)mi * width;
                    for (int c = wl; c < width; c += ww)
                        atomicAdd(orow + c, d * brow[c]);{walk_close}
    }}
}}
"""

#: ``name -> (body template, scale fragments)``. The names encode the format
#: the kernel walks and the direction of the product.
_KERNELS = {
    "matmul_delta_csr": (_BODY_ALIGNED, _SCALES_MAJOR_IS_ROW),
    "rmatmul_delta_csc": (_BODY_ALIGNED, _SCALES_MAJOR_IS_COL),
    "matmul_delta_csc": (_BODY_MISALIGNED, _SCALES_MAJOR_IS_COL),
    "rmatmul_delta_csr": (_BODY_MISALIGNED, _SCALES_MAJOR_IS_ROW),
}


def _build_source(acc: int, chunked: bool, vec: int, idx_t: str, ptr_t: str) -> str:
    """The full CUDA source for ``acc`` accumulators per lane, ``vec`` floats wide.

    ``idx_t``/``ptr_t`` are the C types of the device ``indices`` and of the two
    pointer arrays (see :func:`_index_dtype` and :func:`_pointer_dtype`).

    All four kernels, assembled from the fragments above, for either the whole
    or the chunked way of handing slices to warps. ``acc`` only matters to the
    aligned kernels; the misaligned ones loop over the width instead and
    ignore ``vec``.
    """
    slices, walk, orow_ptr, extra = (
        (_SLICES_CHUNKED, _WALK_CHUNKED, _OROW_CHUNKED, _CHUNKED_ARGS)
        if chunked
        else (_SLICES_WHOLE, _WALK_WHOLE, _OROW_WHOLE, "")
    )
    vt = "float4" if vec == 4 else "float"
    parts = [
        f"#define ACC_MAX {acc}\n#define VEC {vec}\n#define VT {vt}\n"
        f"typedef {idx_t} idx_t;\ntypedef {ptr_t} ptr_t;\n",
        _PREAMBLE,
    ]
    for name, (body, scales) in _KERNELS.items():
        # The walk is spliced in before formatting, not passed to it, because
        # it carries a `{delta}` of its own that the same pass has to expand.
        spliced = body.replace("{walk_open}", walk).replace("{walk_close}", _WALK_CLOSE)
        parts.append(_SIGNATURE.format(name=name, extra=extra))
        parts.append(_WARP_HEAD)
        parts.append(slices)
        parts.append(spliced.format(warp=_WARP, orow_ptr=orow_ptr, **scales))
    return "".join(parts)


#: numpy dtype -> the C type the kernels see it as.
_C_TYPES = {
    np.dtype(np.uint16): "unsigned short",
    np.dtype(np.uint32): "unsigned int",
    np.dtype(np.int32): "int",
    np.dtype(np.int64): "long long",
}

_module_cache: dict[tuple[int, bool, int, np.dtype, np.dtype], Any] = {}


def _index_dtype(n_minor: int) -> np.dtype:
    """Narrowest unsigned dtype holding every minor index of an axis of this length."""
    return np.dtype(np.uint16 if n_minor <= np.iinfo(np.uint16).max + 1 else np.uint32)


def _pointer_dtype(max_entry: int) -> np.dtype:
    """``int32`` when a pointer array's largest entry fits, else ``int64``."""
    return np.dtype(np.int32 if max_entry <= np.iinfo(np.int32).max else np.int64)


def _module(acc: int, chunked: bool, vec: int, idx_dtype: np.dtype, ptr_dtype: np.dtype) -> Any:
    """The compiled :class:`cupy.RawModule` for a variant, built once per process.

    Variants are compiled lazily, so a process only pays for the accumulator
    counts, slice schemes and index/pointer widths its matrices actually reach.
    """
    key = (acc, chunked, vec, idx_dtype, ptr_dtype)
    if key not in _module_cache:
        cp = _require_cupy()
        # --use_fast_math: measured 24% off the parafac2 kernel (every recipe
        # but "raw" puts a transcendental on every nonzero) while the worst
        # relative error against the float64 host view moved from 2.3e-7 to
        # 3.4e-7 -- nothing, next to the float32 the whole device path is
        # already committed to. Its denormal flushing is if anything the safer
        # behaviour here: a denormal `gene_scale` fails the `> 0.0f` guard and
        # its column is skipped, rather than dividing into an infinity.
        source = _build_source(acc, chunked, vec, _C_TYPES[idx_dtype], _C_TYPES[ptr_dtype])
        _module_cache[key] = cp.RawModule(code=source, options=("--use_fast_math",))
    return _module_cache[key]


@functools.cache
def _sm_count(device_id: int) -> int:
    """Streaming multiprocessors on a device (cached: the attribute query is a driver call)."""
    cp = _require_cupy()
    attr = cp.cuda.runtime.cudaDevAttrMultiProcessorCount
    return int(cp.cuda.runtime.deviceGetAttribute(attr, device_id))


def _accumulators(width: int, ww: int) -> int:
    """Accumulators a lane needs to cover ``width`` in one pass, capped at ``_ACC_MAX``."""
    return min(_ACC_MAX, max(1, -(-width // ww)))


def _chunk_nnz(nnz: int, sm_count: int, columns: int) -> int:
    """Target nonzeros per chunk; every slice is cut into ``ceil(its nnz / this)`` chunks.

    ``columns`` is the dense columns the width lanes cover in one load: ``ww``
    for scalar loads, ``4 * ww`` for float4 ones.
    """
    chunk = max(_MIN_CHUNK_NNZ, -(-nnz // (sm_count * _TARGET_WARPS_PER_SM)))
    return chunk * _NARROW_CHUNK_FACTOR if columns < _MIN_SPLIT_WW else chunk


class _Plan(NamedTuple):
    """The work list of a chunked launch: slices cut into chunks of about ``chunk_nnz``.

    Item ``i`` is the share ``[item_ks[i], item_ke[i])`` of the flat index range
    of slice ``item_maj[i]``. A slice with several chunks writes one partial row
    per chunk to scratch (``item_row`` holds its complement, ``~row``) and
    ``multi_*`` describe how to sum them back: slice ``multi_slice[k]`` owns
    ``multi_count[k]`` scratch rows from ``multi_first[k]``.
    """

    n_items: int
    n_scratch: int
    item_maj: Any
    item_ks: Any
    item_ke: Any
    item_row: Any
    multi_slice: Any
    multi_first: Any
    multi_count: Any


def _build_plan(cp: Any, major_ptr: Any, value_ptr: Any, chunk_nnz: int) -> _Plan:
    """Cut every slice into ``ceil(nnz / chunk_nnz)`` chunks (at least one) of equal size."""
    n_major = len(major_ptr) - 1
    start = value_ptr[major_ptr[:-1]].astype(cp.int64)
    size = value_ptr[major_ptr[1:]].astype(cp.int64) - start
    nch = cp.maximum(1, -(-size // chunk_nnz))
    first = cp.cumsum(nch) - nch
    n_items = int(nch.sum())
    maj = cp.repeat(cp.arange(n_major, dtype=cp.int64), nch)
    rank = cp.arange(n_items, dtype=cp.int64) - first[maj]
    ks = start[maj] + size[maj] * rank // nch[maj]
    ke = start[maj] + size[maj] * (rank + 1) // nch[maj]
    is_multi = nch[maj] > 1
    scratch_row = cp.cumsum(is_multi) - 1
    multi_slice = cp.flatnonzero(nch > 1)
    multi_count = nch[multi_slice]
    return _Plan(
        n_items,
        int(is_multi.sum()),
        maj.astype(cp.int32),
        ks.astype(value_ptr.dtype),
        ke.astype(value_ptr.dtype),
        cp.where(is_multi, ~scratch_row, maj).astype(cp.int32),
        multi_slice.astype(cp.int32),
        (cp.cumsum(multi_count) - multi_count).astype(cp.int32),
        multi_count.astype(cp.int32),
    )


#: Sums a multi-chunk slice's partial rows into its output row, in a fixed order.
_REDUCE_SOURCE = """
extern "C" __global__ void reduce_partials(
    const float* __restrict__ scratch, const int* __restrict__ slice,
    const int* __restrict__ first, const int* __restrict__ count,
    float* __restrict__ out, const int width)
{
    const int m = blockIdx.x;
    const float* part = scratch + (long long)first[m] * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float total = 0.0f;
        for (int k = 0; k < count[m]; ++k) total += part[(long long)k * width + c];
        out[(long long)slice[m] * width + c] = total;
    }
}
"""


@functools.cache
def _reduce_kernel() -> Any:
    return _require_cupy().RawKernel(_REDUCE_SOURCE, "reduce_partials")


class _Launch(NamedTuple):
    """Everything a launch needs beyond the data and the work list."""

    ww: int
    groups: int
    acc: int
    chunk_nnz: int
    vec: int


def _launch_config(nnz: int, width: int, sm_count: int, *, aligned: bool = False) -> _Launch:
    """The launch for ``nnz`` stored values, a dense width, and a device of ``sm_count`` SMs.

    ``aligned`` marks the register-accumulating kernels, which load ``float4``
    when ``width`` is a multiple of four (:data:`_VECTOR_WIDTH`), so ``width / 4``
    lanes cover the width. The misaligned kernels ``atomicAdd`` scalars and
    always take ``vec == 1``.
    """
    vec = _VECTOR_WIDTH if aligned and width % _VECTOR_WIDTH == 0 else 1
    lanes = width // vec
    ww = 1
    while ww < lanes and ww < _WARP:
        ww <<= 1
    return _Launch(
        ww, _WARP // ww, _accumulators(lanes, ww), _chunk_nnz(nnz, sm_count, ww * vec), vec
    )


def _reduce_partials(plan: _Plan, scratch: Any, out: Any, width: int) -> None:
    """Sum every multi-chunk slice's partial rows from ``scratch`` into its row of ``out``."""
    _reduce_kernel()(
        (len(plan.multi_slice),),
        (min(256, -(-width // _WARP) * _WARP),),
        (scratch, plan.multi_slice, plan.multi_first, plan.multi_count, out, np.int32(width)),
    )


def _grid(n_items: int) -> tuple[int]:
    """Blocks for ``n_items`` warps' worth of work (the kernels grid-stride, so the cap is safe)."""
    return (min(_MAX_BLOCKS, max(1, -(-n_items // _WARPS_PER_BLOCK))),)


# -- the device-resident view -------------------------------------------------


def _sorted_within_runs(cp: Any, indices: Any, value_ptr: Any, n_minor: int) -> Any:
    """``indices`` with every value-run ascending, sorting only if one is not.

    Arrays built the normal way already satisfy this, and the kernels gain
    nothing from re-sorting them. A few paths break it silently -- notably
    ``VCSC[perm_rows]`` -- and for a VCSC at width 1 to 2 that costs up to
    ~3x, since the dense operand is indexed by cell id and ascending ids share
    cache lines. The check is one pass over ``indices``; the sort (a key sort
    over ``run_id * n_minor + index``, runs being contiguous) runs only when
    the check fails.
    """
    if len(indices) < 2:
        return indices
    ptr = cp.asarray(value_ptr, dtype=cp.int64)
    descent = indices[1:] < indices[:-1]
    # Ascent is not required across runs: mask each run's first element.
    descent[ptr[1:-1] - 1] = False
    if not bool(descent.any()):
        return indices
    run_id = cp.repeat(cp.arange(len(ptr) - 1, dtype=cp.int64), cp.diff(ptr))
    keys = cp.sort(run_id * n_minor + indices.astype(cp.int64))
    return (keys % n_minor).astype(indices.dtype)


def interleave_gene_stats(gene_scale: Any, col_post_scale: Any) -> Any:
    """``(n, 2)`` ``float32`` array of ``(gene_scale[j], col_post_scale[j])`` pairs.

    The VCSR kernels look both statistics up by the minor index of every nonzero.
    As two arrays that is two 32-byte L2 sectors per nonzero for 8 useful bytes;
    interleaved it is one 8-byte load, which the kernels read as a ``float2``.
    Measured 8-31% faster on ``A @ B`` (RTX 5080 and 4090, 152M nonzeros), with
    bit-identical output. The two separate arrays stay on the view for the
    kernels and properties that use only one of them.
    """
    cp = _require_cupy()
    stats = cp.stack([gene_scale, col_post_scale], axis=1)
    return cp.ascontiguousarray(stats.astype(DEVICE_DTYPE, copy=False))


class CudaNormalizedView:
    """A :class:`~vsparse._norm_common.NormalizedViewBase` resident on a CUDA device.

    Built by :meth:`~vsparse._norm_common.NormalizedViewBase.to_gpu`, not
    directly. Holds the wrapped array's value-compressed structure and the
    recipe's statistics as CuPy arrays, and computes ``self @ B`` / ``B @ self``
    with the kernels in this module. All floating-point state is
    :data:`DEVICE_DTYPE` (``float32``).

    The object pins its device memory for as long as it is alive; drop the
    reference (and, if you need the memory back immediately,
    ``cupy.get_default_memory_pool().free_all_blocks()``) to release it.
    """

    # Tell numpy to defer `ndarray @ CudaNormalizedView` to our __rmatmul__
    # instead of trying to broadcast us, exactly as the host types do.
    __array_ufunc__ = None

    __slots__ = (
        "_format",
        "_plans",
        "col_mean",
        "col_post_scale",
        "gene_scale",
        "gene_stats",
        "indices",
        "major_ptr",
        "recipe",
        "row_scale",
        "shape",
        "sm_count",
        "value_ptr",
        "values",
    )

    def __init__(self, view: NormalizedViewBase) -> None:
        cp = _require_cupy()
        arr = view._arr
        self._format = view._format
        self.shape = view.shape
        self.recipe = view.recipe
        # Of the device the arrays below land on, read once: the launch plan
        # needs it on every call, and asking the driver costs microseconds a
        # kernel that takes a few hundred.
        self.sm_count = _sm_count(cp.cuda.Device().id)
        self._plans: dict[int, _Plan] = {}

        # Structure, narrowed to what the shape and counts need, since device
        # memory is the point of this layout. `indices` holds a row or column
        # number: uint16 when the minor axis is at most 2**16 long, else uint32.
        # The pointers count into `values` (`major_ptr`) and `indices`
        # (`value_ptr`); both share one dtype (one kernel type), sized for the
        # larger count, nnz: int32 unless that exceeds 2**31 - 1.
        n_minor = self.shape[1] if self._format == "csr" else self.shape[0]
        self.indices = _sorted_within_runs(
            cp, cp.asarray(arr.indices, dtype=_index_dtype(n_minor)), arr.value_ptr, n_minor
        )
        ptr_dtype = _pointer_dtype(len(arr.indices))
        self.major_ptr = cp.asarray(arr.major_ptr, dtype=ptr_dtype)
        self.value_ptr = cp.asarray(arr.value_ptr, dtype=ptr_dtype)
        self.values = cp.asarray(arr.values, dtype=DEVICE_DTYPE)

        # Statistics: O(n_rows + n_cols), negligible next to the structure.
        self.row_scale = cp.asarray(view.row_scale, dtype=DEVICE_DTYPE)
        self.gene_scale = cp.asarray(view.gene_scale, dtype=DEVICE_DTYPE)
        self.col_mean = cp.asarray(view.col_mean, dtype=DEVICE_DTYPE)
        self.col_post_scale = cp.asarray(view.col_post_scale, dtype=DEVICE_DTYPE)
        self.gene_stats = interleave_gene_stats(self.gene_scale, self.col_post_scale)

    @classmethod
    def _from_device(
        cls,
        *,
        format: str,
        shape: tuple[int, int],
        recipe: Any,
        major_ptr: Any,
        values: Any,
        value_ptr: Any,
        indices: Any,
        row_scale: Any,
        gene_scale: Any,
        col_mean: Any,
        col_post_scale: Any,
        gene_stats: Any | None = None,
        sm_count: int | None = None,
    ) -> CudaNormalizedView:
        """Build a view directly from device-resident CuPy arrays (no host transfer).

        ``gene_stats`` is the interleaved ``(gene_scale, col_post_scale)`` array the
        kernels read (see :func:`interleave_gene_stats`); built here when omitted. A
        caller making many views over the same statistics should pass it in.
        """
        self = object.__new__(cls)
        self._format = format
        self.shape = (int(shape[0]), int(shape[1]))
        self.recipe = recipe
        self.sm_count = (
            _sm_count(_require_cupy().cuda.Device().id) if sm_count is None else int(sm_count)
        )
        self._plans = {}
        self.major_ptr = major_ptr
        self.values = values
        self.value_ptr = value_ptr
        self.indices = indices
        self.row_scale = row_scale
        self.gene_scale = gene_scale
        self.col_mean = col_mean
        self.col_post_scale = col_post_scale
        self.gene_stats = (
            interleave_gene_stats(gene_scale, col_post_scale) if gene_stats is None else gene_stats
        )
        return self

    # -- introspection --------------------------------------------------------

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(DEVICE_DTYPE)

    @property
    def nnz(self) -> int:
        return int(self.indices.shape[0])

    @property
    def nbytes(self) -> int:
        """Device bytes held, structure plus statistics."""
        return sum(
            int(a.nbytes)
            for a in (
                self.major_ptr,
                self.value_ptr,
                self.indices,
                self.values,
                self.row_scale,
                self.gene_scale,
                self.col_mean,
                self.col_post_scale,
                self.gene_stats,
            )
        )

    @property
    def means(self) -> Any:
        """Per-gene mean-correction vector, ``col_post_scale * col_mean``."""
        return self.col_mean * self.col_post_scale

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"<{type(self).__name__} shape={self.shape} dtype={self.dtype} "
            f"recipe={self.recipe.name!r} nnz={self.nnz}>"
        )

    # -- kernels --------------------------------------------------------------

    def _kernel_args(self, g_code: int) -> tuple[Any, ...]:
        return (
            self.major_ptr,
            self.values,
            self.value_ptr,
            self.indices,
            self.row_scale,
            self.gene_stats,
            np.int32(g_code),
        )

    def _plan(self, chunk_nnz: int) -> _Plan:
        """The chunked work list for a chunk size, built on first use and kept."""
        if chunk_nnz not in self._plans:
            cp = _require_cupy()
            self._plans[chunk_nnz] = _build_plan(cp, self.major_ptr, self.value_ptr, chunk_nnz)
        return self._plans[chunk_nnz]

    def _run(self, name: str, B: Any, out: Any, n_major: int) -> None:
        width = int(B.shape[1])
        aligned = _KERNELS[name][0] is _BODY_ALIGNED
        cfg = _launch_config(self.nnz, width, self.sm_count, aligned=aligned)
        plan = self._plan(cfg.chunk_nnz) if n_major else None
        if plan is None or plan.n_items == n_major:  # no slice was cut: one warp per slice
            self._launch(name, cfg, B, out, n_major, None, out)
            return
        # An aligned kernel stores rather than adds, so the chunks of one slice
        # can't share its output row: each writes a partial row of its own
        # (zero-initialised, so a skipped slice stays zero), summed afterwards
        # in a fixed order, so the aligned direction stays deterministic. A
        # misaligned kernel atomicAdds into `out` whatever the cut, and needs
        # no scratch.
        scratch = out
        if aligned:
            scratch = _require_cupy().zeros((max(1, plan.n_scratch), width), dtype=DEVICE_DTYPE)
        self._launch(name, cfg, B, out, plan.n_items, plan, scratch)
        if aligned and plan.n_scratch:
            _reduce_partials(plan, scratch, out, width)

    def _launch(
        self,
        name: str,
        cfg: _Launch,
        B: Any,
        out: Any,
        n_work: int,
        plan: _Plan | None,
        scratch: Any,
    ) -> None:
        """Run one kernel over ``n_work`` slices (``plan is None``) or work items."""
        kernel = _module(
            cfg.acc, plan is not None, cfg.vec, self.indices.dtype, self.major_ptr.dtype
        ).get_function(name)
        args = (
            *self._kernel_args(self.recipe.g_code),
            B,
            out,
            np.int64(n_work),
            np.int32(B.shape[1]),
            np.int32(cfg.ww),
            np.int32(cfg.groups),
        )
        if plan is not None:
            args += (plan.item_maj, plan.item_ks, plan.item_ke, plan.item_row, scratch)
        kernel(_grid(n_work), (_WARP, _WARPS_PER_BLOCK), args)

    def __matmul__(self, other: Any) -> Any:
        """``self @ other`` for a dense ``other``; returns a float32 CuPy array."""
        cp = _require_cupy()
        n_rows, n_cols = self.shape
        B, squeeze = _prep_dense(cp, other, n_cols)
        out = cp.zeros((n_rows, B.shape[1]), dtype=DEVICE_DTYPE)

        if self._format == "csr":
            self._run("matmul_delta_csr", B, out, n_rows)
        else:
            self._run("matmul_delta_csc", B, out, n_cols)

        out += (-self.means) @ B  # every row's implicit-zero contribution
        return out[:, 0] if squeeze else out

    def __rmatmul__(self, other: Any) -> Any:
        """``other @ self`` for a dense ``other``; returns a float32 CuPy array."""
        cp = _require_cupy()
        n_rows, n_cols = self.shape
        B2, squeeze = _prep_dense_right(cp, other, n_rows)
        # (n_rows, p), so the kernels' inner loop over the width walks one
        # contiguous row -- the same reason the host kernels transpose.
        Bt = cp.ascontiguousarray(B2.T)
        out_t = cp.zeros((n_cols, Bt.shape[1]), dtype=DEVICE_DTYPE)

        if self._format == "csc":
            self._run("rmatmul_delta_csc", Bt, out_t, n_cols)
        else:
            self._run("rmatmul_delta_csr", Bt, out_t, n_rows)

        out = cp.ascontiguousarray(out_t.T)
        out += B2.sum(axis=1)[:, None] * (-self.means)[None, :]
        return out[0, :] if squeeze else out

    # -- reductions & LinearOperator -----------------------------------------

    def sum(self, axis: int | None = None) -> Any:
        """Sum of the normalized matrix along ``axis`` (0=rows, 1=columns), or overall if ``None``."""
        cp = _require_cupy()
        n_rows, n_cols = self.shape
        if axis is None:
            if n_rows == 0 or n_cols == 0:
                return 0.0
            if self._format == "csr":
                return float(cp.sum(self @ cp.ones(n_cols, dtype=DEVICE_DTYPE), dtype=cp.float64))
            return float(cp.sum(cp.ones(n_rows, dtype=DEVICE_DTYPE) @ self, dtype=cp.float64))
        if axis == 0:
            return cp.ones(n_rows, dtype=DEVICE_DTYPE) @ self
        if axis == 1:
            return self @ cp.ones(n_cols, dtype=DEVICE_DTYPE)
        raise ValueError(f"axis must be None, 0, or 1, got {axis!r}")

    def mean(self, axis: int | None = None) -> Any:
        """Mean of the normalized matrix along ``axis`` (0=rows, 1=columns), or overall if ``None``."""
        cp = _require_cupy()
        n_rows, n_cols = self.shape
        if axis is None:
            total = n_rows * n_cols
            return float(self.sum()) / total if total else float("nan")
        if axis not in (0, 1):
            raise ValueError(f"axis must be None, 0, or 1, got {axis!r}")
        denom = n_rows if axis == 0 else n_cols
        out_len = n_cols if axis == 0 else n_rows
        return (
            self.sum(axis=axis) / denom
            if denom
            else cp.full(out_len, float("nan"), dtype=DEVICE_DTYPE)
        )

    def norm_sq(self) -> float:
        """Squared Frobenius norm of the full normalized matrix, computed on GPU in float64."""
        cp = _require_cupy()
        n_rows, n_cols = self.shape
        n_major = n_rows if self._format == "csr" else n_cols
        if n_rows == 0 or n_cols == 0:
            return 0.0
        means = self.means
        out_sq = cp.zeros(n_major, dtype=cp.float64)
        out_cross = cp.zeros(n_major, dtype=cp.float64)
        mod = _norm_sq_module(self.indices.dtype, self.major_ptr.dtype)
        fn = mod.get_function("norm_sq_csr" if self._format == "csr" else "norm_sq_csc")
        fn(
            _grid(n_major),
            (_WARP, _WARPS_PER_BLOCK),
            (
                self.major_ptr,
                self.values,
                self.value_ptr,
                self.indices,
                self.row_scale,
                self.gene_scale,
                self.col_post_scale,
                means,
                np.int32(self.recipe.g_code),
                out_sq,
                out_cross,
                np.int64(n_major),
            ),
        )
        means64 = means.astype(cp.float64)
        offset_sq_sum = float(cp.sum(means64 * means64))
        total_sq = float(cp.sum(out_sq))
        total_cross = float(cp.sum(out_cross))
        return float(total_sq - 2.0 * total_cross + n_rows * offset_sq_sum)

    def slice_norms(self, condition_idxs: Any, n_cond: int) -> Any:
        """Per-condition Frobenius norm of the normalized matrix's rows, computed on GPU."""
        cp = _require_cupy()
        n_rows, n_cols = self.shape
        cond_dev = cp.asarray(condition_idxs, dtype=cp.int32)
        means = self.means
        means64 = means.astype(cp.float64)
        offset_sq_sum = float(cp.sum(means64 * means64))
        counts = cp.bincount(cond_dev, minlength=n_cond).astype(cp.float64)
        if self._format == "csr":
            out_sq = cp.zeros(n_rows, dtype=cp.float64)
            out_cross = cp.zeros(n_rows, dtype=cp.float64)
            mod = _norm_sq_module(self.indices.dtype, self.major_ptr.dtype)
            mod.get_function("norm_sq_csr")(
                _grid(n_rows),
                (_WARP, _WARPS_PER_BLOCK),
                (
                    self.major_ptr,
                    self.values,
                    self.value_ptr,
                    self.indices,
                    self.row_scale,
                    self.gene_scale,
                    self.col_post_scale,
                    means,
                    np.int32(self.recipe.g_code),
                    out_sq,
                    out_cross,
                    np.int64(n_rows),
                ),
            )
            total_sq = cp.bincount(cond_dev, weights=out_sq, minlength=n_cond)
            total_cross = cp.bincount(cond_dev, weights=out_cross, minlength=n_cond)
        else:
            total_sq = cp.zeros(n_cond, dtype=cp.float64)
            total_cross = cp.zeros(n_cond, dtype=cp.float64)
            mod = _norm_sq_module(self.indices.dtype, self.major_ptr.dtype)
            mod.get_function("slice_norms_csc")(
                _grid(n_cols),
                (_WARP, _WARPS_PER_BLOCK),
                (
                    self.major_ptr,
                    self.values,
                    self.value_ptr,
                    self.indices,
                    self.row_scale,
                    self.gene_scale,
                    self.col_post_scale,
                    means,
                    np.int32(self.recipe.g_code),
                    cond_dev,
                    total_sq,
                    total_cross,
                    np.int64(n_cols),
                ),
            )
        sq = total_sq - 2.0 * total_cross + counts * offset_sq_sum
        return cp.sqrt(cp.clip(sq, 0.0, None))

    def as_linear_operator(self) -> Any:
        """Wrap this GPU view in a NumPy-facing :class:`scipy.sparse.linalg.LinearOperator`."""
        cp = _require_cupy()
        from scipy.sparse.linalg import LinearOperator

        op_cls: Any = LinearOperator
        return op_cls(
            shape=self.shape,
            dtype=np.dtype(np.float64),
            matvec=lambda x: cp.asnumpy(self @ x).astype(np.float64, copy=False),
            rmatvec=lambda x: cp.asnumpy(x @ self).astype(np.float64, copy=False),
            matmat=lambda X: cp.asnumpy(self @ X).astype(np.float64, copy=False),
            rmatmat=lambda Y: cp.asnumpy(np.asarray(Y).T @ self).T.astype(np.float64, copy=False),
        )

    # -- the expanded alternative ---------------------------------------------

    def to_cupy_sparse(self, format: str | None = None, *, sort_indices: bool = True) -> Any:
        """The uncentered ``Delta`` term as a CuPy CSR/CSC matrix, one float per nonzero.

        The device-side counterpart of
        :meth:`~vsparse._norm_common.NormalizedViewBase.to_scipy_sparse`, and
        the baseline the kernels are benchmarked against: it hands the product
        to cuSPARSE, at the cost of expanding every value-compressed run and so
        giving up the layout's whole memory advantage. :attr:`means` is left to
        subtract externally, exactly as on the host.

        Parameters
        ----------
        format : {"csr", "csc"}, optional
            Sparse format to build. Defaults to whichever one matches the
            wrapped array's own major axis, which is the one that costs
            nothing to assemble. Worth overriding: cuSPARSE is markedly
            faster with a CSR operand in *both* directions -- measurably so
            for ``dense @ sparse``, where CSC ran ~5x slower in
            ``benchmarks/cases.py`` -- so a caller multiplying repeatedly
            should pay the one-time conversion and pass ``"csr"``.
        sort_indices : bool, default True
            Whether to sort each slice's indices ascending before returning.
            A VCS slice stores its indices grouped by the value they share
            (ascending within each run, but not across runs), so the expanded matrix is *not* canonical
            unless this sorts it -- and cuSPARSE measured ~6x slower on the
            unsorted form. That penalty is why this defaults to ``True``
            where the host's
            :meth:`~vsparse._norm_common.NormalizedViewBase.to_scipy_sparse`,
            whose result usually goes somewhere less picky, returns the
            unsorted order. Pass ``False`` to skip the sort when the result
            is used once, or by something that does not care.
        """
        cp = _require_cupy()
        import cupyx.scipy.sparse as cps

        indptr = self.value_ptr[self.major_ptr]
        raw = cp.repeat(self.values, cp.diff(self.value_ptr))
        indices = self.indices.astype(cp.int32)
        major = cp.repeat(cp.arange(len(indptr) - 1, dtype=cp.int32), cp.diff(indptr))
        if self._format == "csr":
            row, col, ctor = major, indices, cps.csr_matrix
        else:
            row, col, ctor = indices, major, cps.csc_matrix

        gs = self.gene_scale[col]
        scaled = cp.where(gs > 0, raw / self.row_scale[row] / gs, DEVICE_DTYPE(0))
        data = (self.col_post_scale[col] * _g_cupy(cp, scaled, self.recipe.g_code)).astype(
            DEVICE_DTYPE
        )
        out = ctor((data, indices, indptr.astype(cp.int32)), shape=self.shape)
        if format not in (None, "csr", "csc"):
            raise ValueError(f"format must be 'csr', 'csc' or None, got {format!r}")
        if format is not None and format != self._format:
            out = out.tocsr() if format == "csr" else out.tocsc()
        elif sort_indices:
            out.sort_indices()
        return out


def _g_cupy(cp: Any, x: Any, g_code: int) -> Any:
    """Vectorized ``g`` on a CuPy array -- the device twin of ``_g_np``."""
    if g_code == G_LOG1P:
        return cp.log1p(x)
    if g_code == G_LOG1P_1000X:
        return cp.log10(1.0 + 1000.0 * x)
    if g_code == G_SQRT:
        return cp.sqrt(cp.clip(x, 0.0, None))
    return x


def _prep_dense(cp: Any, other: Any, expect_rows: int) -> tuple[Any, bool]:
    """A C-contiguous float32 device ``(expect_rows, k)``, and whether it was 1-D."""
    B = cp.asarray(other, dtype=DEVICE_DTYPE)
    squeeze = B.ndim == 1
    if squeeze:
        B = B.reshape(-1, 1)
    if B.ndim != 2 or B.shape[0] != expect_rows:
        raise ValueError(f"shape mismatch: expected first dimension {expect_rows}, got {B.shape}")
    return cp.ascontiguousarray(B), squeeze


def _prep_dense_right(cp: Any, other: Any, expect_cols: int) -> tuple[Any, bool]:
    """A C-contiguous float32 device ``(p, expect_cols)``, and whether it was 1-D."""
    B = cp.asarray(other, dtype=DEVICE_DTYPE)
    squeeze = B.ndim == 1
    if squeeze:
        B = B.reshape(1, -1)
    if B.ndim != 2 or B.shape[1] != expect_cols:
        raise ValueError(f"shape mismatch: expected last dimension {expect_cols}, got {B.shape}")
    return cp.ascontiguousarray(B), squeeze


def to_gpu(view: NormalizedViewBase) -> CudaNormalizedView:
    """Move ``view``'s structure and statistics onto the current CUDA device.

    Backs :meth:`~vsparse._norm_common.NormalizedViewBase.to_gpu`.

    The statistics are computed on the host, in float64, and narrowed on
    transfer: the ``O(nnz)`` passes that derive them run once, where the matmul
    the device is here for runs many times. Everything on the device is then
    float32, so a product will not agree with the host's float64 one to better
    than roughly ``1e-6`` relative -- and in the misaligned directions
    (``VCSC @ B``, ``B @ VCSR``) the atomic accumulation also makes it
    nondeterministic in the last bits.
    """
    return CudaNormalizedView(view)


# -- GPU norm_sq / slice_norms kernels ---------------------------------------

_NORM_SQ_SRC = r"""
__device__ __forceinline__ float apply_g_norm(const float x, const int g_code) {
    if (g_code == 1) return log1pf(x);
    if (g_code == 2) return log10f(1.0f + 1000.0f * x);
    if (g_code == 3) return x > 0.0f ? sqrtf(x) : 0.0f;
    return x;
}

__device__ __forceinline__ double warp_sum_double(double v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

extern "C" __global__ void norm_sq_csr(
    const ptr_t* __restrict__ major_ptr,
    const float* __restrict__ values,
    const ptr_t* __restrict__ value_ptr,
    const idx_t* __restrict__ indices,
    const float* __restrict__ row_scale,
    const float* __restrict__ gene_scale,
    const float* __restrict__ col_post_scale,
    const float* __restrict__ means,
    const int g_code,
    double* __restrict__ out_sq,
    double* __restrict__ out_cross,
    const long long n_major
) {
    const int lane = threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.y;
    for (long long i = (long long)blockIdx.x * blockDim.y + threadIdx.y; i < n_major; i += stride) {
        const float rs = row_scale[i];
        double sq = 0.0;
        double cross = 0.0;
        const ptr_t u_start = major_ptr[i];
        const ptr_t u_end = major_ptr[i + 1];
        for (ptr_t u = u_start; u < u_end; ++u) {
            const float v = values[u];
            const ptr_t k_start = value_ptr[u];
            const ptr_t k_end = value_ptr[u + 1];
            for (ptr_t k = k_start + lane; k < k_end; k += 32) {
                const unsigned int col = (unsigned int)indices[k];
                const float gs = gene_scale[col];
                if (gs > 0.0f) {
                    const double d = (double)(col_post_scale[col] * apply_g_norm(v / rs / gs, g_code));
                    sq += d * d;
                    cross += d * (double)means[col];
                }
            }
        }
        sq = warp_sum_double(sq);
        cross = warp_sum_double(cross);
        if (lane == 0) {
            out_sq[i] = sq;
            out_cross[i] = cross;
        }
    }
}

extern "C" __global__ void norm_sq_csc(
    const ptr_t* __restrict__ major_ptr,
    const float* __restrict__ values,
    const ptr_t* __restrict__ value_ptr,
    const idx_t* __restrict__ indices,
    const float* __restrict__ row_scale,
    const float* __restrict__ gene_scale,
    const float* __restrict__ col_post_scale,
    const float* __restrict__ means,
    const int g_code,
    double* __restrict__ out_sq,
    double* __restrict__ out_cross,
    const long long n_major
) {
    const int lane = threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.y;
    for (long long j = (long long)blockIdx.x * blockDim.y + threadIdx.y; j < n_major; j += stride) {
        const float gs = gene_scale[j];
        double sq = 0.0;
        double cross = 0.0;
        if (gs > 0.0f) {
            const float s = col_post_scale[j];
            const double mu = (double)means[j];
            const ptr_t u_start = major_ptr[j];
            const ptr_t u_end = major_ptr[j + 1];
            for (ptr_t u = u_start; u < u_end; ++u) {
                const float v = values[u];
                const ptr_t k_start = value_ptr[u];
                const ptr_t k_end = value_ptr[u + 1];
                for (ptr_t k = k_start + lane; k < k_end; k += 32) {
                    const unsigned int row = (unsigned int)indices[k];
                    const double d = (double)(s * apply_g_norm(v / row_scale[row] / gs, g_code));
                    sq += d * d;
                    cross += d * mu;
                }
            }
        }
        sq = warp_sum_double(sq);
        cross = warp_sum_double(cross);
        if (lane == 0) {
            out_sq[j] = sq;
            out_cross[j] = cross;
        }
    }
}

extern "C" __global__ void slice_norms_csc(
    const ptr_t* __restrict__ major_ptr,
    const float* __restrict__ values,
    const ptr_t* __restrict__ value_ptr,
    const idx_t* __restrict__ indices,
    const float* __restrict__ row_scale,
    const float* __restrict__ gene_scale,
    const float* __restrict__ col_post_scale,
    const float* __restrict__ means,
    const int g_code,
    const int* __restrict__ cond_idxs,
    double* __restrict__ cond_sq,
    double* __restrict__ cond_cross,
    const long long n_major
) {
    const int lane = threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.y;
    for (long long j = (long long)blockIdx.x * blockDim.y + threadIdx.y; j < n_major; j += stride) {
        const float gs = gene_scale[j];
        if (gs <= 0.0f) continue;
        const float s = col_post_scale[j];
        const double mu = (double)means[j];
        const ptr_t u_start = major_ptr[j];
        const ptr_t u_end = major_ptr[j + 1];
        for (ptr_t u = u_start; u < u_end; ++u) {
            const float v = values[u];
            const ptr_t k_start = value_ptr[u];
            const ptr_t k_end = value_ptr[u + 1];
            for (ptr_t k = k_start + lane; k < k_end; k += 32) {
                const unsigned int row = (unsigned int)indices[k];
                const int c = cond_idxs[row];
                const double d = (double)(s * apply_g_norm(v / row_scale[row] / gs, g_code));
                atomicAdd(&cond_sq[c], d * d);
                atomicAdd(&cond_cross[c], d * mu);
            }
        }
    }
}
"""

_NORM_SQ_MODULES: dict[tuple[np.dtype, np.dtype], Any] = {}


def _norm_sq_module(idx_dtype: np.dtype, ptr_dtype: np.dtype) -> Any:
    key = (np.dtype(idx_dtype), np.dtype(ptr_dtype))
    mod = _NORM_SQ_MODULES.get(key)
    if mod is None:
        cp = _require_cupy()
        idx_t = "unsigned short" if key[0] == np.uint16 else "unsigned int"
        ptr_t = "int" if key[1] == np.int32 else "long long"
        src = f"typedef {idx_t} idx_t;\ntypedef {ptr_t} ptr_t;\n" + _NORM_SQ_SRC
        mod = cp.RawModule(code=src, options=("--use_fast_math",))
        _NORM_SQ_MODULES[key] = mod
    return mod


# -- GPU sampled_dot (SDDMM) kernels -----------------------------------------

_SAMPLED_DOT_SRC = r"""
extern "C" __global__ void sampled_dot_csr_kernel(
    const ptr_t* __restrict__ indptr,
    const idx_t* __restrict__ indices,
    const val_t* __restrict__ u,
    const val_t* __restrict__ v,
    val_t* __restrict__ out,
    const long long n_major,
    const int k,
    const int major_is_row
) {
    const int lane = threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.y;
    for (long long m = (long long)blockIdx.x * blockDim.y + threadIdx.y; m < n_major; m += stride) {
        const ptr_t start = indptr[m];
        const ptr_t end = indptr[m + 1];
        for (ptr_t p = start + lane; p < end; p += 32) {
            const long long minor = (long long)indices[p];
            const val_t* u_row = major_is_row ? (u + m * k) : (u + minor * k);
            const val_t* v_row = major_is_row ? (v + minor * k) : (v + m * k);
            val_t acc = (val_t)0;
            for (int r = 0; r < k; ++r) {
                acc += u_row[r] * v_row[r];
            }
            out[p] = acc;
        }
    }
}
"""

_SAMPLED_DOT_MODULES: dict[tuple[np.dtype, np.dtype, np.dtype], Any] = {}


def _c_int_type(dt: np.dtype) -> str:
    dt = np.dtype(dt)
    if dt == np.uint16:
        return "unsigned short"
    if dt == np.uint32:
        return "unsigned int"
    if dt == np.int32:
        return "int"
    return "long long"


def _sampled_dot_module(val_dtype: np.dtype, idx_dtype: np.dtype, ptr_dtype: np.dtype) -> Any:
    key = (np.dtype(val_dtype), np.dtype(idx_dtype), np.dtype(ptr_dtype))
    mod = _SAMPLED_DOT_MODULES.get(key)
    if mod is None:
        cp = _require_cupy()
        val_t = "float" if key[0] == np.float32 else "double"
        src = (
            f"typedef {val_t} val_t;\n"
            f"typedef {_c_int_type(key[1])} idx_t;\n"
            f"typedef {_c_int_type(key[2])} ptr_t;\n" + _SAMPLED_DOT_SRC
        )
        mod = cp.RawModule(code=src)
        _SAMPLED_DOT_MODULES[key] = mod
    return mod


def _run_cuda_sampled_dot(
    indptr: np.ndarray,
    indices: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    major_is_row: bool,
) -> np.ndarray:
    cp = _require_cupy()
    nnz = int(indices.shape[0])
    n_major = int(indptr.shape[0]) - 1
    k = int(u.shape[1])
    ptr_dt = _pointer_dtype(nnz)
    indptr_dev = cp.asarray(indptr, dtype=ptr_dt)
    idx_dt = np.dtype(indices.dtype)
    if idx_dt not in (np.uint16, np.uint32, np.int32, np.int64):
        idx_dt = np.dtype(np.int32 if indices.max() < 2**31 else np.int64)
    indices_dev = cp.asarray(indices, dtype=idx_dt)
    u_dev = cp.asarray(u)
    v_dev = cp.asarray(v)
    out_dev = cp.empty(nnz, dtype=u_dev.dtype)
    fn = _sampled_dot_module(u_dev.dtype, indices_dev.dtype, indptr_dev.dtype).get_function(
        "sampled_dot_csr_kernel"
    )
    fn(
        _grid(n_major),
        (_WARP, _WARPS_PER_BLOCK),
        (
            indptr_dev,
            indices_dev,
            u_dev,
            v_dev,
            out_dev,
            np.int64(n_major),
            np.int32(k),
            np.int32(1 if major_is_row else 0),
        ),
    )
    return cp.asnumpy(out_dev)


def cuda_sampled_dot_vcs(arr: Any, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """CUDA SDDMM ``u[i] @ v[j]`` for a :class:`VCSRArray` or :class:`VCSCArray`."""
    indptr = arr.value_ptr[arr.major_ptr]
    return _run_cuda_sampled_dot(indptr, arr.indices, u, v, major_is_row=(arr._format == "csr"))


def cuda_sampled_dot_csr(x_csr: Any, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """CUDA SDDMM ``u[i] @ v[j]`` for a SciPy CSR matrix/array."""
    return _run_cuda_sampled_dot(x_csr.indptr, x_csr.indices, u, v, major_is_row=True)
