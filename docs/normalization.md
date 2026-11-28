# Normalized Views and Recipes

Single-cell normalization (library-size scaling, log/sqrt transforms, and gene-wise
mean-centering) turns a sparse integer count matrix into a **dense** floating-point matrix
when materialized—because subtracting a per-gene mean makes every structural zero nonzero.

`vsparse` avoids materialization by representing a normalized matrix as a **lazy view**
({class}`~vsparse.VCSRArrayNormalized` / {class}`~vsparse.VCSCArrayNormalized`) over the
compressed raw counts:

$$
Y_{ij} = \bigl(g(X_{ij} / r_i / b_j) - c_j\bigr)\, s_j = \Delta_{ij} - \mu_j
$$

where $\Delta$ has the exact same sparsity pattern as $X$ (since every recipe's $g$ satisfies
$g(0) = 0$) and $\mu_j = c_j s_j$ is a length-$n_{\text{genes}}$ rank-1 offset vector exposed
as `nv.means`. All matrix products, sums, means, and Frobenius norms fuse the transform and
the rank-1 correction on the fly in $O(\text{nnz})$ memory.

## Built-in recipes

Pass any recipe name from `vsparse.RECIPES` to `arr.normalized(recipe)`:

| Recipe | Row scale $r_i$ | Gene scale $b_j$ | Transform $g(z)$ | Centered ($c_j$) | Post-scale $s_j$ | Typical use |
|---|---|---|---|---|---|---|
| `"raw"` | $1$ | $1$ | $z$ | No | $1$ | Identity / raw counts |
| `"cp10k_log1p"` | $\text{depth}_i / 10^4$ | $1$ | $\ln(1 + z)$ | No | $1$ | Standard log-CP10k (non-negative) |
| `"scanpy"` | $\text{depth}_i / 10^4$ | $1$ | $\ln(1 + z)$ | Yes | $1 / \sigma_j$ | Scanpy `normalize_total` → `log1p` → `scale` |
| `"pearson"` | $\text{depth}_i / \text{median}(\text{depth})$ | $\text{mean}_j$ | $\sqrt{z}$ | Yes | $1 / \sigma_j$ | Variance-stabilized standardized view |
| `"parafac2"` | $\text{depth}_i / \text{median}(\text{depth})$ | $\text{mean}_j$ | $\log_{10}(1 + 1000\, z)$ | Yes | $1$ | RISE / PARAFAC2 preprocessing |

```python
import vsparse

va = vsparse.load_packed("dataset.ivcsr.h5ad")
nv = va.X.normalized("parafac2")

# Matrix products fuse the recipe and centering on the fly
Y = nv @ B          # (n_cells, k)
Z = B_left @ nv     # (k, n_genes)

# Exact reductions without materializing
total_norm_sq = nv.norm_sq()
per_cond_norms = nv.slice_norms(condition_idxs, n_cond)
col_means = nv.mean(axis=0)
```

## Custom recipes

{class}`~vsparse.Recipe` is a frozen dataclass, so you can derive variants with
`dataclasses.replace`—for example, an uncentered `"parafac2"` view for non-negative models
(NMF) or a mean-centered `"cp10k_log1p"` view for PCA:

```python
import dataclasses
import vsparse

uncentered_pf2 = dataclasses.replace(
    vsparse.RECIPES["parafac2"], center=False, name="parafac2_uncentered"
)
nv_nn = va.X.normalized(uncentered_pf2)

centered_cp10k = dataclasses.replace(
    vsparse.RECIPES["cp10k_log1p"], center=True, name="cp10k_log1p_centered"
)
nv_pca = va.X.normalized(centered_cp10k)
```

## Subsetting with frozen statistics (cross-validation)

`nv.select(rows, cols, recalculate=True)` recomputes normalization statistics on the
selected sub-matrix. For held-out evaluation or bi-cross-validation—where a test slice must
be evaluated under the **training set's** statistics—pass `recalculate=False`:

```python
# Slices row_scale by test_rows and gene statistics by test_cols without recomputing
test_view = nv.select(test_rows, test_cols, recalculate=False)
```

## Moving a view to GPU or materializing `Delta`

- **GPU execution:** `gv = nv.to_gpu()` uploads the value-compressed structure and $O(m + n)$
  statistics to CUDA as a {class}`~vsparse.CudaNormalizedView`, supporting `gv @ B`,
  `B @ gv`, `gv.norm_sq()`, `gv.slice_norms(...)`, `gv.sum(...)`, `gv.mean(...)`, and
  `gv.as_linear_operator()`.
- **Sparse `Delta` escape hatch:** `delta = nv.to_scipy_sparse(dtype=np.float32)` returns
  the uncentered sparse $\Delta$ term directly in `float32` with `int32` indices/pointers
  (when `nnz < 2**31`), leaving `nv.means` to subtract externally (`Y = delta - 1 @ means.T`).
