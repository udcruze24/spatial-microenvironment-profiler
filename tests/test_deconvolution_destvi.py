"""Unit tests for Python spatial deconvolution (DestVI/NNLS) and compositional concordance."""

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from spatial_profiler.deconvolution_destvi import (
    benchmark_deconvolution_concordance,
    compositional_clr,
    compute_spot_entropy,
    run_destvi_deconvolution,
    run_nnls_reference_deconvolution,
)


def test_compositional_clr_and_entropy():
    weights = pd.DataFrame(
        [[0.8, 0.1, 0.1], [0.33, 0.34, 0.33], [1.0, 0.0, 0.0]],
        columns=["Epi", "CAF", "Immune"],
    )
    clr = compositional_clr(weights)
    assert clr.shape == (3, 3)
    # Sum across CLR coordinates per spot equals 0
    assert np.allclose(clr.sum(axis=1).to_numpy(), 0.0, atol=1e-6)

    ent = compute_spot_entropy(weights)
    assert ent.iloc[2] < ent.iloc[0] < ent.iloc[1]


def test_nnls_deconvolution_recovers_known_mixtures():
    """Construct exact cell-type signatures and verify NNLS recovers ground-truth proportions."""
    rng = np.random.default_rng(123)
    n_genes = 60
    cell_types = ["Epithelial", "Fibroblast", "T_Cell"]
    genes = [f"G_{i:03d}" for i in range(n_genes)]

    # Orthogonal marker blocks
    sigs = np.full((3, n_genes), 1.0, dtype=np.float64)
    sigs[0, :20] = 25.0
    sigs[1, 20:40] = 25.0
    sigs[2, 40:60] = 25.0

    # Single-cell reference
    ref_counts = []
    ref_labels = []
    for k, ct in enumerate(cell_types):
        for _ in range(30):
            ref_counts.append(rng.poisson(sigs[k] * 5.0))
            ref_labels.append(ct)
    ref_adata = ad.AnnData(
        X=sp.csr_matrix(np.asarray(ref_counts, dtype=np.int32)),
        obs=pd.DataFrame({"cell_type": ref_labels}),
        var=pd.DataFrame(index=genes),
    )
    ref_adata.layers["counts"] = ref_adata.X.copy()

    # Spatial spots with known mixture proportions
    true_props = rng.dirichlet([2.0, 2.0, 2.0], size=40)
    sp_counts = np.zeros((40, n_genes), dtype=np.int32)
    for i in range(40):
        expected_profile = true_props[i] @ sigs
        sp_counts[i] = rng.poisson(expected_profile * 20.0)

    sp_adata = ad.AnnData(
        X=sp.csr_matrix(sp_counts),
        var=pd.DataFrame(index=genes),
    )
    sp_adata.layers["counts"] = sp_adata.X.copy()

    est = run_nnls_reference_deconvolution(sp_adata, ref_adata, cell_type_col="cell_type")
    assert est.shape == (40, 3)
    assert np.allclose(est.sum(axis=1).to_numpy(), 1.0, atol=1e-5)

    for k, ct in enumerate(cell_types):
        corr = np.corrcoef(true_props[:, k], est[ct].to_numpy())[0, 1]
        assert corr > 0.90


def test_destvi_wrapper_and_concordance(
    synthetic_visium_adata: ad.AnnData, synthetic_reference_adata: ad.AnnData
):
    sp_adata = synthetic_visium_adata[:30].copy()
    ref_adata = synthetic_reference_adata.copy()

    weights = run_destvi_deconvolution(sp_adata, ref_adata, force_nnls=True)
    assert "destvi_cell_weights" in sp_adata.obsm
    assert "destvi_shannon_entropy" in sp_adata.obs
    assert weights.shape[0] == 30

    # Benchmark concordance between NNLS fallback and Poisson-MLE engine
    run_destvi_deconvolution(sp_adata, ref_adata, force_nnls=False)
    sp_adata.obsm["rctd_cell_weights"] = weights.copy()
    conc = benchmark_deconvolution_concordance(sp_adata)
    assert conc["mean_pearson_r"] > 0.75
    assert conc["n_shared_cell_types"] == len(ref_adata.obs["cell_type"].unique())
