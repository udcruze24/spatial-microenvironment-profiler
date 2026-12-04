"""Unit tests for multiplexed spatial proteomics and Cellular Neighborhood analysis."""

import anndata as ad
import numpy as np
import pandas as pd

from spatial_profiler.config import ProteomicsConfig
from spatial_profiler.proteomics_spatial import (
    align_proteomics_to_transcriptomics_niches,
    arcsinh_transform,
    compensate_spillover,
    run_proteomics_pipeline,
    zscore_clip_markers,
)


def _make_proteomics_adata(n_cells: int = 80) -> ad.AnnData:
    rng = np.random.default_rng(42)
    markers = ["PanCK", "CD3e", "CD8a", "CD68", "aSMA", "CD31"]
    x_raw = rng.gamma(shape=2.0, scale=20.0, size=(n_cells, len(markers))).astype(np.float32)

    coords = np.zeros((n_cells, 2), dtype=np.float32)
    cell_types = []
    for i in range(n_cells):
        if i < 40:
            coords[i] = [rng.uniform(0, 100), rng.uniform(0, 100)]
            cell_types.append("Tumor_Epithelial" if i % 4 != 0 else "T_Cell")
            x_raw[i, 0] += 150.0
        else:
            coords[i] = [rng.uniform(200, 300), rng.uniform(200, 300)]
            cell_types.append("Fibroblast" if i % 3 != 0 else "Macrophage")
            x_raw[i, 4] += 150.0

    adata = ad.AnnData(
        X=x_raw,
        obs=pd.DataFrame({"cell_type": cell_types}, index=[f"PROT_{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=markers),
    )
    adata.obsm["spatial"] = coords
    return adata


def test_arcsinh_and_zscore_clip():
    adata = _make_proteomics_adata(40)
    t_adata = arcsinh_transform(adata, cofactor=5.0)
    assert "raw_intensity" in t_adata.layers
    assert "arcsinh" in t_adata.layers
    assert np.all(t_adata.X >= 0.0)

    z_adata = zscore_clip_markers(t_adata, clip_range=(-3.0, 5.0))
    assert float(z_adata.X.min()) >= -3.0
    assert float(z_adata.X.max()) <= 5.0


def test_spillover_compensation():
    adata = _make_proteomics_adata(20)
    true_x = adata.X.copy()
    spill = np.eye(adata.n_vars, dtype=np.float64)
    spill[0, 1] = 0.25  # Channel 0 bleeds 25% into channel 1
    mixed = true_x @ spill
    mixed_adata = adata.copy()
    mixed_adata.X = mixed

    recovered = compensate_spillover(mixed_adata, spill)
    assert np.allclose(recovered.X, true_x, atol=1e-2)


def test_cellular_neighborhoods_and_alignment():
    prot = run_proteomics_pipeline(
        _make_proteomics_adata(80),
        config=ProteomicsConfig(cn_k_neighbors=8, n_neighborhoods=3),
        cell_type_col="cell_type",
    )
    assert "cellular_neighborhood" in prot.obs
    assert "cn_enrichment_log2fc" in prot.uns

    # Build matching synthetic Visium weights
    shared_types = ["Tumor_Epithelial", "T_Cell", "Fibroblast", "Macrophage"]
    rng = np.random.default_rng(7)
    vis = ad.AnnData(X=np.ones((30, 5), dtype=np.float32))
    vis.obs["spatial_niche"] = ["Niche_A"] * 15 + ["Niche_B"] * 15
    w = np.zeros((30, 4), dtype=np.float64)
    w[:15] = [0.75, 0.15, 0.05, 0.05]
    w[15:] = [0.05, 0.05, 0.70, 0.20]
    w += rng.uniform(0.0, 0.02, size=w.shape)
    w /= w.sum(axis=1, keepdims=True)
    vis.obsm["rctd_cell_weights"] = pd.DataFrame(w, index=vis.obs_names, columns=shared_types)

    aligned = align_proteomics_to_transcriptomics_niches(prot, vis)
    assert len(aligned) > 0
    assert aligned["cosine_similarity"].max() > 0.85
