"""Unit tests for spatial neighborhood graphs, niche enrichment, and spatial statistics."""

import anndata as ad
import numpy as np

from spatial_profiler.config import SpatialStatsConfig
from spatial_profiler.spatial_statistics import (
    build_spatial_neighborhood_graph,
    compute_niche_enrichment,
    compute_spatial_autocorrelation,
)


def test_build_spatial_neighborhood_graph(synthetic_visium_adata: ad.AnnData):
    """Verify construction of Visium hexagonal spatial graph."""
    adata = synthetic_visium_adata[:50].copy()
    config = SpatialStatsConfig(coord_type="generic", n_neighs=4)

    adata = build_spatial_neighborhood_graph(adata, config=config)
    assert "spatial_connectivities" in adata.obsp
    assert "spatial_distances" in adata.obsp


def test_niche_enrichment(synthetic_visium_adata: ad.AnnData):
    """Verify Monte Carlo neighborhood enrichment calculation."""
    adata = synthetic_visium_adata[:50].copy()
    build_spatial_neighborhood_graph(
        adata, config=SpatialStatsConfig(coord_type="generic", n_neighs=4)
    )

    # Add mock spatial niches
    np.random.seed(42)
    adata.obs["spatial_niche"] = np.random.choice(
        ["Tumor_Core", "Stroma", "Immune_Infiltrate"], size=adata.n_obs
    )

    z_scores, counts = compute_niche_enrichment(adata, cluster_key="spatial_niche", n_perms=50)

    assert z_scores.shape == (3, 3)
    assert counts.shape == (3, 3)
    assert not np.isnan(z_scores).all()


def test_spatial_autocorrelation(synthetic_visium_adata: ad.AnnData):
    """Verify Moran's I spatial autocorrelation ranking."""
    adata = synthetic_visium_adata[:40].copy()
    build_spatial_neighborhood_graph(
        adata, config=SpatialStatsConfig(coord_type="generic", n_neighs=4)
    )

    moran_df = compute_spatial_autocorrelation(adata, mode="moran", n_perms=20)
    assert "I" in moran_df.columns
    assert len(moran_df) == adata.n_vars


def test_ripley_bivariate_ligrec_hotspot_and_null(synthetic_visium_adata: ad.AnnData):
    """Verify Ripley's L(r), bivariate Moran's I, spatial ligrec, native DANB Hotspot, and null control."""
    from spatial_profiler.config import HotspotConfig
    from spatial_profiler.spatial_statistics import (
        compute_bivariate_moran,
        compute_invasive_margin_gradient,
        compute_ripley_statistics,
        compute_spatial_ligrec,
        find_hotspot_gene_modules,
        run_spatial_permutation_null,
    )

    adata = synthetic_visium_adata[30:110].copy()
    build_spatial_neighborhood_graph(adata, config=SpatialStatsConfig(coord_type="generic", n_neighs=6))

    # Assign spatially structured Tumor_Core vs Stroma regions along x-coordinate
    x_coord = adata.obsm["spatial"][:, 0]
    adata.obs["spatial_niche"] = np.where(x_coord < np.median(x_coord), "Tumor_Core", "Stroma")

    ripley_df = compute_ripley_statistics(adata, cluster_key="spatial_niche", n_radii=6)
    assert len(ripley_df) > 0
    assert "L_minus_r" in ripley_df.columns

    biv_i = compute_bivariate_moran(adata, gene=str(adata.var_names[15]), covariate_values=x_coord)
    assert isinstance(biv_i, float)

    lr_df = compute_spatial_ligrec(
        adata,
        cluster_key="spatial_niche",
        lr_pairs=[(str(adata.var_names[15]), str(adata.var_names[16]))],
        n_perms=20,
    )
    assert len(lr_df) > 0
    assert "padj" in lr_df.columns

    grad_df = compute_invasive_margin_gradient(
        adata,
        niche_col="spatial_niche",
        tumor_label="Tumor_Core",
        stroma_label="Stroma",
        genes=list(adata.var_names[15:25]),
    )
    assert len(grad_df) > 0
    assert "margin_spearman_rho" in grad_df.columns

    hs_df = find_hotspot_gene_modules(
        adata, config=HotspotConfig(n_neighbors=10, fdr_threshold=0.25, min_gene_threshold=3)
    )
    assert hs_df is not None
    assert "Module" in hs_df.columns

    null_res = run_spatial_permutation_null(adata, n_perms=5, fdr_threshold=0.05)
    assert null_res["mean_empirical_fpr"] <= 0.15
