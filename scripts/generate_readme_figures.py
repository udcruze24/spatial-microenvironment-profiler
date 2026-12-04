#!/usr/bin/env python3
"""Generate empirical publication-grade figures for the spatial-microenvironment-profiler README.

Prefers executing the real 10x Visium HD Human CRC benchmark when `data/input/` files exist,
and falls back cleanly to running the real pipeline on `tests/data/mini_visium_stub/mini_visium.h5ad`
if the large Visium HD raw dataset has not been downloaded locally.
"""

from __future__ import annotations

from pathlib import Path

import scanpy as sc

from scripts.run_visium_hd_crc_benchmark import _render_empirical_figures, run_benchmark
from spatial_profiler.config import HotspotConfig, MorphologyConfig, QCConfig, SpatialStatsConfig
from spatial_profiler.deconvolution_destvi import run_destvi_deconvolution
from spatial_profiler.morphology_cv import (
    ablate_morphology_weights,
    extract_morphology_embeddings,
    fuse_multimodal_graph,
)
from spatial_profiler.qc_preprocess import run_spatial_qc_pipeline
from spatial_profiler.r_bridge import run_r_rctd_deconvolution
from spatial_profiler.spatial_statistics import (
    build_spatial_neighborhood_graph,
    compute_ripley_statistics,
    compute_spatial_autocorrelation,
    find_hotspot_gene_modules,
)


def main() -> None:
    data_dir = Path("data/input")
    h5_real = data_dir / "Visium_HD_Human_Colon_Cancer_feature_slice.h5"
    assets_dir = Path("docs/assets")
    outdir = Path("benchmark_outputs")

    if h5_real.is_file():
        run_benchmark(data_dir=data_dir, outdir=outdir, assets_dir=assets_dir)
        return

    stub_path = Path("tests/data/mini_visium_stub/mini_visium.h5ad")
    if not stub_path.is_file():
        raise FileNotFoundError("Neither real Visium HD data nor mini_visium.h5ad stub found.")

    adata = run_spatial_qc_pipeline(
        stub_path,
        config=QCConfig(min_counts=100, min_genes=30, max_pct_mt=25.0, min_cells=3, n_top_genes=50),
    )
    sc.tl.pca(adata, n_comps=min(20, adata.n_vars - 1))
    he_img = adata.uns["spatial"]["library_stub"]["images"]["hires"]
    extract_morphology_embeddings(
        adata,
        image=he_img,
        config=MorphologyConfig(patch_size=64, backbone="resnet18", pretrained=False, pca_components=8),
        device="cpu",
    )
    adata.obs["crc_lineage"] = ["Epithelial" if i % 2 == 0 else "Stroma" for i in range(adata.n_obs)]
    ablation_df = ablate_morphology_weights(adata, alphas=(0.0, 0.35, 1.0), n_neighbors=8)
    fuse_multimodal_graph(adata, alpha_morphology=0.35, n_neighbors=8)
    sc.tl.leiden(adata, key_added="spatial_niche_label", resolution=0.5, random_state=42)
    ref = adata.copy()
    ref.obs["cell_type"] = ref.obs["crc_lineage"].astype(str)
    run_r_rctd_deconvolution(adata, ref, cell_type_col="cell_type", mock_if_missing_r=True)
    run_destvi_deconvolution(adata, ref, cell_type_col="cell_type", force_nnls=True)
    build_spatial_neighborhood_graph(adata, SpatialStatsConfig(coord_type="generic", n_neighs=6))
    moran_df = compute_spatial_autocorrelation(adata, mode="moran", n_perms=30)
    ripley_df = compute_ripley_statistics(adata, cluster_key="crc_lineage", n_radii=8)
    hs_df = find_hotspot_gene_modules(adata, HotspotConfig(n_neighbors=12, fdr_threshold=0.2, min_gene_threshold=4))
    assets_dir.mkdir(parents=True, exist_ok=True)
    _render_empirical_figures(
        adata, he_img, "spatial", ablation_df, ripley_df, moran_df, hs_df, assets_dir
    )


if __name__ == "__main__":
    main()
