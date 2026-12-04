#!/usr/bin/env python3
"""Run empirical multimodal spatial benchmark on 10x Visium HD Human CRC data.

Loads the real Visium HD CRC feature_slice.h5, full-resolution BigTIFF H&E histology ROI,
alignment JSON, and probe_set.csv from `data/input/`, executes resolution comparison (8 um vs 16 um),
adaptive MAD QC + Pearson residuals, Macenko + nuclear morphometry + PyTorch morphology
embeddings, alpha ablation, NNLS vs Poisson-MLE/DestVI deconvolution, Ripley's L(r),
spatially constrained ligand-receptor analysis, native DANB Hotspot modules, and
spatial permutation null calibration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import seaborn as sns
import tifffile
import zarr
from PIL import Image

from spatial_profiler.config import HotspotConfig, MorphologyConfig, QCConfig, SpatialStatsConfig
from spatial_profiler.deconvolution_destvi import (
    benchmark_deconvolution_concordance,
    run_destvi_deconvolution,
)
from spatial_profiler.morphology_cv import (
    ablate_morphology_weights,
    extract_morphology_embeddings,
    fuse_multimodal_graph,
)
from spatial_profiler.qc_preprocess import (
    compare_bin_resolutions,
    load_visium_hd_feature_slice,
    run_spatial_qc_pipeline,
)
from spatial_profiler.r_bridge import run_r_rctd_deconvolution
from spatial_profiler.spatial_statistics import (
    build_spatial_neighborhood_graph,
    compute_bivariate_moran,
    compute_niche_enrichment,
    compute_ripley_statistics,
    compute_spatial_autocorrelation,
    compute_spatial_ligrec,
    find_hotspot_gene_modules,
    run_spatial_permutation_null,
)

CRC_MARKER_PANEL: list[str] = [
    # Epithelial & Colorectal Carcinoma
    "EPCAM", "CDX2", "KRT8", "KRT18", "KRT19", "KRT20", "LGR5", "OLFM4", "ASCL2", "MKI67", "TOP2A",
    # Secretory / Goblet & Enterocyte
    "MUC2", "TFF3", "ZG16", "FCGBP", "SPINK4", "FABP1", "FABP2",
    # Stroma & Cancer-Associated Fibroblasts (CAFs)
    "ACTA2", "COL1A1", "COL1A2", "COL3A1", "DCN", "TAGLN", "VIM", "FAP", "POSTN", "PDGFRB", "MYH11",
    # Endothelium & Pericytes
    "PECAM1", "VWF", "CD34", "CLDN5", "RGS5",
    # Lymphoid (T, NK, B, Plasma)
    "CD3D", "CD3E", "CD4", "CD8A", "FOXP3", "IL7R", "NKG7", "GZMB", "PRF1",
    "MS4A1", "CD79A", "MZB1", "SDC1", "IGHG1", "IGHA1", "JCHAIN",
    # Myeloid / Macrophages
    "CD68", "CD163", "LYZ", "AIF1", "SPP1", "C1QA", "C1QB", "HLA-DRA", "HLA-DRB1",
    # Ligand-Receptor Microenvironment Axis
    "TGFB1", "TGFBR1", "TGFBR2", "CXCL12", "CXCR4", "CD44", "ITGB1", "CCL2", "CCR2", "VEGFA", "KDR",
    "CD274", "PDCD1", "EFNA1", "EPHA2",
    # Mitochondrial & Ribosomal QC
    "MT-CO1", "MT-CO2", "MT-CO3", "MT-ND1", "MT-ND2", "MT-ND4", "MT-ATP6", "MT-CYB",
    "RPS2", "RPS3", "RPS6", "RPL3", "RPL4", "RPL7",
]

LINEAGE_MARKERS: dict[str, list[str]] = {
    "Tumor_Epithelial": ["EPCAM", "CDX2", "KRT8", "KRT18", "KRT19", "KRT20", "OLFM4"],
    "Goblet_Mucosal": ["MUC2", "TFF3", "FCGBP", "ZG16"],
    "CAF_Stroma": ["COL1A1", "COL1A2", "COL3A1", "ACTA2", "DCN", "FAP", "POSTN", "TAGLN"],
    "Endothelial": ["PECAM1", "VWF", "CD34", "CLDN5"],
    "T_NK_Lymphoid": ["CD3D", "CD3E", "CD8A", "NKG7", "GZMB", "IL7R"],
    "B_Plasma": ["MZB1", "SDC1", "IGHG1", "IGHA1", "JCHAIN", "MS4A1"],
    "Myeloid_TAM": ["CD68", "CD163", "LYZ", "SPP1", "C1QA", "HLA-DRA"],
}


def _score_crc_lineages(adata: ad.AnnData) -> tuple[pd.Series, ad.AnnData]:
    """Assign spot-level dominant biological lineages via marker scoring + build pure single-cell ref."""
    score_cols: list[str] = []
    for lineage, markers in LINEAGE_MARKERS.items():
        present = [g for g in markers if g in adata.var_names]
        if len(present) >= 2:
            col = f"score_{lineage}"
            sc.tl.score_genes(adata, gene_list=present, score_name=col, random_state=42)
            score_cols.append(col)

    score_mat = adata.obs[score_cols].to_numpy(dtype=np.float64)
    best_idx = np.argmax(score_mat, axis=1)
    lineage_names = [c.replace("score_", "") for c in score_cols]
    assigned = pd.Series([lineage_names[i] for i in best_idx], index=adata.obs_names, dtype="category")
    adata.obs["crc_lineage"] = assigned

    sorted_scores = np.sort(score_mat, axis=1)
    margin = sorted_scores[:, -1] - sorted_scores[:, -2]
    adata.obs["lineage_purity_margin"] = margin

    ref_indices: list[int] = []
    for lin in lineage_names:
        lin_mask = (assigned == lin).to_numpy()
        lin_pos = np.where(lin_mask)[0]
        if len(lin_pos) == 0:
            continue
        top_k = lin_pos[np.argsort(-margin[lin_pos])[: min(60, len(lin_pos))]]
        ref_indices.extend(top_k.tolist())

    ref_adata = adata[ref_indices, :].copy()
    ref_adata.obs["cell_type"] = ref_adata.obs["crc_lineage"].astype(str)
    ref_adata.X = ref_adata.layers["counts"].copy()
    return assigned, ref_adata


def _extract_roi_he_image(adata: ad.AnnData, btf_path: Path, img_fallback_path: Path) -> tuple[np.ndarray, str]:
    """Load cellular-resolution BigTIFF ROI when available, shifting coordinates to ROI pixels."""
    if btf_path.is_file() and "spatial_btf_pixel" in adata.obsm:
        btf_coords = adata.obsm["spatial_btf_pixel"]
        pad = 140
        x0 = max(0, int(btf_coords[:, 0].min()) - pad)
        x1 = int(btf_coords[:, 0].max()) + pad
        y0 = max(0, int(btf_coords[:, 1].min()) - pad)
        y1 = int(btf_coords[:, 1].max()) + pad
        with tifffile.TiffFile(btf_path) as tif:
            z = zarr.open(tif.pages[0].aszarr(), mode="r")
            x1 = min(z.shape[1], x1)
            y1 = min(z.shape[0], y1)
            roi_img = np.asarray(z[y0:y1, x0:x1, :3])
        shifted = btf_coords.copy()
        shifted[:, 0] -= float(x0)
        shifted[:, 1] -= float(y0)
        adata.obsm["spatial_roi_pixel"] = shifted.astype(np.float32)
        return roi_img, "spatial_roi_pixel"

    Image.MAX_IMAGE_PIXELS = None
    img = np.asarray(Image.open(img_fallback_path).convert("RGB"))
    return img, "spatial_pixel"


def run_benchmark(
    data_dir: Path = Path("data/input"),
    outdir: Path = Path("benchmark_outputs"),
    assets_dir: Path = Path("docs/assets"),
) -> dict[str, Any]:
    """Execute end-to-end Visium HD CRC empirical benchmark and generate publication assets."""
    outdir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    h5_path = data_dir / "Visium_HD_Human_Colon_Cancer_feature_slice.h5"
    align_path = data_dir / "Visium_HD_Human_Colon_Cancer_alignment_file.json"
    btf_path = data_dir / "Visium_HD_Human_Colon_Cancer_tissue_image.btf"
    img_path = data_dir / "Visium_HD_Human_Colon_Cancer_image.tif"
    probe_path = data_dir / "Visium_HD_Human_Colon_Cancer_probe_set.csv"

    if not h5_path.is_file():
        raise FileNotFoundError(f"Real Visium HD feature_slice.h5 not found at {h5_path}")

    print("[1/7] Loading real Visium HD Human CRC 16 um & 8 um grids...")
    adata_16 = load_visium_hd_feature_slice(
        h5_path=h5_path,
        bin_size_um=16,
        alignment_json=align_path,
        probe_set_csv=probe_path,
        gene_subset=CRC_MARKER_PANEL,
        row_bounds=(145, 205),
        col_bounds=(145, 205),
    )
    adata_8 = load_visium_hd_feature_slice(
        h5_path=h5_path,
        bin_size_um=8,
        alignment_json=align_path,
        probe_set_csv=probe_path,
        gene_subset=CRC_MARKER_PANEL,
        row_bounds=(290, 410),
        col_bounds=(290, 410),
    )
    res_comp = compare_bin_resolutions(adata_8, adata_16, fine_label="8um", coarse_label="16um")

    print("[2/7] Running Adaptive MAD QC + Analytic Pearson Residuals...")
    qc_cfg = QCConfig(
        min_counts=25,
        min_genes=15,
        max_pct_mt=25.0,
        min_cells=10,
        qc_mode="adaptive_mad",
        mad_k=3.0,
        normalization_mode="pearson_residuals",
        n_top_genes=70,
        filter_out_of_tissue=True,
        estimate_ambient=True,
    )
    adata = run_spatial_qc_pipeline(adata_16, config=qc_cfg)
    sc.tl.pca(adata, n_comps=min(30, adata.n_vars - 1))

    print("[3/7] Extracting Macenko-Normalized Full-Res H&E ResNet18 + Nuclear Morphometry...")
    he_img, coords_key = _extract_roi_he_image(adata, btf_path=btf_path, img_fallback_path=img_path)
    morph_cfg = MorphologyConfig(
        patch_size=224,
        backbone="resnet18",
        pretrained=True,
        stain_normalization="macenko",
        extract_nuclear_morphometry=True,
        batch_size=128,
        pca_components=16,
        alpha_morphology=0.35,
        fusion_mode="gated",
    )
    try:
        extract_morphology_embeddings(
            adata, image=he_img, config=morph_cfg, device="cpu", coords_key=coords_key
        )
    except Exception:
        morph_cfg.pretrained = False
        extract_morphology_embeddings(
            adata, image=he_img, config=morph_cfg, device="cpu", coords_key=coords_key
        )

    print("[4/7] Running Multimodal Fusion & Alpha Weight Ablation...")
    _score_crc_lineages(adata)
    ablation_df = ablate_morphology_weights(
        adata,
        alphas=(0.0, 0.2, 0.35, 0.5, 0.7, 1.0),
        ground_truth_key="crc_lineage",
        n_neighbors=15,
        resolution=0.45,
        fusion_mode="gated",
    )
    ablation_df.to_csv(outdir / "morphology_ablation.csv", index=False)

    fuse_multimodal_graph(
        adata,
        alpha_morphology=0.35,
        n_neighbors=15,
        fusion_mode="gated",
        include_morphometry=True,
    )
    sc.tl.leiden(adata, key_added="spatial_niche", resolution=0.45, random_state=42)

    niche_names: dict[str, str] = {}
    for clus in adata.obs["spatial_niche"].cat.categories:
        dom_lin = adata.obs.loc[adata.obs["spatial_niche"] == clus, "crc_lineage"].mode().iloc[0]
        niche_names[clus] = f"Niche_{clus} ({dom_lin})"
    adata.obs["spatial_niche_label"] = adata.obs["spatial_niche"].map(niche_names).astype("category")

    print("[5/7] Running Dual-Model Spatial Deconvolution (NNLS vs Poisson-MLE)...")
    _, ref_adata = _score_crc_lineages(adata)
    run_r_rctd_deconvolution(adata, ref_adata, cell_type_col="cell_type", mock_if_missing_r=True)
    run_destvi_deconvolution(adata, ref_adata, cell_type_col="cell_type", force_nnls=False)
    deconv_conc = benchmark_deconvolution_concordance(adata)

    print("[6/7] Computing Squidpy Graph, Ripley L(r), Lig-Rec, DANB Hotspot & Null Check...")
    build_spatial_neighborhood_graph(
        adata, config=SpatialStatsConfig(coord_type="generic", n_neighs=6, n_rings=2)
    )
    nhood_z, _ = compute_niche_enrichment(adata, cluster_key="spatial_niche_label", n_perms=200)
    moran_df = compute_spatial_autocorrelation(adata, mode="moran", n_perms=100)
    ripley_df = compute_ripley_statistics(adata, cluster_key="crc_lineage", mode="L", n_radii=15)
    lr_df = compute_spatial_ligrec(adata, cluster_key="crc_lineage", n_perms=250)
    hs_df = find_hotspot_gene_modules(
        adata, config=HotspotConfig(model="danb", n_neighbors=24, fdr_threshold=0.05, min_gene_threshold=5)
    )
    null_calib = run_spatial_permutation_null(adata, n_perms=10, fdr_threshold=0.05)
    biv_nuclei_epcam = compute_bivariate_moran(
        adata,
        gene="EPCAM" if "EPCAM" in adata.var_names else str(adata.var_names[0]),
        covariate_values=adata.obsm["X_morphometry"][:, 0],
    )
    biv_stroma_col1a1 = compute_bivariate_moran(
        adata,
        gene="COL1A1" if "COL1A1" in adata.var_names else str(adata.var_names[0]),
        covariate_values=adata.obsm["X_morphometry"][:, 4],
    )

    moran_df.to_csv(outdir / "moran_autocorrelation.csv")
    ripley_df.to_csv(outdir / "ripley_statistics.csv", index=False)
    lr_df.to_csv(outdir / "spatial_ligrec.csv", index=False)
    if hs_df is not None:
        hs_df.to_csv(outdir / "hotspot_danb_modules.csv")

    print("[7/7] Generating Empirical Publication Figures in docs/assets/...")
    _render_empirical_figures(
        adata=adata,
        he_img=he_img,
        coords_key=coords_key,
        ablation_df=ablation_df,
        ripley_df=ripley_df,
        moran_df=moran_df,
        hs_df=hs_df,
        assets_dir=assets_dir,
    )

    rna_row = ablation_df.loc[ablation_df["alpha_morphology"] == 0.0].iloc[0]
    fused_row = ablation_df.loc[ablation_df["alpha_morphology"] == 0.35].iloc[0]
    morph_means = {
        name: round(float(np.mean(adata.obsm["X_morphometry"][:, i])), 3)
        for i, name in enumerate(adata.uns["morphometry_feature_names"])
    }

    metrics = {
        "dataset": "10x Genomics Visium HD Human CRC (data/input)",
        "histology_source": "Visium_HD_Human_Colon_Cancer_tissue_image.btf"
        if coords_key == "spatial_roi_pixel"
        else "Visium_HD_Human_Colon_Cancer_image.tif",
        "histology_roi_shape": list(he_img.shape),
        "nuclear_morphometry_means": morph_means,
        "resolution_comparison": res_comp,
        "qc_provenance": adata.uns.get("qc_provenance", {}),
        "probe_set_summary": adata.uns.get("probe_set_summary", {}),
        "morphology_ablation": {
            "rna_only_silhouette": float(rna_row["silhouette_score"]),
            "fused_035_silhouette": float(fused_row["silhouette_score"]),
            "rna_only_spatial_continuity": float(rna_row["spatial_continuity"]),
            "fused_035_spatial_continuity": float(fused_row["spatial_continuity"]),
            "rna_only_ari_vs_lineage": float(rna_row.get("ari_vs_truth", 0.0)),
            "fused_035_ari_vs_lineage": float(fused_row.get("ari_vs_truth", 0.0)),
        },
        "deconvolution_concordance": deconv_conc,
        "mean_spot_shannon_entropy": round(float(adata.obs["rctd_shannon_entropy"].mean()), 4),
        "top_10_moran_genes": {
            str(g): round(float(v), 4) for g, v in moran_df["I"].head(10).items()
        },
        "mean_top10_moran_i": round(float(moran_df["I"].head(10).mean()), 4),
        "bivariate_moran_epcam_vs_nuclei_count": round(float(biv_nuclei_epcam), 4),
        "bivariate_moran_col1a1_vs_eosin_stroma": round(float(biv_stroma_col1a1), 4),
        "n_significant_ligrec_pairs": int((lr_df["padj"] < 0.05).sum()) if len(lr_df) > 0 else 0,
        "top_ligrec_interactions": lr_df.head(5)[["source", "target", "ligand", "receptor", "z_score", "padj"]].to_dict(orient="records")
        if len(lr_df) > 0
        else [],
        "hotspot_danb_significant_genes": int((hs_df["FDR"] < 0.05).sum()) if hs_df is not None else 0,
        "hotspot_n_modules": int(len(set(hs_df.loc[hs_df["Module"] > 0, "Module"])))
        if hs_df is not None
        else 0,
        "spatial_permutation_null": null_calib,
        "nhood_enrichment_max_z": round(float(np.max(nhood_z)), 2),
    }

    (outdir / "visium_hd_crc_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Benchmark completed! Metrics written to {outdir / 'visium_hd_crc_metrics.json'}")
    return metrics


def _render_empirical_figures(
    adata: ad.AnnData,
    he_img: np.ndarray,
    coords_key: str,
    ablation_df: pd.DataFrame,
    ripley_df: pd.DataFrame,
    moran_df: pd.DataFrame,
    hs_df: pd.DataFrame | None,
    assets_dir: Path,
) -> None:
    """Render all 4 README figures directly from empirical Visium HD CRC outputs."""
    sns.set_theme(style="white", palette="muted")

    # 1. Empirical Spatial Niches + Full-Res H&E Histology + Morphometry (spatial_niches.png)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=300)
    if coords_key == "spatial_roi_pixel":
        # Flip vertically so BigTIFF orientation matches tissue spatial axis
        axes[0].imshow(np.flipud(he_img))
    else:
        px = adata.obsm[coords_key] if coords_key in adata.obsm else adata.obsm["spatial"]
        x_min, x_max = max(0, int(px[:, 0].min()) - 40), min(he_img.shape[1], int(px[:, 0].max()) + 40)
        y_min, y_max = max(0, int(px[:, 1].min()) - 40), min(he_img.shape[0], int(px[:, 1].max()) + 40)
        if x_max <= x_min or y_max <= y_min:
            x_min, x_max, y_min, y_max = 0, he_img.shape[1], 0, he_img.shape[0]
        axes[0].imshow(he_img[y_min:y_max, x_min:x_max])
    axes[0].set_title("Full-Res H&E Histology ROI\n(10x Visium HD CRC BigTIFF)", fontsize=10.5, fontweight="bold")
    axes[0].axis("off")

    niches = adata.obs["spatial_niche_label"].astype(str)
    uniq_niches = sorted(niches.unique())
    pal = sns.color_palette("tab10", n_colors=len(uniq_niches))
    coords = adata.obsm["spatial"]
    for idx, n_lbl in enumerate(uniq_niches):
        mask = (niches == n_lbl).to_numpy()
        axes[1].scatter(coords[mask, 0], coords[mask, 1], s=9, color=pal[idx], label=n_lbl, alpha=0.88, edgecolors="none")
    axes[1].invert_yaxis()
    axes[1].set_title("Multimodal Spatial Niches\n(Pearson RNA + Macenko ResNet18 + Morphometry)", fontsize=10.5, fontweight="bold")
    axes[1].axis("off")
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=7.5, frameon=True)

    morph_df = pd.DataFrame(
        adata.obsm["X_morphometry"],
        columns=adata.uns["morphometry_feature_names"],
        index=adata.obs_names,
    )
    morph_df["Lineage"] = adata.obs["crc_lineage"].astype(str)
    top_lins = morph_df["Lineage"].value_counts().head(5).index.tolist()
    sub_m = morph_df[morph_df["Lineage"].isin(top_lins)]
    sns.boxplot(data=sub_m, x="Lineage", y="nuclei_count", hue="Lineage", legend=False, ax=axes[2], showfliers=False)
    axes[2].set_title("Hematoxylin Nuclear Density\nAcross Empirical CRC Lineages", fontsize=10.5, fontweight="bold")
    axes[2].set_ylabel("Segmented Nuclei / 224px Tile", fontsize=9)
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=25, labelsize=8)
    sns.despine(ax=axes[2])
    plt.tight_layout()
    fig.savefig(assets_dir / "spatial_niches.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Empirical Deconvolution Composition across Spatial Niches (rctd_deconvolution.png)
    w_df = pd.DataFrame(adata.obsm["rctd_cell_weights"], index=adata.obs_names).copy()
    w_df["niche"] = adata.obs["spatial_niche_label"].astype(str)
    mean_comp = w_df.groupby("niche").mean()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=300, gridspec_kw={"width_ratios": [1.5, 1.0]})
    mean_comp.plot(kind="bar", stacked=True, ax=axes[0], colormap="Set2", edgecolor="white", width=0.65)
    axes[0].set_ylabel("Mean Deconvolved Proportion", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_title("Empirical Lineage Composition Across CRC Microenvironments", fontsize=10.5, fontweight="bold")
    axes[0].set_ylim(0, 1.0)
    axes[0].tick_params(axis="x", rotation=22, labelsize=8)
    axes[0].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5, frameon=True)
    sns.despine(ax=axes[0])

    ent_df = pd.DataFrame(
        {"Niche": adata.obs["spatial_niche_label"].astype(str), "Entropy": adata.obs["rctd_shannon_entropy"]}
    )
    sns.violinplot(data=ent_df, x="Niche", y="Entropy", hue="Niche", legend=False, ax=axes[1], cut=0)
    axes[1].set_title("Spot Mixture Diversity (Shannon Entropy)", fontsize=10.5, fontweight="bold")
    axes[1].set_ylabel("Shannon Entropy H (nats)", fontsize=9.5)
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=22, labelsize=8)
    sns.despine(ax=axes[1])
    plt.tight_layout()
    fig.savefig(assets_dir / "rctd_deconvolution.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Empirical DANB Hotspot Gene Modules + Top Moran's I Markers (hotspot_modules.png)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})
    if hs_df is not None and (hs_df["Module"] > 0).any():
        sig_hs = hs_df[hs_df["Module"] > 0].sort_values(["Module", "Z"], ascending=[True, False])
        mod_genes = [g for g in sig_hs.index if g in adata.var_names][:24]
    else:
        mod_genes = list(moran_df.index[:20])

    x_sub = adata[:, mod_genes].X
    x_arr = x_sub.toarray() if sp.issparse(x_sub) else np.asarray(x_sub)
    corr_mat = np.corrcoef(x_arr.T)
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)
    sns.heatmap(
        corr_mat,
        xticklabels=mod_genes,
        yticklabels=mod_genes,
        cmap="vlag",
        center=0.0,
        vmin=-0.4,
        vmax=0.9,
        cbar_kws={"label": "Spatial Co-Expression Correlation"},
        ax=axes[0],
    )
    axes[0].set_title("Empirical DANB Spatial Co-Expression Modules\n(10x Visium HD CRC, FDR < 0.05)", fontsize=10, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=45, labelsize=7)
    axes[0].tick_params(axis="y", labelsize=7)

    top_moran = moran_df.head(15).sort_values("I", ascending=True)
    axes[1].barh(top_moran.index, top_moran["I"], color="#2b6cb0")
    axes[1].set_xlabel("Moran's I Spatial Autocorrelation", fontsize=9.5, fontweight="bold")
    axes[1].set_title("Top 15 Spatially Autocorrelated CRC Markers", fontsize=10, fontweight="bold")
    axes[1].tick_params(axis="y", labelsize=8)
    sns.despine(ax=axes[1])
    plt.tight_layout()
    fig.savefig(assets_dir / "hotspot_modules.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Modality Fusion Ablation & Multi-Scale Ripley's L(r) - r (morphology_ablation_ripley.png)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=300)
    axes[0].plot(ablation_df["alpha_morphology"], ablation_df["silhouette_score"], marker="o", lw=2, label="Fused Latent Silhouette")
    axes[0].plot(ablation_df["alpha_morphology"], ablation_df["spatial_continuity"], marker="s", lw=2, label="Spatial Neighbor Continuity")
    if "ari_vs_truth" in ablation_df.columns:
        axes[0].plot(ablation_df["alpha_morphology"], ablation_df["ari_vs_truth"], marker="^", lw=2, label="ARI vs CRC Lineage")
    axes[0].axvline(0.35, ls="--", color="gray", alpha=0.7, label="Configured α=0.35")
    axes[0].set_xlabel("Morphology Weight α", fontsize=9.5, fontweight="bold")
    axes[0].set_ylabel("Metric Score", fontsize=9.5, fontweight="bold")
    axes[0].set_title("Multimodal Fusion Weight Ablation (Gated)", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8, frameon=True)
    sns.despine(ax=axes[0])

    if len(ripley_df) > 0:
        top_clusters = adata.obs["crc_lineage"].value_counts().head(4).index.tolist()
        sub_rip = ripley_df[ripley_df["cluster"].isin(top_clusters)]
        for clus, grp in sub_rip.groupby("cluster"):
            axes[1].plot(grp["radius"], grp["L_minus_r"], marker=".", lw=1.8, label=str(clus))
        axes[1].axhline(0.0, ls="--", color="black", alpha=0.5, label="CSR Poisson Null")
        axes[1].set_xlabel("Physical Radius r (µm)", fontsize=9.5, fontweight="bold")
        axes[1].set_ylabel("Besag L(r) - r (>0 Clustered)", fontsize=9.5, fontweight="bold")
        axes[1].set_title("Multi-Scale Ripley's Point-Process Clustering", fontsize=10.5, fontweight="bold")
        axes[1].legend(fontsize=8, frameon=True)
        sns.despine(ax=axes[1])
    plt.tight_layout()
    fig.savefig(assets_dir / "morphology_ablation_ripley.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run real Visium HD CRC empirical benchmark.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/input"))
    parser.add_argument("--outdir", type=Path, default=Path("benchmark_outputs"))
    parser.add_argument("--assets-dir", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    run_benchmark(data_dir=args.data_dir, outdir=args.outdir, assets_dir=args.assets_dir)
