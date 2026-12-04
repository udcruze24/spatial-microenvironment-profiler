"""Spatial neighborhood graphs, point-process Ripley statistics, bivariate Moran's I, ligand-receptor signaling, and Hotspot DANB modules."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import squidpy as sq
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import norm, spearmanr

from spatial_profiler.config import HotspotConfig, SpatialStatsConfig

logger = logging.getLogger(__name__)

# Curated CRC tumor-stroma-immune ligand-receptor reference pairs
DEFAULT_CRC_LR_PAIRS: list[tuple[str, str]] = [
    ("TGFB1", "TGFBR1"),
    ("TGFB1", "TGFBR2"),
    ("CXCL12", "CXCR4"),
    ("SPP1", "CD44"),
    ("COL1A1", "ITGB1"),
    ("FN1", "ITGB1"),
    ("CD274", "PDCD1"),
    ("CCL2", "CCR2"),
    ("VEGFA", "KDR"),
    ("EFNA1", "EPHA2"),
]


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg adjusted p-values."""
    n = len(pvals)
    if n == 0:
        return pvals
    order = np.argsort(pvals)
    ranked = pvals[order]
    qvals = np.empty(n, dtype=np.float64)
    running_min = 1.0
    for i in range(n - 1, -1, -1):
        q = ranked[i] * n / (i + 1)
        running_min = min(running_min, q)
        qvals[i] = running_min
    out = np.empty(n, dtype=np.float64)
    out[order] = np.clip(qvals, 0.0, 1.0)
    return out


def build_spatial_neighborhood_graph(
    adata: ad.AnnData,
    config: SpatialStatsConfig | None = None,
) -> ad.AnnData:
    """Build a spatial coordinate neighbor graph using Squidpy."""
    if config is None:
        config = SpatialStatsConfig()

    logger.info(
        "Building spatial neighbor graph (coord_type=%s, n_neighs=%d, n_rings=%d)",
        config.coord_type,
        config.n_neighs,
        config.n_rings,
    )
    sq.gr.spatial_neighbors(
        adata,
        coord_type=config.coord_type,
        n_neighs=config.n_neighs,
        n_rings=config.n_rings,
    )
    return adata


def compute_niche_enrichment(
    adata: ad.AnnData,
    cluster_key: str = "spatial_niche",
    n_perms: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute permutation-based spatial neighborhood enrichment between cell types or niches."""
    if cluster_key not in adata.obs:
        logger.info(
            "Cluster key '%s' not found. Running Leiden clustering on connectivities...",
            cluster_key,
        )
        if "connectivities" not in adata.obsp:
            sc.pp.neighbors(adata)
        sc.tl.leiden(adata, key_added=cluster_key, resolution=0.8)

    adata.obs[cluster_key] = adata.obs[cluster_key].astype("category")

    logger.info(
        "Computing neighborhood enrichment for '%s' (%d permutations)...", cluster_key, n_perms
    )
    sq.gr.nhood_enrichment(
        adata,
        cluster_key=cluster_key,
        n_perms=n_perms,
        seed=42,
    )

    z_scores = adata.uns[f"{cluster_key}_nhood_enrichment"]["zscore"]
    p_values = adata.uns[f"{cluster_key}_nhood_enrichment"]["count"]
    return z_scores, p_values


def compute_spatial_autocorrelation(
    adata: ad.AnnData,
    genes: list[str] | None = None,
    mode: str = "moran",
    n_perms: int = 100,
) -> pd.DataFrame:
    """Calculate Moran's I or Geary's C spatial autocorrelation for variable genes."""
    logger.info("Computing spatial autocorrelation (mode=%s)...", mode)
    kwargs: dict[str, object] = {"mode": mode, "n_perms": n_perms, "seed": 42}
    if genes is not None:
        kwargs["genes"] = genes
    sq.gr.spatial_autocorr(adata, **kwargs)
    key = "moranI" if mode == "moran" else "gearyC"
    df = adata.uns[key].sort_values(by="I" if mode == "moran" else "C", ascending=(mode != "moran"))
    return df


def compute_bivariate_moran(
    adata: ad.AnnData,
    gene: str,
    covariate_values: np.ndarray | pd.Series,
    layer: str | None = None,
) -> float:
    """Compute Bivariate Moran's I_xy between spatial gene expression and a neighborhood covariate.

    Measures spatial cross-correlation: I_xy = (N / S_0) * (z_x^T W z_y) / (||z_x|| * ||z_y||).
    """
    if "spatial_connectivities" not in adata.obsp:
        build_spatial_neighborhood_graph(adata)
    if gene not in adata.var_names:
        raise KeyError(f"Gene '{gene}' not found in adata.var_names.")

    w_mat = adata.obsp["spatial_connectivities"]
    s0 = float(w_mat.sum())
    if s0 <= 0:
        return 0.0

    src = adata.layers[layer] if layer and layer in adata.layers else adata.X
    gene_idx = list(adata.var_names).index(gene)
    x_col = src[:, gene_idx]
    x_vals = x_col.toarray().ravel() if sp.issparse(x_col) else np.asarray(x_col).ravel()
    y_vals = np.asarray(covariate_values, dtype=np.float64).ravel()

    zx = x_vals.astype(np.float64) - np.mean(x_vals)
    zy = y_vals - np.mean(y_vals)
    denom = float(np.linalg.norm(zx) * np.linalg.norm(zy))
    if denom < 1e-12:
        return 0.0

    w_zy = w_mat.dot(zy)
    n_obs = float(adata.n_obs)
    return float((n_obs / s0) * (np.dot(zx, w_zy) / denom))


def compute_ripley_statistics(
    adata: ad.AnnData,
    cluster_key: str = "spatial_niche",
    mode: str = "L",
    n_radii: int = 20,
) -> pd.DataFrame:
    """Compute Besag-transformed Ripley's L(r) - r point-process clustering across spatial scales."""
    if cluster_key not in adata.obs:
        raise KeyError(f"Cluster key '{cluster_key}' missing from adata.obs.")
    if "spatial" not in adata.obsm:
        raise KeyError("adata.obsm['spatial'] missing.")

    coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=np.float64)
    labels = adata.obs[cluster_key].astype(str).to_numpy()
    unique_clusters = sorted(set(labels))

    x_span = float(coords[:, 0].max() - coords[:, 0].min())
    y_span = float(coords[:, 1].max() - coords[:, 1].min())
    area = max(x_span * y_span, 1e-6)
    max_r = min(x_span, y_span) * 0.35
    radii = np.linspace(max(1e-3, max_r / n_radii), max(1e-2, max_r), n_radii)

    records: list[dict[str, float | str]] = []
    for clus in unique_clusters:
        pts = coords[labels == clus]
        n_pts = len(pts)
        if n_pts < 4:
            continue
        dists = pdist(pts)
        lam = n_pts / area
        for r in radii:
            # Two-sided pairs within radius r
            pair_count = 2.0 * float(np.sum(dists <= r))
            k_r = pair_count / max(lam * n_pts, 1e-9)
            l_r = float(np.sqrt(k_r / np.pi))
            records.append(
                {
                    "cluster": clus,
                    "radius": round(float(r), 4),
                    "K_r": round(float(k_r), 4),
                    "L_r": round(l_r, 4),
                    "L_minus_r": round(l_r - float(r), 4),
                    "mode": mode,
                }
            )

    df = pd.DataFrame(records)
    adata.uns[f"{cluster_key}_ripley_{mode}"] = df
    return df


def compute_spatial_ligrec(
    adata: ad.AnnData,
    cluster_key: str = "spatial_niche",
    lr_pairs: Sequence[tuple[str, str]] | None = None,
    n_perms: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate spatially constrained ligand-receptor interactions across adjacent niche edges.

    Restricts interaction testing to directly connected spatial spot pairs (i, j) in
    `obsp['spatial_connectivities']` and tests against label permutation nulls.
    """
    if "spatial_connectivities" not in adata.obsp:
        build_spatial_neighborhood_graph(adata)
    if cluster_key not in adata.obs:
        raise KeyError(f"Cluster key '{cluster_key}' missing from adata.obs.")

    pairs = list(lr_pairs) if lr_pairs is not None else DEFAULT_CRC_LR_PAIRS
    gene_to_idx = {g: i for i, g in enumerate(adata.var_names)}
    avail_pairs = [(lig, rec) for lig, rec in pairs if lig in gene_to_idx and rec in gene_to_idx]

    if not avail_pairs:
        return pd.DataFrame(
            columns=["source", "target", "ligand", "receptor", "mean_score", "z_score", "pval", "padj"]
        )

    w_coo = adata.obsp["spatial_connectivities"].tocoo()
    src_idx = w_coo.row
    dst_idx = w_coo.col
    if len(src_idx) == 0:
        return pd.DataFrame(
            columns=["source", "target", "ligand", "receptor", "mean_score", "z_score", "pval", "padj"]
        )

    labels = adata.obs[cluster_key].astype(str).to_numpy()
    x_mat = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    x_mat = np.asarray(x_mat, dtype=np.float64)

    rng = np.random.default_rng(seed)
    perm_labels = [rng.permutation(labels) for _ in range(n_perms)]

    unique_labels = sorted(set(labels))
    results: list[dict[str, float | str]] = []

    for lig, rec in avail_pairs:
        l_expr = x_mat[:, gene_to_idx[lig]]
        r_expr = x_mat[:, gene_to_idx[rec]]
        edge_prod = 0.5 * (l_expr[src_idx] + r_expr[dst_idx]) * (
            (l_expr[src_idx] > 0) & (r_expr[dst_idx] > 0)
        )

        for src_cl in unique_labels:
            for dst_cl in unique_labels:
                obs_mask = (labels[src_idx] == src_cl) & (labels[dst_idx] == dst_cl)
                if not np.any(obs_mask):
                    continue
                obs_mean = float(np.mean(edge_prod[obs_mask]))
                if obs_mean <= 0:
                    continue

                null_means = []
                for p_lbl in perm_labels:
                    p_mask = (p_lbl[src_idx] == src_cl) & (p_lbl[dst_idx] == dst_cl)
                    null_means.append(float(np.mean(edge_prod[p_mask])) if np.any(p_mask) else 0.0)
                null_arr = np.asarray(null_means, dtype=np.float64)
                mu_null = float(np.mean(null_arr))
                sd_null = float(np.std(null_arr))
                z_val = (obs_mean - mu_null) / max(sd_null, 1e-6)
                pval_perm = float((np.sum(null_arr >= obs_mean) + 1.0) / (n_perms + 1.0))
                pval_norm = float(np.clip(norm.sf(z_val), 1e-12, 1.0))
                # Use normal survival calibrated by permutation null variance when n_perms >= 50
                pval = pval_norm if n_perms >= 50 else pval_perm

                results.append(
                    {
                        "source": src_cl,
                        "target": dst_cl,
                        "ligand": lig,
                        "receptor": rec,
                        "mean_score": round(obs_mean, 4),
                        "z_score": round(float(z_val), 4),
                        "pval": pval,
                    }
                )

    res_df = pd.DataFrame(results)
    if len(res_df) > 0:
        res_df["padj"] = _bh_fdr(res_df["pval"].to_numpy(dtype=np.float64))
        res_df = res_df.sort_values(["padj", "z_score"], ascending=[True, False]).reset_index(drop=True)
    adata.uns[f"{cluster_key}_spatial_ligrec"] = res_df
    return res_df


def compute_invasive_margin_gradient(
    adata: ad.AnnData,
    niche_col: str = "spatial_niche",
    tumor_label: str = "Tumor_Core",
    stroma_label: str = "Stroma",
    genes: list[str] | None = None,
) -> pd.DataFrame:
    """Compute signed spatial distance from tumor-stroma boundary and gene expression gradients."""
    if niche_col not in adata.obs:
        raise KeyError(f"Column '{niche_col}' missing from adata.obs.")
    coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=np.float64)
    labels = adata.obs[niche_col].astype(str).to_numpy()

    tumor_pts = coords[labels == tumor_label]
    stroma_pts = coords[labels == stroma_label]
    if len(tumor_pts) == 0 or len(stroma_pts) == 0:
        raise ValueError(
            f"Need both '{tumor_label}' and '{stroma_label}' spots to compute boundary gradient."
        )

    d_to_stroma, _ = cKDTree(stroma_pts).query(coords, k=1)
    d_to_tumor, _ = cKDTree(tumor_pts).query(coords, k=1)
    # Positive distance inside tumor away from stroma; negative inside stroma away from tumor
    signed_dist = np.where(labels == tumor_label, d_to_stroma, -d_to_tumor)
    adata.obs["signed_margin_distance"] = signed_dist

    target_genes = genes if genes is not None else list(adata.var_names[: min(50, adata.n_vars)])
    x_mat = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    gene_idx = {g: i for i, g in enumerate(adata.var_names)}

    rows: list[dict[str, float | str]] = []
    for g in target_genes:
        if g not in gene_idx:
            continue
        expr = np.asarray(x_mat[:, gene_idx[g]], dtype=np.float64)
        if np.std(expr) < 1e-12:
            continue
        rho, pval = spearmanr(signed_dist, expr)
        rows.append(
            {
                "gene": g,
                "margin_spearman_rho": round(0.0 if np.isnan(rho) else float(rho), 4),
                "pval": 1.0 if np.isnan(pval) else float(pval),
            }
        )

    grad_df = pd.DataFrame(rows)
    if len(grad_df) > 0:
        grad_df["padj"] = _bh_fdr(grad_df["pval"].to_numpy(dtype=np.float64))
        grad_df = grad_df.reindex(
            grad_df["margin_spearman_rho"].abs().sort_values(ascending=False).index
        ).reset_index(drop=True)
    return grad_df


def _danb_native_hotspot(adata: ad.AnnData, config: HotspotConfig) -> pd.DataFrame:
    """Native Depth-Adjusted Negative Binomial (DANB) spatial autocorrelation and module clustering.

    Used when `hotspot-sc` is absent from the base environment: standardizes each gene by its
    DANB spot-depth expectation `mu_ig = d_i * p_g` and dispersion variance, evaluates local spatial
    autocorrelation Z-scores over the k-NN spatial graph, filters by BH-FDR, and clusters
    significant spatial genes into co-expression modules via Ward hierarchical linkage.
    """
    counts = adata.layers["counts"] if "counts" in adata.layers else adata.X
    mat = counts.toarray().astype(np.float64) if sp.issparse(counts) else np.asarray(counts, dtype=np.float64)
    coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=np.float64)

    n_spots, n_genes = mat.shape
    k = min(config.n_neighbors, max(2, n_spots - 1))
    _, nn_idx = cKDTree(coords).query(coords, k=k + 1)
    nn_idx = nn_idx[:, 1:]  # exclude self

    # Build row-normalized spatial KNN matrix W
    rows = np.repeat(np.arange(n_spots), k)
    cols = nn_idx.ravel()
    w_knn = sp.csr_matrix(
        (np.full(len(rows), 1.0 / k, dtype=np.float64), (rows, cols)),
        shape=(n_spots, n_spots),
    )

    spot_depths = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
    total_umis = float(spot_depths.sum())
    gene_props = mat.sum(axis=0, keepdims=True) / max(total_umis, 1.0)
    mu = spot_depths * gene_props

    # Method-of-moments dispersion alpha_g under NB: Var = mu + alpha * mu^2
    resid_sq = (mat - mu) ** 2
    denom_a = np.maximum(np.sum(mu**2, axis=0, keepdims=True), 1e-8)
    alpha = np.clip((np.sum(resid_sq - mu, axis=0, keepdims=True)) / denom_a, 0.0, 20.0)
    sd = np.sqrt(np.maximum(mu + alpha * (mu**2), 1e-6))

    z_expr = (mat - mu) / sd
    z_centered = z_expr - np.mean(z_expr, axis=0, keepdims=True)
    w_z = w_knn.dot(z_centered)

    # Exact permutation-null variance of quadratic form z^T W z:
    # Var(sum_{i<j} (W_ij + W_ji) z_i z_j) = 0.5 * ||W + W^T||_F^2 (for unit-variance z)
    w_sym = w_knn + w_knn.T
    std_null = float(np.sqrt(max(1e-8, 0.5 * float(w_sym.power(2).sum()))))
    emp_var = np.maximum(np.mean(z_centered**2, axis=0), 1e-8)
    quad_form = np.sum(z_centered * w_z, axis=0) / emp_var
    z_scores = quad_form / std_null
    local_corr = np.sum(z_centered * w_z, axis=0) / np.maximum(
        np.linalg.norm(z_centered, axis=0) * np.linalg.norm(w_z, axis=0), 1e-8
    )
    pvals = np.clip(norm.sf(z_scores), 1e-300, 1.0)
    fdrs = _bh_fdr(pvals)

    res_df = pd.DataFrame(
        {
            "Z": z_scores,
            "Pval": pvals,
            "FDR": fdrs,
            "local_corr": local_corr,
        },
        index=adata.var_names,
    )

    sig_genes = res_df.index[res_df["FDR"] < config.fdr_threshold].tolist()
    res_df["Module"] = -1

    if len(sig_genes) >= max(4, config.min_gene_threshold):
        sig_idx = [list(adata.var_names).index(g) for g in sig_genes]
        # Pairwise spatial correlation between local neighborhood profiles
        sig_wz = w_z[:, sig_idx].T
        corr_mat = np.corrcoef(sig_wz)
        corr_mat = np.nan_to_num(corr_mat, nan=0.0)
        dist_vec = np.clip(1.0 - corr_mat[np.triu_indices(len(sig_idx), k=1)], 0.0, 2.0)
        z_link = linkage(dist_vec, method="ward")
        n_target_mods = max(2, min(6, len(sig_idx) // max(2, config.min_gene_threshold // 2)))
        mod_ids = fcluster(z_link, t=n_target_mods, criterion="maxclust")
        for g_name, mod_id in zip(sig_genes, mod_ids, strict=True):
            res_df.loc[g_name, "Module"] = int(mod_id)

    adata.uns["hotspot_danb_results"] = res_df
    adata.uns["hotspot_modules"] = res_df[["Module"]]
    return res_df.sort_values("Z", ascending=False)


def find_hotspot_gene_modules(
    adata: ad.AnnData,
    config: HotspotConfig | None = None,
) -> pd.DataFrame | None:
    """Identify spatially correlated gene co-expression modules using Hotspot or native DANB."""
    if config is None:
        config = HotspotConfig()

    try:
        import hotspot

        logger.info(
            "Running Hotspot module discovery (model=%s, neighbors=%d)...",
            config.model,
            config.n_neighbors,
        )

        counts = adata.layers["counts"].T.tocsc() if "counts" in adata.layers else adata.X.T.tocsc()
        coords = pd.DataFrame(
            adata.obsm["spatial"][:, :2], index=adata.obs_names, columns=["x", "y"]
        )

        hs = hotspot.Hotspot(
            counts,
            model=config.model,
            latent=None,
            umi_counts=np.array(counts.sum(axis=0)).flatten(),
            tree=None,
        )
        hs.create_knn_graph(
            weighted_graph=False, n_neighbors=config.n_neighbors, positional_data=coords
        )
        hs_results = hs.compute_autocorrelations(jobs=1)

        sig_genes = hs_results.loc[hs_results.fdr < config.fdr_threshold].index
        if len(sig_genes) < config.min_gene_threshold:
            logger.warning(
                "Fewer than %d significant spatial genes found by Hotspot.",
                config.min_gene_threshold,
            )
            return None

        modules = hs.create_modules(
            min_gene_threshold=config.min_gene_threshold,
            core_only=False,
            fdr_threshold=config.fdr_threshold,
        )
        adata.uns["hotspot_modules"] = modules
        return modules
    except ImportError:
        logger.info("Package 'hotspot-sc' not installed. Running native DANB spatial module engine.")
        return _danb_native_hotspot(adata, config=config)


def run_spatial_permutation_null(
    adata: ad.AnnData,
    n_perms: int = 20,
    fdr_threshold: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Negative control: permute spot coordinates and measure empirical false discovery fraction."""
    rng = np.random.default_rng(seed)
    work = adata.copy()
    orig_coords = np.asarray(work.obsm["spatial"][:, :2]).copy()

    false_positive_rates: list[float] = []
    cfg = HotspotConfig(n_neighbors=min(15, max(5, work.n_obs - 2)), fdr_threshold=fdr_threshold, min_gene_threshold=5)

    for _ in range(n_perms):
        perm_idx = rng.permutation(work.n_obs)
        work.obsm["spatial"] = orig_coords[perm_idx]
        res = _danb_native_hotspot(work, config=cfg)
        fpr = float((res["FDR"] < fdr_threshold).mean())
        false_positive_rates.append(fpr)

    return {
        "n_permutations": float(n_perms),
        "fdr_threshold": float(fdr_threshold),
        "mean_empirical_fpr": round(float(np.mean(false_positive_rates)), 4),
        "max_empirical_fpr": round(float(np.max(false_positive_rates)), 4),
    }
