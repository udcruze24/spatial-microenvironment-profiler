"""Python spatial cell-type deconvolution (CondSCVI/DestVI + NNLS reference deconvolution) and compositional concordance."""

from __future__ import annotations

import logging
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import nnls
from scipy.stats import pearsonr, spearmanr

logger = logging.getLogger(__name__)


def compositional_clr(weights_df: pd.DataFrame, delta: float = 1e-4) -> pd.DataFrame:
    """Compute Aitchison Centered Log-Ratio (CLR) coordinates on simplex deconvolution weights."""
    arr = np.asarray(weights_df.to_numpy(dtype=np.float64))
    arr = np.clip(arr, 0.0, None) + float(delta)
    arr = arr / np.sum(arr, axis=1, keepdims=True)
    log_arr = np.log(arr)
    clr = log_arr - np.mean(log_arr, axis=1, keepdims=True)
    return pd.DataFrame(clr, index=weights_df.index, columns=weights_df.columns)


def compute_spot_entropy(weights_df: pd.DataFrame, eps: float = 1e-9) -> pd.Series:
    """Compute spot-level Shannon cell-type mixture entropy H_i = -sum_k w_ik log(w_ik)."""
    arr = np.clip(weights_df.to_numpy(dtype=np.float64), 0.0, None)
    row_sums = np.sum(arr, axis=1, keepdims=True)
    probs = arr / np.where(row_sums > eps, row_sums, 1.0)
    mask = probs > eps
    entropy = np.zeros(probs.shape[0], dtype=np.float64)
    for i in range(probs.shape[0]):
        p_i = probs[i, mask[i]]
        entropy[i] = -np.sum(p_i * np.log(p_i))
    return pd.Series(entropy, index=weights_df.index, name="deconv_shannon_entropy")


def _extract_raw_matrix(adata: ad.AnnData, layer: str = "counts") -> np.ndarray:
    mat = adata.layers[layer] if layer in adata.layers else adata.X
    if sp.issparse(mat):
        return mat.toarray().astype(np.float64)
    return np.asarray(mat, dtype=np.float64)


def run_nnls_reference_deconvolution(
    spatial_adata: ad.AnnData,
    ref_adata: ad.AnnData,
    cell_type_col: str = "cell_type",
    layer: str = "counts",
) -> pd.DataFrame:
    """Reference-guided Non-Negative Least Squares (NNLS) simplex deconvolution.

    Estimates spot-level cell-type proportions by fitting normalized spot profiles onto
    single-cell reference lineage signature profiles over shared genes, normalizing weights
    to lie strictly on the unit simplex.
    """
    if cell_type_col not in ref_adata.obs:
        raise KeyError(f"cell_type_col '{cell_type_col}' not found in ref_adata.obs")

    shared_genes = [g for g in spatial_adata.var_names if g in ref_adata.var_names]
    if len(shared_genes) < 10:
        raise ValueError(
            f"Insufficient shared genes ({len(shared_genes)}) between spatial and reference AnnData."
        )

    sp_sub = spatial_adata[:, shared_genes]
    ref_sub = ref_adata[:, shared_genes]

    sp_x = _extract_raw_matrix(sp_sub, layer=layer)
    ref_x = _extract_raw_matrix(ref_sub, layer=layer)

    # Normalize per spot / per cell to relative gene expression proportions
    sp_norm = sp_x / np.maximum(sp_x.sum(axis=1, keepdims=True), 1.0)
    ref_norm = ref_x / np.maximum(ref_x.sum(axis=1, keepdims=True), 1.0)

    cell_types = sorted(ref_sub.obs[cell_type_col].astype(str).unique())
    ref_labels = ref_sub.obs[cell_type_col].astype(str).to_numpy()

    # Signature matrix S (n_shared_genes x n_cell_types)
    sig_mat = np.zeros((len(shared_genes), len(cell_types)), dtype=np.float64)
    for k, ct in enumerate(cell_types):
        ct_mask = ref_labels == ct
        sig_mat[:, k] = ref_norm[ct_mask].mean(axis=0)

    # Weight informative marker genes inversely by baseline noise + sqrt dispersion
    gene_std = np.std(sig_mat, axis=1) + 1e-6
    weights_g = np.sqrt(gene_std / np.max(gene_std))
    a_weighted = sig_mat * weights_g[:, None]

    raw_w = np.zeros((spatial_adata.n_obs, len(cell_types)), dtype=np.float64)
    for i in range(spatial_adata.n_obs):
        b_weighted = sp_norm[i] * weights_g
        sol, _ = nnls(a_weighted, b_weighted)
        total = float(np.sum(sol))
        if total > 1e-12:
            raw_w[i] = sol / total
        else:
            raw_w[i] = 1.0 / len(cell_types)

    weights_df = pd.DataFrame(raw_w, index=spatial_adata.obs_names, columns=cell_types)
    return weights_df


def run_poisson_mle_deconvolution(
    spatial_adata: ad.AnnData,
    ref_adata: ad.AnnData,
    cell_type_col: str = "cell_type",
    layer: str = "counts",
    n_iter: int = 80,
) -> pd.DataFrame:
    """Estimate spot cell-type proportions by minimizing Poisson KL deviance on raw counts.

    Solves `min_{w >= 0} D_KL(y_i || d_i * S w_i)` via multiplicative Lee-Seung updates
    on integer counts and normalizes spot weights to the simplex.
    """
    if cell_type_col not in ref_adata.obs:
        raise KeyError(f"cell_type_col '{cell_type_col}' not found in ref_adata.obs")

    shared_genes = [g for g in spatial_adata.var_names if g in ref_adata.var_names]
    if len(shared_genes) < 10:
        raise ValueError(
            f"Insufficient shared genes ({len(shared_genes)}) between spatial and reference AnnData."
        )

    sp_x = _extract_raw_matrix(spatial_adata[:, shared_genes], layer=layer)
    ref_x = _extract_raw_matrix(ref_adata[:, shared_genes], layer=layer)
    ref_norm = ref_x / np.maximum(ref_x.sum(axis=1, keepdims=True), 1.0)

    cell_types = sorted(ref_adata.obs[cell_type_col].astype(str).unique())
    ref_labels = ref_adata.obs[cell_type_col].astype(str).to_numpy()

    # Signature matrix S (n_cell_types x n_shared_genes), floor > 0 for log/division safety
    sig = np.zeros((len(cell_types), len(shared_genes)), dtype=np.float64)
    for k, ct in enumerate(cell_types):
        sig[k] = ref_norm[ref_labels == ct].mean(axis=0) + 1e-6
    sig /= np.sum(sig, axis=1, keepdims=True)

    # Multiplicative Poisson MLE updates: W <- W * ((Y / (W @ S)) @ S^T) / rowsum(S)
    w = np.full((sp_x.shape[0], len(cell_types)), 1.0 / len(cell_types), dtype=np.float64)
    s_t = sig.T
    for _ in range(n_iter):
        v_hat = np.maximum(w @ sig, 1e-12)
        ratio = sp_x / v_hat
        w *= ratio @ s_t
        w = np.maximum(w, 1e-12)

    w /= np.sum(w, axis=1, keepdims=True)
    return pd.DataFrame(w, index=spatial_adata.obs_names, columns=cell_types)


def run_destvi_deconvolution(
    spatial_adata: ad.AnnData,
    ref_adata: ad.AnnData,
    cell_type_col: str = "cell_type",
    condscvi_epochs: int = 100,
    destvi_epochs: int = 500,
    layer: str = "counts",
    force_nnls: bool = False,
) -> pd.DataFrame:
    """Run Python spatial deconvolution via `scvi-tools` (`CondSCVI` + `DestVI`) or NNLS engine.

    Stores normalized cell-type proportions in `spatial_adata.obsm['destvi_cell_weights']`
    and Shannon mixture entropy in `spatial_adata.obs['destvi_shannon_entropy']`.
    """
    if cell_type_col not in ref_adata.obs:
        raise KeyError(f"cell_type_col '{cell_type_col}' not found in ref_adata.obs")

    used_method = "poisson_mle_simplex"
    weights_df: pd.DataFrame | None = None

    if not force_nnls:
        try:
            import scvi

            shared_genes = [g for g in spatial_adata.var_names if g in ref_adata.var_names]
            sp_work = spatial_adata[:, shared_genes].copy()
            ref_work = ref_adata[:, shared_genes].copy()
            if layer not in ref_work.layers:
                ref_work.layers[layer] = ref_work.X.copy()
            if layer not in sp_work.layers:
                sp_work.layers[layer] = sp_work.X.copy()

            scvi.model.CondSCVI.setup_anndata(ref_work, layer=layer, labels_key=cell_type_col)
            sc_model = scvi.model.CondSCVI(ref_work, weight_obs=False)
            sc_model.train(max_epochs=condscvi_epochs, enable_progress_bar=False)

            scvi.model.DestVI.setup_anndata(sp_work, layer=layer)
            st_model = scvi.model.DestVI.from_rna_model(sp_work, sc_model)
            st_model.train(max_epochs=destvi_epochs, enable_progress_bar=False)

            weights_df = st_model.get_proportions()
            weights_df.index = spatial_adata.obs_names
            used_method = "scvi_destvi"
            logger.info("Executed full CondSCVI + DestVI variational deconvolution.")
        except Exception as exc:
            logger.info(
                "DestVI via scvi-tools unavailable (%s). Running Poisson MLE simplex engine.", exc
            )

    if weights_df is None:
        if force_nnls:
            used_method = "nnls_simplex"
            weights_df = run_nnls_reference_deconvolution(
                spatial_adata, ref_adata, cell_type_col=cell_type_col, layer=layer
            )
        else:
            weights_df = run_poisson_mle_deconvolution(
                spatial_adata, ref_adata, cell_type_col=cell_type_col, layer=layer
            )

    spatial_adata.obsm["destvi_cell_weights"] = weights_df
    spatial_adata.obs["destvi_dominant_cell_type"] = weights_df.idxmax(axis=1).astype("category")
    spatial_adata.obs["destvi_shannon_entropy"] = compute_spot_entropy(weights_df)
    spatial_adata.uns["destvi_provenance"] = {
        "backend": used_method,
        "n_spots": int(spatial_adata.n_obs),
        "n_cell_types": int(weights_df.shape[1]),
        "cell_types": list(weights_df.columns),
    }
    return weights_df


def benchmark_deconvolution_concordance(
    adata: ad.AnnData,
    key_a: str = "rctd_cell_weights",
    key_b: str = "destvi_cell_weights",
) -> dict[str, Any]:
    """Quantify cross-method deconvolution agreement using Euclidean and compositional Aitchison metrics."""
    if key_a not in adata.obsm or key_b not in adata.obsm:
        raise KeyError(f"Both '{key_a}' and '{key_b}' must exist in adata.obsm.")

    df_a = pd.DataFrame(adata.obsm[key_a], index=adata.obs_names).copy()
    df_b = pd.DataFrame(adata.obsm[key_b], index=adata.obs_names).copy()
    shared_cols = sorted(set(df_a.columns).intersection(df_b.columns))
    if not shared_cols:
        raise ValueError("No overlapping cell-type columns between deconvolution results.")

    df_a = df_a[shared_cols]
    df_b = df_b[shared_cols]

    per_type: dict[str, dict[str, float]] = {}
    pearson_vals: list[float] = []
    spearman_vals: list[float] = []

    for col in shared_cols:
        a = df_a[col].to_numpy(dtype=np.float64)
        b = df_b[col].to_numpy(dtype=np.float64)
        if np.std(a) < 1e-12 or np.std(b) < 1e-12:
            r_val, rho_val = 0.0, 0.0
        else:
            r_val = float(pearsonr(a, b)[0])
            rho_val = float(spearmanr(a, b)[0])
        per_type[col] = {
            "pearson_r": round(0.0 if np.isnan(r_val) else r_val, 4),
            "spearman_rho": round(0.0 if np.isnan(rho_val) else rho_val, 4),
        }
        pearson_vals.append(per_type[col]["pearson_r"])
        spearman_vals.append(per_type[col]["spearman_rho"])

    # Simplex Jensen-Shannon divergence & Aitchison CLR distance per spot
    a_norm = np.clip(df_a.to_numpy(dtype=np.float64), 1e-8, None)
    b_norm = np.clip(df_b.to_numpy(dtype=np.float64), 1e-8, None)
    a_norm /= a_norm.sum(axis=1, keepdims=True)
    b_norm /= b_norm.sum(axis=1, keepdims=True)

    m_norm = 0.5 * (a_norm + b_norm)
    kl_a = np.sum(a_norm * np.log(a_norm / m_norm), axis=1)
    kl_b = np.sum(b_norm * np.log(b_norm / m_norm), axis=1)
    js_vals = np.sqrt(np.clip(0.5 * (kl_a + kl_b), 0.0, None))
    clr_a = compositional_clr(df_a).to_numpy(dtype=np.float64)
    clr_b = compositional_clr(df_b).to_numpy(dtype=np.float64)
    aitchison_dists = np.linalg.norm(clr_a - clr_b, axis=1)

    return {
        "n_shared_cell_types": len(shared_cols),
        "mean_pearson_r": round(float(np.mean(pearson_vals)), 4),
        "mean_spearman_rho": round(float(np.mean(spearman_vals)), 4),
        "mean_js_distance": round(float(np.mean(js_vals)), 4),
        "mean_aitchison_distance": round(float(np.mean(aitchison_dists)), 4),
        "per_cell_type": per_type,
    }
