"""Multiplexed spatial proteomics (CODEX / PhenoCycler / MIBI) preprocessing and Cellular Neighborhoods."""

from __future__ import annotations

import logging
from collections.abc import Mapping

import anndata as ad
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.stats import pearsonr
from sklearn.cluster import KMeans

from spatial_profiler.config import ProteomicsConfig

logger = logging.getLogger(__name__)


def arcsinh_transform(
    adata: ad.AnnData,
    cofactor: float = 5.0,
    preserve_layer: str = "raw_intensity",
) -> ad.AnnData:
    """Apply hyperbolic arcsine variance-stabilizing transformation `arcsinh(x / cofactor)`."""
    if cofactor <= 0:
        raise ValueError(f"cofactor must be positive, got {cofactor}")

    work = adata.copy()
    raw = work.X.toarray() if hasattr(work.X, "toarray") else np.asarray(work.X)
    raw = np.asarray(raw, dtype=np.float32)

    if preserve_layer not in work.layers:
        work.layers[preserve_layer] = raw.copy()

    work.X = np.arcsinh(np.clip(raw, 0.0, None) / float(cofactor)).astype(np.float32)
    work.layers["arcsinh"] = work.X.copy()
    work.uns["proteomics_cofactor"] = float(cofactor)
    return work


def compensate_spillover(
    adata: ad.AnnData,
    spillover_matrix: np.ndarray | pd.DataFrame,
) -> ad.AnnData:
    """Apply non-negative least-squares spillover compensation across antibody channels.

    Solves `min_{x >= 0} || S^T x - y_i ||_2` per segmented cell so spectral bleed-through
    between adjacent fluorophores or isotope mass tags is removed cleanly.
    """
    work = adata.copy()
    y_mat = work.X.toarray() if hasattr(work.X, "toarray") else np.asarray(work.X)
    y_mat = np.asarray(y_mat, dtype=np.float64)

    if isinstance(spillover_matrix, pd.DataFrame):
        s_mat = spillover_matrix.loc[work.var_names, work.var_names].to_numpy(dtype=np.float64)
    else:
        s_mat = np.asarray(spillover_matrix, dtype=np.float64)

    if s_mat.shape != (work.n_vars, work.n_vars):
        raise ValueError(
            f"Spillover matrix shape {s_mat.shape} does not match n_vars ({work.n_vars})."
        )

    s_t = s_mat.T
    compensated = np.zeros_like(y_mat)
    for i in range(y_mat.shape[0]):
        sol, _ = nnls(s_t, y_mat[i])
        compensated[i] = sol

    work.X = compensated.astype(np.float32)
    work.layers["spillover_compensated"] = work.X.copy()
    return work


def zscore_clip_markers(
    adata: ad.AnnData,
    clip_range: tuple[float, float] = (-3.0, 5.0),
) -> ad.AnnData:
    """Standardize antibody markers per panel and clip extreme staining outliers."""
    work = adata.copy()
    mat = work.X.toarray() if hasattr(work.X, "toarray") else np.asarray(work.X, dtype=np.float64)
    mean = np.mean(mat, axis=0, keepdims=True)
    std = np.std(mat, axis=0, keepdims=True)
    z = (mat - mean) / np.where(std > 1e-6, std, 1.0)
    z_clipped = np.clip(z, clip_range[0], clip_range[1]).astype(np.float32)
    work.X = z_clipped
    work.layers["zscore_clipped"] = z_clipped
    return work


def compute_cellular_neighborhoods(
    adata: ad.AnnData,
    cell_type_col: str = "cell_type",
    k_neighbors: int = 10,
    n_neighborhoods: int = 6,
    seed: int = 42,
    key_added: str = "cellular_neighborhood",
) -> pd.DataFrame:
    """Identify Spatial Cellular Neighborhoods (CNs) via local k-NN phenotype window clustering.

    Implements the Schürch et al. (Cell 2020) neighborhood composition profiling paradigm:
    each cell's k nearest spatial neighbors define a cell-type composition vector that is
    clustered via K-Means into distinct tissue microenvironmental neighborhoods.
    """
    if "spatial" not in adata.obsm:
        raise KeyError("adata.obsm['spatial'] is required for Cellular Neighborhood analysis.")
    if cell_type_col not in adata.obs.columns:
        raise KeyError(f"Column '{cell_type_col}' not found in adata.obs.")

    coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=np.float64)
    cell_types = adata.obs[cell_type_col].astype(str)
    unique_types = sorted(cell_types.unique())
    type_to_idx = {ct: idx for idx, ct in enumerate(unique_types)}
    ct_indices = np.array([type_to_idx[ct] for ct in cell_types], dtype=np.int32)

    eff_k = min(k_neighbors, max(2, adata.n_obs))
    tree = cKDTree(coords)
    _, nn_idx = tree.query(coords, k=eff_k)
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]

    # Window composition frequencies (n_cells x n_cell_types)
    comp = np.zeros((adata.n_obs, len(unique_types)), dtype=np.float32)
    for j in range(eff_k):
        nbr_types = ct_indices[nn_idx[:, j]]
        comp[np.arange(adata.n_obs), nbr_types] += 1.0
    comp /= float(eff_k)

    comp_df = pd.DataFrame(comp, index=adata.obs_names, columns=unique_types)
    adata.obsm["cn_window_composition"] = comp_df

    eff_n_cn = min(n_neighborhoods, max(2, adata.n_obs))
    kmeans = KMeans(n_clusters=eff_n_cn, n_init=10, random_state=seed)
    cn_ids = kmeans.fit_predict(comp)
    adata.obs[key_added] = pd.Categorical([f"CN_{i}" for i in cn_ids])

    # Compute log2 fold enrichment of each cell type in each Cellular Neighborhood
    global_freq = np.maximum(comp.mean(axis=0), 1e-4)
    enrichment_rows: dict[str, np.ndarray] = {}
    for cn_label in sorted(adata.obs[key_added].cat.categories):
        mask = (adata.obs[key_added] == cn_label).to_numpy()
        cn_freq = np.maximum(comp[mask].mean(axis=0), 1e-4)
        enrichment_rows[cn_label] = np.log2(cn_freq / global_freq)

    enrichment_df = pd.DataFrame.from_dict(enrichment_rows, orient="index", columns=unique_types)
    adata.uns["cn_enrichment_log2fc"] = enrichment_df
    return enrichment_df


def run_proteomics_pipeline(
    adata: ad.AnnData,
    config: ProteomicsConfig | None = None,
    cell_type_col: str = "cell_type",
    spillover_matrix: np.ndarray | pd.DataFrame | None = None,
) -> ad.AnnData:
    """End-to-end multiplexed spatial proteomics normalization and Cellular Neighborhood discovery."""
    if config is None:
        config = ProteomicsConfig()

    work = adata.copy()
    if spillover_matrix is not None:
        work = compensate_spillover(work, spillover_matrix)
    work = arcsinh_transform(work, cofactor=config.cofactor)
    work = zscore_clip_markers(work, clip_range=(config.clip_z_min, config.clip_z_max))
    if cell_type_col in work.obs.columns:
        compute_cellular_neighborhoods(
            work,
            cell_type_col=cell_type_col,
            k_neighbors=config.cn_k_neighbors,
            n_neighborhoods=config.n_neighborhoods,
        )
    return work


def align_proteomics_to_transcriptomics_niches(
    prot_adata: ad.AnnData,
    spatial_adata: ad.AnnData,
    prot_cn_col: str = "cellular_neighborhood",
    spatial_niche_col: str = "spatial_niche",
    weight_key: str = "rctd_cell_weights",
    lineage_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Quantify cross-modality microenvironment alignment between proteomics CNs and Visium niches."""
    if "cn_window_composition" not in prot_adata.obsm:
        raise KeyError("Run compute_cellular_neighborhoods on prot_adata first.")
    if weight_key not in spatial_adata.obsm:
        raise KeyError(f"'{weight_key}' missing from spatial_adata.obsm.")

    prot_comp: pd.DataFrame = prot_adata.obsm["cn_window_composition"].copy()
    vis_weights = pd.DataFrame(spatial_adata.obsm[weight_key], index=spatial_adata.obs_names).copy()

    if lineage_map:
        prot_comp = prot_comp.rename(columns=lineage_map)
        prot_comp = prot_comp.T.groupby(level=0).sum().T

    shared_types = sorted(set(prot_comp.columns).intersection(vis_weights.columns))
    if len(shared_types) < 2:
        raise ValueError(
            "Need at least 2 shared cell-type names between proteomics and Visium deconvolution weights."
        )

    prot_means = prot_comp[shared_types].groupby(prot_adata.obs[prot_cn_col], observed=True).mean()
    vis_means = vis_weights[shared_types].groupby(spatial_adata.obs[spatial_niche_col], observed=True).mean()

    records: list[dict[str, float | str]] = []
    for cn_name, p_vec in prot_means.iterrows():
        p_arr = p_vec.to_numpy(dtype=np.float64)
        for niche_name, v_vec in vis_means.iterrows():
            v_arr = v_vec.to_numpy(dtype=np.float64)
            cos_sim = float(
                np.dot(p_arr, v_arr) / ((np.linalg.norm(p_arr) * np.linalg.norm(v_arr)) + 1e-8)
            )
            r_val, _ = pearsonr(p_arr, v_arr)
            records.append(
                {
                    "proteomics_cn": str(cn_name),
                    "visium_niche": str(niche_name),
                    "cosine_similarity": round(cos_sim, 4),
                    "pearson_r": round(0.0 if np.isnan(r_val) else float(r_val), 4),
                }
            )

    return pd.DataFrame(records).sort_values("cosine_similarity", ascending=False).reset_index(drop=True)
