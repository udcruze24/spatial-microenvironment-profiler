"""Spatial QC, Visium HD ingestion, ambient profiling, and normalization module.

Preserves raw integer count layers for deep generative modeling (DestVI / scvi-tools)
and downstream R Bioconductor workers (spacexr / RCTD & CSIDE).
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from spatial_profiler.config import QCConfig

logger = logging.getLogger(__name__)


def load_visium_dataset(
    path: str | Path,
    count_file: str = "filtered_feature_bc_matrix.h5",
    library_id: str | None = None,
) -> ad.AnnData:
    """Load 10x Genomics Visium / Visium HD dataset into an AnnData object.

    Args:
        path: Path to Space Ranger output directory, `.h5ad`/`.zarr` file, or Visium HD `.h5` file.
        count_file: 10x count matrix filename (default: filtered_feature_bc_matrix.h5).
        library_id: Identifier for the Visium library.

    Returns:
        AnnData containing spatial coordinates, count matrix, and uns metadata.
    """
    path_obj = Path(path)

    if path_obj.suffix in [".h5ad", ".zarr"]:
        logger.info("Loading pre-formatted AnnData from %s", path_obj)
        return sc.read_h5ad(path_obj) if path_obj.suffix == ".h5ad" else ad.read_zarr(path_obj)

    if path_obj.is_file() and path_obj.suffix == ".h5":
        return load_visium_hd_feature_slice(path_obj)

    # Space Ranger directory format
    try:
        import squidpy as sq

        logger.info("Reading Visium Space Ranger directory with squidpy from %s", path_obj)
        adata = sq.read.visium(path_obj, count_file=count_file, library_id=library_id)
        return adata
    except Exception as exc:
        logger.warning(
            "Squidpy Visium reader encountered %s. Attempting fallback 10x H5 loader.", exc
        )
        h5_path = path_obj / count_file
        if not h5_path.is_file():
            raise FileNotFoundError(
                f"Count matrix {count_file} not found in directory: {path_obj}"
            ) from exc
        adata = sc.read_10x_h5(h5_path)
        return adata


def load_visium_hd_feature_slice(
    h5_path: str | Path,
    bin_size_um: int = 16,
    alignment_json: str | Path | None = None,
    image_path: str | Path | None = None,
    probe_set_csv: str | Path | None = None,
    gene_subset: list[str] | None = None,
    max_genes: int | None = None,
    row_bounds: tuple[int, int] | None = None,
    col_bounds: tuple[int, int] | None = None,
    library_id: str = "visium_hd_crc",
) -> ad.AnnData:
    """Load and aggregate 10x Genomics Visium HD `feature_slice.h5` into binned AnnData.

    Maps 2 µm subcellular `feature_slices` onto `8 µm` or `16 µm` grids, aligns grid indices
    to histology pixel coordinates when `alignment_json` is provided, and attaches probe metadata.

    Args:
        h5_path: Path to `*_feature_slice.h5`.
        bin_size_um: Target bin resolution (`8` or `16` µm).
        alignment_json: Optional CytAssist `*_alignment_file.json` with 3x3 affine transform and tissue mask.
        image_path: Optional histology H&E `.tif` path to embed in `adata.uns["spatial"]`.
        probe_set_csv: Optional Visium `*_probe_set.csv` for probe QC annotation.
        gene_subset: Optional curated gene symbol list to extract rapidly.
        max_genes: Optional cap on number of genes if `gene_subset` is None.
        row_bounds: Optional `(min_row, max_row)` crop in target bin coordinates.
        col_bounds: Optional `(min_col, max_col)` crop in target bin coordinates.
        library_id: Library key stored in `adata.uns["spatial"]`.

    Returns:
        Binned `AnnData` with raw integer counts in `X` and `layers["counts"]`, micron coordinates in
        `obsm["spatial"]`, and pixel coordinates (if aligned) in `obsm["spatial_pixel"]`.
    """
    import h5py

    if bin_size_um not in (8, 16):
        raise ValueError(f"bin_size_um must be 8 or 16, got {bin_size_um}")

    h5_file = Path(h5_path)
    if not h5_file.is_file():
        raise FileNotFoundError(f"Visium HD feature slice not found: {h5_file}")

    mask_key = f"square_{bin_size_um:03d}um"
    divisor_from_2um = bin_size_um // 2  # 4 for 8um, 8 for 16um
    scale_to_8um = bin_size_um // 8  # 1 for 8um, 2 for 16um

    with h5py.File(h5_file, "r") as f:
        feat_names = [n.decode("utf-8") for n in f["features/name"][:]]
        feat_ids = [i.decode("utf-8") for i in f["features/id"][:]]

        if mask_key not in f["masks"]:
            raise KeyError(f"Mask group 'masks/{mask_key}' missing from {h5_file}")

        sel_rows = f[f"masks/{mask_key}/row"][:]
        sel_cols = f[f"masks/{mask_key}/col"][:]
        mask_data = (
            f[f"masks/{mask_key}/data"][:]
            if "data" in f[f"masks/{mask_key}"]
            else np.ones(len(sel_rows), dtype=int)
        )

        if row_bounds is not None:
            r_mask = (sel_rows >= row_bounds[0]) & (sel_rows <= row_bounds[1])
        else:
            r_mask = np.ones(len(sel_rows), dtype=bool)
        if col_bounds is not None:
            c_mask = (sel_cols >= col_bounds[0]) & (sel_cols <= col_bounds[1])
        else:
            c_mask = np.ones(len(sel_cols), dtype=bool)

        keep_mask = r_mask & c_mask
        sel_rows = sel_rows[keep_mask]
        sel_cols = sel_cols[keep_mask]
        mask_data = mask_data[keep_mask]

        n_spots = len(sel_rows)
        if n_spots == 0:
            raise ValueError("Zero Visium HD bins remain after applying row/col bounds.")

        # Map (bin_row, bin_col) -> compact spot index using 64-bit packed integer key
        grid_stride = 2048
        spot_keys = sel_rows.astype(np.int64) * grid_stride + sel_cols.astype(np.int64)
        order = np.argsort(spot_keys)
        sorted_keys = spot_keys[order]

        # Resolve target genes
        if gene_subset is not None:
            wanted = list(dict.fromkeys(gene_subset))
            name_to_idx = {name: i for i, name in enumerate(feat_names)}
            gene_indices = [name_to_idx[g] for g in wanted if g in name_to_idx]
        else:
            all_indices = [int(k) for k in f["feature_slices"].keys()]
            all_indices.sort()
            gene_indices = all_indices[:max_genes] if max_genes is not None else all_indices

        avail_genes = [feat_names[i] for i in gene_indices]
        avail_ids = [feat_ids[i] for i in gene_indices]

        coo_rows: list[np.ndarray] = []
        coo_cols: list[np.ndarray] = []
        coo_vals: list[np.ndarray] = []
        slices_grp = f["feature_slices"]

        for col_i, g_idx in enumerate(gene_indices):
            sl_key = str(g_idx)
            if sl_key not in slices_grp:
                continue
            sl = slices_grp[sl_key]
            s_r = sl["row"][:].astype(np.int64) // divisor_from_2um
            s_c = sl["col"][:].astype(np.int64) // divisor_from_2um
            s_d = sl["data"][:].astype(np.int32)

            q_keys = s_r * grid_stride + s_c
            pos = np.searchsorted(sorted_keys, q_keys)
            valid = pos < len(sorted_keys)
            pos_v = pos[valid]
            match = sorted_keys[pos_v] == q_keys[valid]
            if np.any(match):
                matched_spots = order[pos_v[match]]
                matched_vals = s_d[valid][match]
                coo_rows.append(matched_spots)
                coo_cols.append(np.full(len(matched_spots), col_i, dtype=np.int32))
                coo_vals.append(matched_vals)

        if coo_rows:
            all_r = np.concatenate(coo_rows)
            all_c = np.concatenate(coo_cols)
            all_v = np.concatenate(coo_vals)
            x_sparse = sp.coo_matrix(
                (all_v, (all_r, all_c)), shape=(n_spots, len(avail_genes)), dtype=np.int32
            ).tocsr()
        else:
            x_sparse = sp.csr_matrix((n_spots, len(avail_genes)), dtype=np.int32)

    barcodes = [f"BIN{bin_size_um}_{r:03d}_{c:03d}" for r, c in zip(sel_rows, sel_cols, strict=True)]
    coords_um = np.column_stack(
        [sel_cols.astype(np.float32) * bin_size_um, sel_rows.astype(np.float32) * bin_size_um]
    )

    in_tissue = (mask_data > 0).astype(int)
    obs_df = pd.DataFrame(
        {
            "in_tissue": in_tissue,
            "array_row": sel_rows.astype(int),
            "array_col": sel_cols.astype(int),
            "bin_size_um": bin_size_um,
        },
        index=barcodes,
    )
    var_df = pd.DataFrame({"gene_ids": avail_ids}, index=avail_genes)

    adata = ad.AnnData(X=x_sparse, obs=obs_df, var=var_df)
    adata.var_names_make_unique()
    adata.layers["counts"] = adata.X.copy()
    adata.obsm["spatial"] = coords_um

    # Optional CytAssist affine registration to pixel coordinates + oligo tissue mask
    if alignment_json is not None and Path(alignment_json).is_file():
        align_data = json.loads(Path(alignment_json).read_text(encoding="utf-8"))
        t_mat = np.asarray(align_data["transform"], dtype=np.float64)
        # CytAssist `transform` operates in micron coordinates (col_um, row_um, 1)
        homog_um = np.column_stack([coords_um[:, 0], coords_um[:, 1], np.ones(n_spots)])
        px_coords = (t_mat @ homog_um.T).T
        px_coords = px_coords[:, :2] / np.where(px_coords[:, 2:3] != 0, px_coords[:, 2:3], 1.0)
        adata.obsm["spatial_pixel"] = px_coords.astype(np.float32)

        if "cytAssistInfo" in align_data and "transformImages" in align_data["cytAssistInfo"]:
            t_img = np.asarray(align_data["cytAssistInfo"]["transformImages"], dtype=np.float64)
            t_btf = np.linalg.inv(t_img) @ t_mat
            btf_coords = (t_btf @ homog_um.T).T
            btf_coords = btf_coords[:, :2] / np.where(
                btf_coords[:, 2:3] != 0, btf_coords[:, 2:3], 1.0
            )
            adata.obsm["spatial_btf_pixel"] = btf_coords.astype(np.float32)

        rows_8 = sel_rows.astype(np.float64) * scale_to_8um
        cols_8 = sel_cols.astype(np.float64) * scale_to_8um
        if "oligo" in align_data and "spot_count" in align_data:
            spot_count = int(align_data["spot_count"])
            side = int(round(np.sqrt(spot_count)))
            if side * side == spot_count:
                oligo_bytes = base64.b64decode(align_data["oligo"])
                tissue_bits = np.unpackbits(np.frombuffer(oligo_bytes, dtype=np.uint8))[:spot_count]
                mask_8um = tissue_bits.reshape((side, side))
                r8_clip = np.clip(rows_8.astype(int), 0, side - 1)
                c8_clip = np.clip(cols_8.astype(int), 0, side - 1)
                adata.obs["in_tissue"] = mask_8um[r8_clip, c8_clip].astype(int)

    if image_path is not None and Path(image_path).is_file():
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        img_arr = np.asarray(Image.open(image_path).convert("RGB"))
        adata.uns["spatial"] = {
            library_id: {
                "images": {"hires": img_arr},
                "scalefactors": {
                    "tissue_hires_scalef": 1.0,
                    "spot_diameter_fullres": float(bin_size_um),
                },
            }
        }

    if probe_set_csv is not None and Path(probe_set_csv).is_file():
        annotate_visium_probe_set(adata, probe_set_csv)

    logger.info(
        "Loaded Visium HD (%d µm): %d bins × %d genes (in_tissue=%d)",
        bin_size_um,
        adata.n_obs,
        adata.n_vars,
        int((adata.obs["in_tissue"] == 1).sum()),
    )
    return adata


def annotate_visium_probe_set(adata: ad.AnnData, probe_set_csv: str | Path) -> dict[str, Any]:
    """Attach Visium probe-set QC annotations (`included`, probe count, regions) to `adata.var`."""
    probe_df = pd.read_csv(probe_set_csv, comment="#")
    summary: dict[str, Any] = {
        "total_probes": int(len(probe_df)),
        "included_probes": int(probe_df["included"].sum()) if "included" in probe_df else len(probe_df),
        "excluded_probes": int((~probe_df["included"].astype(bool)).sum())
        if "included" in probe_df
        else 0,
    }
    if "gene_id" in probe_df.columns and "gene_ids" in adata.var.columns:
        agg_dict: dict[str, Any] = {"probe_id": "count"}
        if "included" in probe_df.columns:
            agg_dict["included"] = "any"
        if "region" in probe_df.columns:
            agg_dict["region"] = lambda s: ",".join(sorted(set(s.dropna().astype(str))))
        by_gene = probe_df.groupby("gene_id").agg(agg_dict).rename(columns={"probe_id": "n_probes"})
        joined = adata.var[["gene_ids"]].join(by_gene, on="gene_ids")
        adata.var["n_probes"] = joined["n_probes"].fillna(0).astype(int)
        if "included" in joined.columns:
            adata.var["probe_included"] = joined["included"].fillna(True).astype(bool)
        if "region" in joined.columns:
            adata.var["probe_region"] = joined["region"].fillna("unknown").astype(str)
        summary["matched_panel_genes"] = int((adata.var["n_probes"] > 0).sum())

    adata.uns["probe_set_summary"] = summary
    return summary


def estimate_ambient_profile(adata: ad.AnnData, min_border_spots: int = 5) -> dict[str, Any]:
    """Estimate background ambient RNA profile from out-of-tissue (`in_tissue == 0`) spots."""
    if "in_tissue" not in adata.obs.columns:
        return {"available": False, "reason": "in_tissue column missing"}

    out_mask = adata.obs["in_tissue"].astype(int) == 0
    n_out = int(out_mask.sum())
    if n_out < min_border_spots:
        return {"available": False, "n_out_spots": n_out}

    x_src = adata.layers["counts"] if "counts" in adata.layers else adata.X
    out_mat = x_src[out_mask.values, :]
    in_mat = x_src[~out_mask.values, :]

    out_sum = np.asarray(out_mat.sum(axis=0)).ravel().astype(np.float64)
    total_out = float(out_sum.sum())
    ambient_frac = out_sum / max(total_out, 1.0)
    adata.var["ambient_frac"] = ambient_frac

    in_mean_umis = float(np.asarray(in_mat.sum(axis=1)).mean()) if (~out_mask).sum() > 0 else 0.0
    out_mean_umis = float(total_out / n_out)

    top_idx = np.argsort(-ambient_frac)[:5]
    top_ambient_genes = {
        str(adata.var_names[i]): round(float(ambient_frac[i]), 4) for i in top_idx
    }
    summary = {
        "available": True,
        "n_out_spots": n_out,
        "mean_out_tissue_umis": round(out_mean_umis, 2),
        "mean_in_tissue_umis": round(in_mean_umis, 2),
        "ambient_to_tissue_ratio": round(out_mean_umis / max(in_mean_umis, 1e-6), 4),
        "top_ambient_genes": top_ambient_genes,
    }
    adata.uns["ambient_qc"] = summary
    return summary


def calculate_qc_metrics(
    adata: ad.AnnData,
    mitochondrial_prefix: str = "MT-",
    ribosomal_prefix: tuple[str, ...] = ("RPS", "RPL"),
) -> ad.AnnData:
    """Calculate comprehensive quality metrics for spatial barcodes and genes."""
    adata.var_names_make_unique()

    adata.var["mt"] = adata.var_names.str.upper().str.startswith(mitochondrial_prefix.upper())
    adata.var["ribo"] = adata.var_names.str.upper().str.startswith(ribosomal_prefix)

    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt", "ribo"],
        percent_top=None,
        log1p=False,
        inplace=True,
    )

    if "total_counts" in adata.obs:
        adata.obs["n_counts"] = adata.obs["total_counts"]
    if "n_genes_by_counts" in adata.obs:
        adata.obs["n_genes"] = adata.obs["n_genes_by_counts"]

    return adata


def _mad(values: np.ndarray) -> float:
    med = float(np.median(values))
    return float(np.median(np.abs(values - med)))


def filter_spatial_spots(
    adata: ad.AnnData,
    config: QCConfig,
) -> ad.AnnData:
    """Filter out-of-tissue, low-quality, or MAD-outlier spatial spots and rare genes."""
    n_spots_init = adata.n_obs

    if "pct_counts_mt" not in adata.obs or "n_genes" not in adata.obs:
        adata = calculate_qc_metrics(adata, mitochondrial_prefix=config.mitochondrial_prefix)

    if config.estimate_ambient and "ambient_qc" not in adata.uns:
        estimate_ambient_profile(adata)

    if config.filter_out_of_tissue and "in_tissue" in adata.obs:
        in_tissue_mask = adata.obs["in_tissue"].astype(int) == 1
        adata = adata[in_tissue_mask, :].copy()
        logger.info(
            "Filtered out-of-tissue spots: %d -> %d (%d dropped)",
            n_spots_init,
            adata.n_obs,
            n_spots_init - adata.n_obs,
        )

    counts = adata.obs["n_counts"].to_numpy(dtype=np.float64)
    genes = adata.obs["n_genes"].to_numpy(dtype=np.float64)
    pct_mt = adata.obs["pct_counts_mt"].to_numpy(dtype=np.float64)

    eff_min_counts = float(config.min_counts)
    eff_min_genes = float(config.min_genes)
    eff_max_mt = float(config.max_pct_mt)

    if config.qc_mode == "adaptive_mad" and adata.n_obs >= 20:
        log_c = np.log10(counts + 1.0)
        log_g = np.log10(genes + 1.0)
        mad_c = max(_mad(log_c), 1e-4)
        mad_g = max(_mad(log_g), 1e-4)
        mad_mt = max(_mad(pct_mt), 1e-4)

        adaptive_min_c = (10 ** (float(np.median(log_c)) - config.mad_k * mad_c)) - 1.0
        adaptive_min_g = (10 ** (float(np.median(log_g)) - config.mad_k * mad_g)) - 1.0
        adaptive_max_mt = float(np.median(pct_mt)) + config.mad_k * mad_mt

        eff_min_counts = max(eff_min_counts, adaptive_min_c)
        eff_min_genes = max(eff_min_genes, adaptive_min_g)
        eff_max_mt = min(eff_max_mt, max(5.0, adaptive_max_mt))
        adata.uns["adaptive_mad_cutoffs"] = {
            "effective_min_counts": round(eff_min_counts, 2),
            "effective_min_genes": round(eff_min_genes, 2),
            "effective_max_pct_mt": round(eff_max_mt, 2),
            "mad_k": float(config.mad_k),
        }

    valid_spots = (counts >= eff_min_counts) & (genes >= eff_min_genes) & (pct_mt <= eff_max_mt)

    n_before_spot_filter = adata.n_obs
    adata = adata[valid_spots, :].copy()
    logger.info(
        "Filtered low-quality spots (%s): %d -> %d (%d dropped, cutoffs: counts>=%.1f, genes>=%.1f, mt<=%.1f%%)",
        config.qc_mode,
        n_before_spot_filter,
        adata.n_obs,
        n_before_spot_filter - adata.n_obs,
        eff_min_counts,
        eff_min_genes,
        eff_max_mt,
    )

    if adata.n_obs == 0:
        raise ValueError(
            f"All spots were filtered out by QC thresholds (min_counts={eff_min_counts:.1f}, "
            f"min_genes={eff_min_genes:.1f}, max_pct_mt={eff_max_mt:.1f}%)."
        )

    n_before_gene_filter = adata.n_vars
    sc.pp.filter_genes(adata, min_cells=config.min_cells)
    logger.info(
        "Filtered rare genes: %d -> %d (%d dropped, cutoff: min_cells=%d)",
        n_before_gene_filter,
        adata.n_vars,
        n_before_gene_filter - adata.n_vars,
        config.min_cells,
    )

    return adata


def normalize_and_select_hvgs(
    adata: ad.AnnData,
    config: QCConfig,
) -> ad.AnnData:
    """Normalize expression, select HVGs, and preserve raw integer counts in `layers['counts']`."""
    if "counts" not in adata.layers:
        if sp.issparse(adata.X):
            adata.layers["counts"] = adata.X.copy()
        else:
            adata.layers["counts"] = sp.csr_matrix(adata.X.copy())

    hvg_success = False
    effective_n_top = min(config.n_top_genes, max(10, adata.n_vars - 1))

    if config.hvg_flavor == "seurat_v3":
        try:
            sc.pp.highly_variable_genes(
                adata,
                n_top_genes=effective_n_top,
                flavor="seurat_v3",
                layer="counts",
                subset=False,
            )
            hvg_success = True
        except Exception as exc:
            logger.warning("seurat_v3 HVG selection encountered %s. Falling back to 'seurat'.", exc)

    if config.normalization_mode == "pearson_residuals":
        try:
            sc.experimental.pp.normalize_pearson_residuals(adata)
            adata.layers["pearson_residuals"] = adata.X.copy()
        except Exception as exc:
            logger.warning("Pearson residuals failed (%s). Falling back to log1p.", exc)
            sc.pp.normalize_total(adata, target_sum=config.target_sum)
            sc.pp.log1p(adata)
    else:
        sc.pp.normalize_total(adata, target_sum=config.target_sum)
        sc.pp.log1p(adata)

    if not hvg_success:
        if config.normalization_mode == "pearson_residuals":
            # Ensure finite non-negative log1p values for seurat HVG fallback
            tmp = adata.copy()
            tmp.X = tmp.layers["counts"].copy()
            sc.pp.normalize_total(tmp, target_sum=config.target_sum)
            sc.pp.log1p(tmp)
            sc.pp.highly_variable_genes(
                tmp, n_top_genes=effective_n_top, flavor="seurat", subset=False
            )
            adata.var["highly_variable"] = tmp.var["highly_variable"].values
        else:
            sc.pp.highly_variable_genes(
                adata,
                n_top_genes=effective_n_top,
                flavor="seurat",
                subset=False,
            )

    logger.info(
        "Selected %d highly variable genes (mode=%s, HVG flavor=%s)",
        int(adata.var["highly_variable"].sum()),
        config.normalization_mode,
        config.hvg_flavor if hvg_success else "seurat (fallback)",
    )
    return adata


def compare_bin_resolutions(
    adata_fine: ad.AnnData,
    adata_coarse: ad.AnnData,
    fine_label: str = "8um",
    coarse_label: str = "16um",
) -> dict[str, dict[str, float]]:
    """Summarize sparsity, UMI depth, gene detection, and MT fraction across spatial bin sizes."""
    summary: dict[str, dict[str, float]] = {}
    for label, ad_obj in [(fine_label, adata_fine), (coarse_label, adata_coarse)]:
        work = ad_obj if "n_counts" in ad_obj.obs else calculate_qc_metrics(ad_obj.copy())
        mat = work.layers["counts"] if "counts" in work.layers else work.X
        nnz = mat.nnz if sp.issparse(mat) else int(np.count_nonzero(mat))
        total_entries = max(1, work.n_obs * work.n_vars)
        summary[label] = {
            "n_spots": float(work.n_obs),
            "n_genes": float(work.n_vars),
            "median_umis_per_spot": float(np.nanmedian(work.obs["n_counts"])),
            "median_genes_per_spot": float(np.nanmedian(work.obs["n_genes"])),
            "median_pct_mt": round(float(np.nanmedian(work.obs["pct_counts_mt"])), 4),
            "zero_fraction": round(1.0 - (nnz / total_entries), 4),
        }
    return summary


def run_spatial_qc_pipeline(
    data_source: str | Path | ad.AnnData,
    config: QCConfig | None = None,
) -> ad.AnnData:
    """End-to-end execution of Phase 1 Spatial QC and Preprocessing."""
    if config is None:
        config = QCConfig()

    logger.info("Initializing Spatial QC pipeline...")
    if isinstance(data_source, ad.AnnData):
        adata = data_source.copy()
    else:
        adata = load_visium_dataset(data_source)

    initial_spots = adata.n_obs
    initial_genes = adata.n_vars

    adata = calculate_qc_metrics(adata, mitochondrial_prefix=config.mitochondrial_prefix)
    adata = filter_spatial_spots(adata, config=config)
    adata = normalize_and_select_hvgs(adata, config=config)

    adata.uns["qc_provenance"] = {
        "initial_spots": int(initial_spots),
        "retained_spots": int(adata.n_obs),
        "initial_genes": int(initial_genes),
        "retained_genes": int(adata.n_vars),
        "hvg_count": int(adata.var["highly_variable"].sum()),
        "target_sum": float(config.target_sum),
        "max_pct_mt": float(config.max_pct_mt),
        "qc_mode": config.qc_mode,
        "normalization_mode": config.normalization_mode,
        "has_counts_layer": "counts" in adata.layers,
    }

    logger.info(
        "QC pipeline complete: %d spots × %d genes retained (%d HVGs). Counts layer preserved.",
        adata.n_obs,
        adata.n_vars,
        int(adata.var["highly_variable"].sum()),
    )
    return adata
