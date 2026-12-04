"""Decoupled Python-to-R subprocess bridge for spatial deconvolution (spacexr RCTD + CSIDE).

Avoids fragile in-memory C-bindings (e.g. rpy2) by using file-backed IPC
via Matrix Market (.mtx) and Apache Parquet (.parquet) files.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

from spatial_profiler.deconvolution_destvi import (
    compute_spot_entropy,
    run_nnls_reference_deconvolution,
)

logger = logging.getLogger(__name__)


def is_rscript_available() -> bool:
    """Check if Rscript binary is executable on the current PATH."""
    return shutil.which("Rscript") is not None


def run_r_rctd_deconvolution(
    spatial_adata: ad.AnnData,
    ref_adata: ad.AnnData,
    cell_type_col: str = "cell_type",
    doublet_mode: str = "full",
    max_cores: int = 4,
    r_script_path: str | Path = "scripts/r_workers/run_rctd_cside.R",
    umi_min: int = 100,
    cell_min_instance: int = 25,
    run_cside: bool = True,
    region_col: str | None = "spatial_niche",
    cside_cell_type_threshold: float = 0.20,
    cside_fdr: float = 0.05,
    mock_if_missing_r: bool = False,
) -> pd.DataFrame:
    """Execute spacexr (RCTD + optional CSIDE) deconvolution in a background R subprocess.

    When `mock_if_missing_r=True` and `Rscript` is not installed on PATH, uses reference-guided
    Non-Negative Least Squares (NNLS) simplex estimation over shared genes (falling back to
    uniform Dirichlet only if fewer than 10 shared genes exist) so downstream spatial statistics
    and concordance checks execute meaningfully without R.
    """
    if cell_type_col not in ref_adata.obs:
        raise KeyError(f"cell_type_col '{cell_type_col}' not found in ref_adata.obs")

    if "spatial" not in spatial_adata.obsm:
        raise KeyError("Spatial coordinates missing from spatial_adata.obsm['spatial']")

    if not is_rscript_available():
        if mock_if_missing_r:
            logger.warning(
                "Rscript binary not found. Running NNLS reference-guided deconvolution fallback."
            )
            try:
                weights_df = run_nnls_reference_deconvolution(
                    spatial_adata, ref_adata, cell_type_col=cell_type_col
                )
                backend = "python_nnls_fallback"
            except Exception:
                cell_types = sorted(ref_adata.obs[cell_type_col].unique())
                rng = np.random.default_rng(42)
                raw_weights = rng.dirichlet(np.ones(len(cell_types)), size=spatial_adata.n_obs)
                weights_df = pd.DataFrame(
                    raw_weights, index=spatial_adata.obs_names, columns=cell_types
                )
                backend = "dirichlet_stub"

            spatial_adata.obsm["rctd_cell_weights"] = weights_df
            spatial_adata.obs["dominant_cell_type"] = weights_df.idxmax(axis=1).astype("category")
            spatial_adata.obs["rctd_shannon_entropy"] = compute_spot_entropy(weights_df)
            spatial_adata.uns["rctd_provenance"] = {
                "backend": backend,
                "doublet_mode": doublet_mode,
                "run_cside": False,
            }
            return weights_df
        raise OSError(
            "Rscript executable not found on PATH. Install R 4.3+ with 'spacexr' "
            "or run inside the provided Docker container."
        )

    r_path = Path(r_script_path)
    if not r_path.is_file():
        raise FileNotFoundError(f"R worker script not found at: {r_path.resolve()}")

    sp_counts = (
        spatial_adata.layers["counts"] if "counts" in spatial_adata.layers else spatial_adata.X
    )
    if not sp.issparse(sp_counts):
        sp_counts = sp.csr_matrix(sp_counts)

    ref_counts = ref_adata.layers["counts"] if "counts" in ref_adata.layers else ref_adata.X
    if not sp.issparse(ref_counts):
        ref_counts = sp.csr_matrix(ref_counts)

    with tempfile.TemporaryDirectory(prefix="rctd_ipc_") as tmpdir:
        tmp = Path(tmpdir)
        logger.info("Staging IPC data for R worker in %s", tmp)

        sio.mmwrite(str(tmp / "spatial_counts.mtx"), sp_counts.T.tocsc())
        sio.mmwrite(str(tmp / "ref_counts.mtx"), ref_counts.T.tocsc())

        coords_df = pd.DataFrame(
            spatial_adata.obsm["spatial"][:, :2],
            index=spatial_adata.obs_names,
            columns=["x", "y"],
        )
        coords_df.to_parquet(tmp / "spatial_coords.parquet")
        pd.DataFrame({"gene": list(spatial_adata.var_names)}).to_parquet(
            tmp / "spatial_genes.parquet"
        )
        pd.DataFrame({"gene": list(ref_adata.var_names)}).to_parquet(tmp / "ref_genes.parquet")
        ref_adata.obs[[cell_type_col]].to_parquet(tmp / "ref_meta.parquet")

        if region_col and region_col in spatial_adata.obs.columns:
            pd.DataFrame(
                {"region": spatial_adata.obs[region_col].astype(str)},
                index=spatial_adata.obs_names,
            ).to_parquet(tmp / "spatial_regions.parquet")

        params = {
            "cell_type_col": cell_type_col,
            "doublet_mode": doublet_mode,
            "max_cores": int(max_cores),
            "UMI_min": int(umi_min),
            "CELL_MIN_INSTANCE": int(cell_min_instance),
            "run_cside": bool(run_cside),
            "cside_cell_type_threshold": float(cside_cell_type_threshold),
            "cside_fdr": float(cside_fdr),
        }
        (tmp / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

        cmd = ["Rscript", "--vanilla", str(r_path.resolve()), "--workdir", str(tmp)]
        logger.info("Executing R command: %s", " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)

        if proc.returncode != 0:
            logger.error(
                "Rscript worker execution failed.\nSTDOUT:\n%s\nSTDERR:\n%s",
                proc.stdout,
                proc.stderr,
            )
            raise RuntimeError(
                f"Rscript RCTD worker exited with code {proc.returncode}:\n{proc.stderr}"
            )

        out_parquet = tmp / "rctd_weights.parquet"
        if not out_parquet.is_file():
            raise FileNotFoundError(f"Expected R output file {out_parquet} was not generated.")

        weights_df = pd.read_parquet(out_parquet)
        weights_df.index = spatial_adata.obs_names
        spatial_adata.obsm["rctd_cell_weights"] = weights_df
        spatial_adata.obs["dominant_cell_type"] = weights_df.idxmax(axis=1).astype("category")
        spatial_adata.obs["rctd_shannon_entropy"] = compute_spot_entropy(weights_df)

        spot_classes_file = tmp / "rctd_spot_classes.parquet"
        if spot_classes_file.is_file():
            spatial_adata.uns["rctd_spot_classes"] = pd.read_parquet(spot_classes_file)

        cside_file = tmp / "cside_de_genes.parquet"
        if cside_file.is_file():
            spatial_adata.uns["cside_de_genes"] = pd.read_parquet(cside_file)

        summary_file = tmp / "summary.json"
        if summary_file.is_file():
            spatial_adata.uns["rctd_provenance"] = json.loads(summary_file.read_text())

        logger.info("RCTD deconvolution complete. Shape: %s (spots x cell types)", weights_df.shape)
        return weights_df
