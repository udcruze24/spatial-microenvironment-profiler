"""Unit tests for decoupled R subprocess IPC bridge."""

import anndata as ad
import pytest

from spatial_profiler.r_bridge import is_rscript_available, run_r_rctd_deconvolution


def test_is_rscript_available():
    """Verify system check returns a boolean."""
    res = is_rscript_available()
    assert isinstance(res, bool)


def test_r_bridge_key_errors(
    synthetic_visium_adata: ad.AnnData, synthetic_reference_adata: ad.AnnData
):
    """Verify validation when required columns/layers are missing."""
    sp_adata = synthetic_visium_adata[:20].copy()
    ref_adata = synthetic_reference_adata.copy()

    # Missing cell_type column in ref
    with pytest.raises(KeyError, match="cell_type_col"):
        run_r_rctd_deconvolution(sp_adata, ref_adata, cell_type_col="non_existent_col")

    # Missing spatial coordinates
    del sp_adata.obsm["spatial"]
    with pytest.raises(KeyError, match="Spatial coordinates missing"):
        run_r_rctd_deconvolution(sp_adata, ref_adata, cell_type_col="cell_type")


def test_r_bridge_mock_mode(
    synthetic_visium_adata: ad.AnnData, synthetic_reference_adata: ad.AnnData
):
    """Verify offline mock execution populates cell weight proportions."""
    sp_adata = synthetic_visium_adata[:25].copy()
    ref_adata = synthetic_reference_adata.copy()

    weights_df = run_r_rctd_deconvolution(
        sp_adata,
        ref_adata,
        cell_type_col="cell_type",
        mock_if_missing_r=True,
    )

    assert weights_df.shape == (25, len(ref_adata.obs["cell_type"].unique()))
    assert "rctd_cell_weights" in sp_adata.obsm
    assert "rctd_shannon_entropy" in sp_adata.obs
    assert (sp_adata.obsm["rctd_cell_weights"].values >= 0).all()


def test_r_bridge_ipc_roundtrip_mocked_subprocess(
    synthetic_visium_adata: ad.AnnData, synthetic_reference_adata: ad.AnnData, monkeypatch
):
    """Verify full MTX/Parquet IPC staging and CSIDE/spot-class deserialization with mocked Rscript."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd

    sp_adata = synthetic_visium_adata[:20].copy()
    sp_adata.obs["spatial_niche"] = ["Tumor"] * 10 + ["Stroma"] * 10
    ref_adata = synthetic_reference_adata.copy()
    cell_types = sorted(ref_adata.obs["cell_type"].unique())

    def fake_run(cmd, capture_output, text, check):
        workdir = Path(cmd[cmd.index("--workdir") + 1])
        assert (workdir / "spatial_counts.mtx").is_file()
        assert (workdir / "ref_counts.mtx").is_file()
        assert (workdir / "spatial_regions.parquet").is_file()
        params = json.loads((workdir / "params.json").read_text())
        assert params["run_cside"] is True

        w = np.full((20, len(cell_types)), 1.0 / len(cell_types))
        pd.DataFrame(w, columns=cell_types).to_parquet(workdir / "rctd_weights.parquet")
        pd.DataFrame({"spot_class": ["singlet"] * 20}).to_parquet(
            workdir / "rctd_spot_classes.parquet"
        )
        pd.DataFrame({"gene": ["EPCAM"], "cell_type": [cell_types[0]], "log_fc": [1.8]}).to_parquet(
            workdir / "cside_de_genes.parquet"
        )
        (workdir / "summary.json").write_text(json.dumps({"status": "SUCCESS", "cside_status": "SUCCESS"}))
        return SimpleNamespace(returncode=0, stdout="OK", stderr="")

    monkeypatch.setattr("spatial_profiler.r_bridge.is_rscript_available", lambda: True)
    monkeypatch.setattr("spatial_profiler.r_bridge.subprocess.run", fake_run)

    weights = run_r_rctd_deconvolution(sp_adata, ref_adata, run_cside=True)
    assert weights.shape == (20, len(cell_types))
    assert "rctd_spot_classes" in sp_adata.uns
    assert "cside_de_genes" in sp_adata.uns
    assert sp_adata.uns["rctd_provenance"]["cside_status"] == "SUCCESS"
