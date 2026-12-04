"""CLI integration tests using Typer CliRunner."""

from pathlib import Path

import anndata as ad
from typer.testing import CliRunner

from spatial_profiler.cli import app

runner = CliRunner()


def test_cli_info():
    res = runner.invoke(app, ["info"])
    assert res.exit_code == 0
    assert "spatial-microenvironment-profiler" in res.stdout


def test_cli_end_to_end_pipeline(
    tmp_path: Path,
    synthetic_visium_adata: ad.AnnData,
    synthetic_reference_adata: ad.AnnData,
    temp_config_yaml: Path,
):
    raw_sp = tmp_path / "raw_visium.h5ad"
    qc_sp = tmp_path / "qc_visium.h5ad"
    morph_sp = tmp_path / "morph_visium.h5ad"
    deconv_sp = tmp_path / "deconv_visium.h5ad"
    ref_path = tmp_path / "ref.h5ad"
    stats_dir = tmp_path / "stats"

    synthetic_visium_adata.write_h5ad(raw_sp)
    synthetic_reference_adata.write_h5ad(ref_path)

    r_qc = runner.invoke(
        app, ["qc", "--input", str(raw_sp), "--output", str(qc_sp), "--config", str(temp_config_yaml)]
    )
    assert r_qc.exit_code == 0, r_qc.stdout
    assert qc_sp.is_file()

    r_morph = runner.invoke(
        app,
        ["morphology", "--input", str(qc_sp), "--output", str(morph_sp), "--config", str(temp_config_yaml), "--ablate"],
    )
    assert r_morph.exit_code == 0, r_morph.stdout
    assert morph_sp.is_file()
    assert morph_sp.with_suffix(".ablation.csv").is_file()

    r_deconv = runner.invoke(
        app,
        [
            "deconvolve",
            "--spatial",
            str(morph_sp),
            "--reference",
            str(ref_path),
            "--output",
            str(deconv_sp),
            "--config",
            str(temp_config_yaml),
        ],
    )
    assert r_deconv.exit_code == 0, r_deconv.stdout
    assert deconv_sp.is_file()

    r_stats = runner.invoke(
        app,
        ["spatial-stats", "--input", str(deconv_sp), "--outdir", str(stats_dir), "--config", str(temp_config_yaml)],
    )
    assert r_stats.exit_code == 0, r_stats.stdout
    assert (stats_dir / "moran_autocorrelation.csv").is_file()
    assert (stats_dir / "hotspot_danb_modules.csv").is_file()
