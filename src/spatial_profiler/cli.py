"""Command-line interface for spatial-microenvironment-profiler."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
import typer
from PIL import Image
from rich.console import Console

from spatial_profiler import __version__
from spatial_profiler.config import load_config
from spatial_profiler.deconvolution_destvi import (
    benchmark_deconvolution_concordance,
    run_destvi_deconvolution,
)
from spatial_profiler.morphology_cv import (
    ablate_morphology_weights,
    extract_morphology_embeddings,
    fuse_multimodal_graph,
)
from spatial_profiler.proteomics_spatial import run_proteomics_pipeline
from spatial_profiler.qc_preprocess import run_spatial_qc_pipeline
from spatial_profiler.r_bridge import is_rscript_available, run_r_rctd_deconvolution
from spatial_profiler.spatial_statistics import (
    build_spatial_neighborhood_graph,
    compute_niche_enrichment,
    compute_ripley_statistics,
    compute_spatial_autocorrelation,
    compute_spatial_ligrec,
    find_hotspot_gene_modules,
)

app = typer.Typer(
    name="spatial-profiler",
    help="End-to-end spatial transcriptomics (Visium HD), proteomics, and histology CV toolkit.",
    add_completion=False,
)
console = Console()


@app.callback()
def main_callback(
    version: bool | None = typer.Option(None, "--version", "-v", help="Show software version."),
) -> None:
    if version:
        console.print(f"[bold green]spatial-profiler[/bold green] version: {__version__}")
        raise typer.Exit()


@app.command("qc")
def run_qc(
    input_path: Path = typer.Option(
        ..., "--input", "-i", help="Path to raw Visium Space Ranger directory, .h5ad, or Visium HD .h5."
    ),
    output_path: Path = typer.Option(
        ..., "--output", "-o", help="Path to write preprocessed AnnData (.h5ad)."
    ),
    config_path: Path | None = typer.Option(
        None, "--config", "-c", help="Path to custom YAML parameters file."
    ),
) -> None:
    """Run spatial quality control, adaptive MAD filtering, normalization, and HVG selection."""
    cfg = load_config(config_path)
    console.print(f"[bold cyan]Running Spatial QC on {input_path}...[/bold cyan]")
    adata = run_spatial_qc_pipeline(input_path, config=cfg.qc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_path)
    console.print(f"[bold green]✓ Preprocessed dataset written to {output_path}[/bold green]")


@app.command("morphology")
def run_morphology(
    input_h5ad: Path = typer.Option(..., "--input", "-i", help="Preprocessed spatial .h5ad path."),
    image_path: Path | None = typer.Option(
        None, "--image", help="Optional high-res H&E .tif/.png image (falls back to uns['spatial'])."
    ),
    output_path: Path = typer.Option(..., "--output", "-o", help="Output .h5ad with fused graph."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="YAML config path."),
    run_ablation: bool = typer.Option(False, "--ablate", help="Run alpha_morphology ablation sweep."),
) -> None:
    """Extract stain-normalized H&E CNN/ViT embeddings, nuclear morphometry, and multimodal graph."""
    cfg = load_config(config_path)
    adata = sc.read_h5ad(input_h5ad)

    if image_path is not None:
        Image.MAX_IMAGE_PIXELS = None
        img = np.asarray(Image.open(image_path).convert("RGB"))
    elif "spatial" in adata.uns and len(adata.uns["spatial"]) > 0:
        lib = next(iter(adata.uns["spatial"].keys()))
        img = adata.uns["spatial"][lib]["images"]["hires"]
    else:
        raise typer.BadParameter("Provide --image or ensure adata.uns['spatial'] holds hires image.")

    coords_key = "spatial_pixel" if "spatial_pixel" in adata.obsm else "spatial"
    extract_morphology_embeddings(adata, image=img, config=cfg.morphology, coords_key=coords_key)
    fuse_multimodal_graph(
        adata,
        alpha_morphology=cfg.morphology.alpha_morphology,
        fusion_mode=cfg.morphology.fusion_mode,
        include_morphometry=cfg.morphology.extract_nuclear_morphometry,
    )
    sc.tl.leiden(adata, key_added=cfg.spatial_statistics.cluster_key, resolution=0.6)

    if run_ablation:
        ablation_df = ablate_morphology_weights(adata, fusion_mode=cfg.morphology.fusion_mode)
        ablation_out = output_path.with_suffix(".ablation.csv")
        ablation_df.to_csv(ablation_out, index=False)
        console.print(f"[cyan]Saved morphology ablation results to {ablation_out}[/cyan]")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_path)
    console.print(f"[bold green]✓ Multimodal fused AnnData written to {output_path}[/bold green]")


@app.command("deconvolve")
def run_deconvolve(
    spatial_h5ad: Path = typer.Option(..., "--spatial", "-s", help="Preprocessed spatial .h5ad."),
    ref_h5ad: Path = typer.Option(..., "--reference", "-r", help="Single-cell reference .h5ad."),
    output_path: Path = typer.Option(..., "--output", "-o", help="Output deconvolved .h5ad."),
    cell_type_col: str = typer.Option("cell_type", "--cell-type-col", help="Reference obs label column."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="YAML config path."),
    allow_fallback: bool = typer.Option(
        True, "--allow-fallback/--strict-r", help="Allow NNLS fallback when Rscript is absent."
    ),
) -> None:
    """Run dual-ecosystem spatial deconvolution (R spacexr RCTD+CSIDE & Python DestVI/NNLS)."""
    cfg = load_config(config_path)
    sp_adata = sc.read_h5ad(spatial_h5ad)
    ref_adata = sc.read_h5ad(ref_h5ad)

    if cfg.deconvolution.method in ("rctd", "both"):
        run_r_rctd_deconvolution(
            sp_adata,
            ref_adata,
            cell_type_col=cell_type_col,
            doublet_mode=cfg.deconvolution.doublet_mode,
            max_cores=cfg.deconvolution.max_cores,
            r_script_path=cfg.deconvolution.r_script_path,
            umi_min=cfg.deconvolution.umi_min,
            cell_min_instance=cfg.deconvolution.cell_min_instance,
            run_cside=cfg.deconvolution.run_cside,
            cside_cell_type_threshold=cfg.deconvolution.cside_cell_type_threshold,
            cside_fdr=cfg.deconvolution.cside_fdr,
            mock_if_missing_r=allow_fallback,
        )

    if cfg.deconvolution.method in ("destvi", "both"):
        run_destvi_deconvolution(
            sp_adata,
            ref_adata,
            cell_type_col=cell_type_col,
            condscvi_epochs=cfg.deconvolution.destvi_condscvi_epochs,
            destvi_epochs=cfg.deconvolution.destvi_epochs,
        )

    if "rctd_cell_weights" in sp_adata.obsm and "destvi_cell_weights" in sp_adata.obsm:
        conc = benchmark_deconvolution_concordance(sp_adata)
        sp_adata.uns["deconvolution_concordance"] = conc
        console.print(
            f"[cyan]Cross-method concordance: Pearson r={conc['mean_pearson_r']:.3f}, "
            f"JSD={conc['mean_js_distance']:.3f}[/cyan]"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sp_adata.write_h5ad(output_path)
    console.print(f"[bold green]✓ Deconvolved spatial AnnData written to {output_path}[/bold green]")


@app.command("spatial-stats")
def run_spatial_stats(
    input_h5ad: Path = typer.Option(..., "--input", "-i", help="Spatial .h5ad input path."),
    output_dir: Path = typer.Option(..., "--outdir", "-o", help="Output directory for stats & AnnData."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="YAML config path."),
) -> None:
    """Run Squidpy neighbor graph, niche enrichment, Ripley's L(r), Lig-Rec, and Hotspot DANB."""
    cfg = load_config(config_path)
    adata = sc.read_h5ad(input_h5ad)
    output_dir.mkdir(parents=True, exist_ok=True)

    build_spatial_neighborhood_graph(adata, config=cfg.spatial_statistics)
    compute_niche_enrichment(
        adata,
        cluster_key=cfg.spatial_statistics.cluster_key,
        n_perms=cfg.spatial_statistics.n_perms,
    )
    moran_df = compute_spatial_autocorrelation(adata, mode="moran", n_perms=100)
    moran_df.to_csv(output_dir / "moran_autocorrelation.csv")

    ripley_df = compute_ripley_statistics(adata, cluster_key=cfg.spatial_statistics.cluster_key)
    ripley_df.to_csv(output_dir / "ripley_l_statistics.csv", index=False)

    ligrec_df = compute_spatial_ligrec(
        adata,
        cluster_key=cfg.spatial_statistics.cluster_key,
        n_perms=min(200, cfg.spatial_statistics.n_perms),
    )
    ligrec_df.to_csv(output_dir / "spatial_ligrec.csv", index=False)

    hs_df = find_hotspot_gene_modules(adata, config=cfg.spatial_statistics.hotspot)
    if hs_df is not None:
        hs_df.to_csv(output_dir / "hotspot_danb_modules.csv")

    adata.write_h5ad(output_dir / "spatial_analyzed.h5ad")
    console.print(f"[bold green]✓ Spatial statistics deliverables written to {output_dir}[/bold green]")


@app.command("proteomics")
def run_proteomics(
    input_h5ad: Path = typer.Option(..., "--input", "-i", help="Multiplexed proteomics .h5ad."),
    output_path: Path = typer.Option(..., "--output", "-o", help="Processed proteomics .h5ad."),
    cell_type_col: str = typer.Option("cell_type", "--cell-type-col", help="Phenotype column."),
    config_path: Path | None = typer.Option(None, "--config", "-c", help="YAML config path."),
) -> None:
    """Normalize CODEX/MIBI spatial proteomics (arcsinh + Z-clip) and identify Cellular Neighborhoods."""
    cfg = load_config(config_path)
    prot_adata = ad.read_h5ad(input_h5ad)
    processed = run_proteomics_pipeline(prot_adata, config=cfg.proteomics, cell_type_col=cell_type_col)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.write_h5ad(output_path)
    summary = {
        "n_cells": int(processed.n_obs),
        "n_markers": int(processed.n_vars),
        "n_cns": int(processed.obs["cellular_neighborhood"].nunique())
        if "cellular_neighborhood" in processed.obs
        else 0,
    }
    console.print(f"[bold green]✓ Proteomics pipeline complete: {json.dumps(summary)}[/bold green]")


@app.command("info")
def show_info() -> None:
    """Display system environment and package metadata."""
    import importlib.metadata

    import torch

    console.print("[bold yellow]spatial-microenvironment-profiler System Info[/bold yellow]")
    console.print(f"Version: {__version__}")
    console.print(f"Scanpy: {importlib.metadata.version('scanpy')}")
    console.print(f"Squidpy: {importlib.metadata.version('squidpy')}")
    console.print(f"AnnData: {importlib.metadata.version('anndata')}")
    console.print(f"PyTorch: {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    console.print(
        f"Rscript on PATH: {'✓ YES' if is_rscript_available() else '✗ NO (run inside Docker for RCTD+CSIDE)'}"
    )


if __name__ == "__main__":
    app()
