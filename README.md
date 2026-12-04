# spatial-microenvironment-profiler
<p align="left">
  <strong>End-to-End Spatial Transcriptomics (Visium HD), Multiplexed Proteomics & Deep Morphological Phenotyping Pipeline</strong><br>
  Developed by <a href="https://github.com/udcruze24">Udit Choudhary</a> &nbsp;|&nbsp;
  Boston, MA &nbsp;|&nbsp;
  <a href="mailto:choudhary.udit@outlook.com">choudhary.udit@outlook.com</a>
</p>

[![CI](https://github.com/udcruze24/spatial-microenvironment-profiler/actions/workflows/ci.yml/badge.svg)](https://github.com/udcruze24/spatial-microenvironment-profiler/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scanpy](https://img.shields.io/badge/scverse-Scanpy%20%7C%20Squidpy-276DC3?style=flat-square)](https://scanpy.scverse.org/)
[![Bioconductor](https://img.shields.io/badge/Bioconductor-spacexr%20(RCTD%20%2B%20CSIDE)-8A2BE2?style=flat-square)](https://bioconductor.org/packages/release/bioc/html/spacexr.html)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](https://opensource.org/licenses/MIT)

---

## 1. Executive Summary

Spatial transcriptomics platforms—such as **10x Genomics Visium** and subcellular **Visium HD**—capture localized gene expression in tandem with high-resolution histology. Extracting biologically sound target hypotheses requires solving four analytical challenges:
1. **Multi-resolution count sparsity & ambient bleed-through** (`8 µm` vs. `16 µm` bins) while preserving raw integer counts (`adata.layers["counts"]`) for count-based probabilistic models.
2. **Stain-normalized histology integration**, fusing deep visual embeddings (`ResNet18`/`ResNet50`/`ViT-B/16`) and interpretable hematoxylin nuclear morphometry with transcriptomics.
3. **Cross-ecosystem deconvolution & spatial differential expression**, safely bridging Python (`CondSCVI`/`DestVI`, `NNLS`, `Poisson-MLE`) and Bioconductor R (`spacexr` `RCTD` + `CSIDE`) via zero-copy `MatrixMarket` / `Apache Parquet` subprocess IPC.
4. **Multiplexed spatial proteomics & point-process statistics**, uniting CODEX/MIBI Cellular Neighborhoods with Visium niches, Ripley's $L(r)-r$, spatially constrained ligand–receptor testing, and Depth-Adjusted Negative Binomial (`DANB`) gene modules.

`spatial-microenvironment-profiler` delivers a modular, tested, containerized framework addressing each layer:
- **Visium HD Ingestion & Adaptive QC (`qc_preprocess.py`):** Native `feature_slice.h5` loader (`8 µm` and `16 µm`), CytAssist affine pixel/BigTIFF mapping, probe-set QC annotation, out-of-tissue ambient estimation, adaptive MAD outlier filtering, and Analytic Pearson Residuals normalization.
- **Pathology CV & Nuclear Morphometry (`morphology_cv.py`):** Macenko H&E stain normalization, Otsu/regionprops nuclear density/area-CV/eccentricity/stroma extraction, PyTorch `ResNet`/`ViT` embeddings, gated multimodal fusion, and $\alpha$-ablation sweeps.
- **Multiplexed Spatial Proteomics (`proteomics_spatial.py`):** NNLS fluorescence spillover compensation, `arcsinh` variance stabilization, Z-score clipping, $k$-NN Cellular Neighborhood (`CN`) clustering, and cross-modality niche alignment.
- **Dual-Ecosystem Deconvolution (`r_bridge.py`, `deconvolution_destvi.py`, `run_rctd_cside.R`):** Decoupled R `spacexr` (`RCTD` weights, spot reliability classes, and `CSIDE` cell-type spatial DE) paired with Python `CondSCVI`/`DestVI` (plus `NNLS` and `Poisson-MLE` simplex engines), Shannon spot entropy, and Aitchison CLR concordance.
- **Spatial Point-Process, Lig–Rec & `Hotspot` (`spatial_statistics.py`):** Hexagonal/generic neighbor graphs, permutation neighborhood enrichment, Moran's $I$ & Bivariate Moran's $I_{xy}$, Besag Ripley's $L(r)-r$, spatially adjacent ligand–receptor testing, invasive-margin gradients, native `DANB` gene modules, and coordinate-permutation FDR calibration.

---

## 2. Architecture & Pipeline Workflow

```mermaid
flowchart TD
    subgraph INGESTION["1. Visium HD & Proteomics Ingestion"]
        A["10x Visium HD CRC\n(feature_slice.h5 + BigTIFF + Alignment JSON + Probe CSV)"] --> B["Adaptive MAD QC & Ambient Check\nPreserve layers['counts'] + Pearson Residuals"]
        PROT["CODEX / MIBI Spatial Proteomics"] --> PR["NNLS Spillover + Arcsinh + Cellular Neighborhoods"]
    end

    subgraph MULTIMODAL["2. Macenko Stain-Norm Pathology CV"]
        A --> H["Macenko Stain Normalization\n(224x224 px Full-Res BigTIFF Tiles)"]
        H --> M["Hematoxylin Nuclear Morphometry\n(Density, Area CV, Eccentricity, Stroma)"]
        H --> I["PyTorch Backbone\n(ResNet18 / ResNet50 / ViT-B/16)"]
        B & M & I --> K["Gated Multimodal Fusion & α-Ablation\nadata.obsm['X_fused']"]
    end

    subgraph DECONVOLUTION["3. Decoupled R & Python Deconvolution"]
        B --> L["Temp IPC Staging (.mtx + .parquet)"]
        L --> N["Rscript run_rctd_cside.R\nspacexr RCTD + Spot Classes + CSIDE Spatial DE"]
        B --> DV["Python DestVI / Poisson-MLE / NNLS\n+ Aitchison CLR & Shannon Entropy"]
    end

    subgraph DISCOVERY["4. Microenvironment Discovery"]
        K & N & DV --> Q["Leiden Spatial Niches & Enrichment"]
        Q --> R["Ripley L(r)-r, Spatial Lig-Rec & Margin Gradients"]
        B --> S["Hotspot DANB Gene Modules\n+ Permutation Null FDR Calibration"]
        R & S & PR --> T["Empirical Benchmark Metrics & Figures"]
    end
```

---

## 3. Empirical Visium HD Human CRC Results

Executed directly on the downloaded **10x Genomics Visium HD Human Colorectal Cancer** dataset (`data/input/Visium_HD_Human_Colon_Cancer_feature_slice.h5`, `Visium_HD_Human_Colon_Cancer_tissue_image.btf`, `alignment_file.json`, and `probe_set.csv`) via `scripts/run_visium_hd_crc_benchmark.py` (`benchmark_outputs/visium_hd_crc_metrics.json`):

<p align="center">
  <img src="docs/assets/spatial_niches.png" width="95%" alt="Full-Res H&E Histology, Multimodal Spatial Niches & Nuclear Density"/>
</p>
<p align="center">
  <img src="docs/assets/rctd_deconvolution.png" width="95%" alt="Empirical Lineage Composition & Spot Mixture Entropy"/>
</p>
<p align="center">
  <img src="docs/assets/hotspot_modules.png" width="95%" alt="DANB Hotspot Spatial Co-Expression Modules & Top Moran's I Markers"/>
</p>
<p align="center">
  <img src="docs/assets/morphology_ablation_ripley.png" width="95%" alt="Gated Morphology Ablation & Multi-Scale Ripley's Point-Process Clustering"/>
</p>

| Benchmark Axis | Observed Metric (10x Visium HD CRC ROI) | Interpretation / Details |
| :--- | :--- | :--- |
| **Bin Resolution Scaling** | `8 µm`: `14,641` bins (`31` median UMIs, `88.7%` zeros) vs. `16 µm`: `3,721` bins (`134` median UMIs, `79.5%` zeros) | Matches identical tissue ROI (`1,822` `16 µm` bins retained after adaptive MAD QC) |
| **Full-Res H&E Morphometry** | Mean `37.15` nuclei/tile, `109.25 px` nuclear area, `0.83` eccentricity, `40.1%` eosin stroma | Extracted on `3823 × 3805` cellular-resolution BigTIFF ROI (`Macenko` normalized) |
| **Multimodal Fusion ($\alpha$)** | Spatial Continuity improves **`0.2176` $\rightarrow$ `0.3487` (`+60.2%`)** at $\alpha = 0.35$; Lineage ARI peaks at $\alpha = 0.20$ (`0.2714` vs. `0.2466`) | Gated fusion yields smoother, histologically coherent microenvironments |
| **Cross-Model Deconvolution** | NNLS vs. Poisson-MLE mean Pearson $r = 0.544$ (`B_Plasma` $r = 0.964$, `CAF_Stroma` $r = 0.717$, `Endothelial` $r = 0.708$); mean entropy `0.525 nats` | Captures multi-lineage admixture without single-model bias |
| **Spatial Autocorrelation** | Top 10 markers mean Moran's $I = 0.2843$ (`SPP1` `0.324`, `IGHG1` `0.310`, `POSTN` `0.302`, `VIM` `0.302`, `COL1A2` `0.283`) | Recovers canonical CRC tumor-stroma-TLS architecture |
| **Spatial Lig–Rec Signaling** | `30` significant adjacent interactions (`padj < 0.05`): `TGFB1–TGFBR2` (`Z=7.84`), `COL1A1–ITGB1` (`Z=7.69`), `SPP1–CD44` (`Z=7.20`), `CXCL12–CXCR4` (`Z=5.67`) | Restricted strictly to spatially connected neighborhood edges |
| **DANB Modules & Null Check** | `54` significant genes across `6` co-expression modules; permutation null mean empirical FPR = **`0.0056`** (`max = 0.0139`) | Confirms strict `< 0.05` FDR calibration under coordinate randomization |

---

## 4. Repository Structure

```text
spatial-microenvironment-profiler/
├── .github/workflows/ci.yml           # Automated Ruff + Pytest coverage CI
├── configs/
│   ├── visium_crc_params.yaml         # Production Visium HD CRC & proteomics config
│   └── mini_stub_params.yaml          # Fast CI stub config
├── docker/Dockerfile                  # Multi-stage Python 3.11 + R 4.3 spacexr image
├── docs/assets/                       # Empirical benchmark figures
├── scripts/
│   ├── download_data.py               # Dataset fetcher & mini Visium stub generator
│   ├── run_visium_hd_crc_benchmark.py # Real Visium HD CRC empirical benchmark runner
│   ├── generate_readme_figures.py     # Regenerates empirical docs/assets figures
│   └── r_workers/run_rctd_cside.R     # Standalone R worker for spacexr RCTD + CSIDE
├── src/spatial_profiler/
│   ├── __init__.py                    # Public API exports
│   ├── cli.py                         # Typer CLI (qc, morphology, deconvolve, spatial-stats, proteomics, info)
│   ├── config.py                      # Pydantic v2 validation schemas
│   ├── qc_preprocess.py               # Visium HD feature_slice.h5 loader, MAD QC, Pearson residuals
│   ├── morphology_cv.py               # Macenko norm, nuclear morphometry, ResNet/ViT, gated fusion, ablation
│   ├── proteomics_spatial.py          # Multiplexed CODEX/MIBI arcsinh, NNLS spillover & Cellular Neighborhoods
│   ├── deconvolution_destvi.py        # CondSCVI/DestVI, NNLS, Poisson-MLE & Aitchison CLR concordance
│   ├── r_bridge.py                    # File-backed Python-to-R subprocess bridge
│   └── spatial_statistics.py          # Squidpy graph, Ripley L(r), ligrec, bivariate Moran, DANB Hotspot
└── tests/                             # Unit and CLI end-to-end test suite
```

---

## 5. Quickstart & CLI Usage

```bash
# 1. Local setup & verification
uv pip install -e ".[dev]"
ruff check .
python -m pytest tests/

# 2. CLI subcommands
spatial-profiler info
spatial-profiler qc --input data/visium_crc --output data/qc.h5ad --config configs/visium_crc_params.yaml
spatial-profiler morphology --input data/qc.h5ad --output data/morph.h5ad --ablate
spatial-profiler deconvolve --spatial data/morph.h5ad --reference data/crc_ref.h5ad --output data/deconv.h5ad
spatial-profiler spatial-stats --input data/deconv.h5ad --outdir results/spatial_stats/
spatial-profiler proteomics --input data/codex_crc.h5ad --output results/proteomics_cn.h5ad

# 3. Reproduce real Visium HD CRC empirical benchmark & figures
python scripts/run_visium_hd_crc_benchmark.py
```

---

## 6. License & Citation

Distributed under the **MIT License**.

```bibtex
@software{choudhary2026spatialprofiler,
  author = {Choudhary, Udit},
  title = {spatial-microenvironment-profiler: Spatial Transcriptomics, Proteomics and Deep Morphology Toolkit},
  year = {2026},
  url = {https://github.com/udcruze24/spatial-microenvironment-profiler}
}
```
