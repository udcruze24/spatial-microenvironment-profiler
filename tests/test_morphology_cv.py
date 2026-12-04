"""Unit tests for PyTorch histology patch extraction and morphology fusion."""

import anndata as ad
import numpy as np
import torch

from spatial_profiler.config import MorphologyConfig
from spatial_profiler.morphology_cv import (
    MorphologyEncoder,
    SpotPatchDataset,
    extract_morphology_embeddings,
    fuse_multimodal_graph,
)


def test_spot_patch_dataset():
    """Verify spot patch extraction handles bounds and returns tensor of correct shape."""
    img = np.random.randint(0, 255, size=(300, 300, 3), dtype=np.uint8)
    coords = np.array([[50, 50], [150, 150], [290, 290]])  # includes boundary spot

    dataset = SpotPatchDataset(image=img, spatial_coords=coords, patch_size=64)
    assert len(dataset) == 3

    patch0 = dataset[0]
    assert isinstance(patch0, torch.Tensor)
    assert patch0.shape == (3, 64, 64)

    # Boundary patch
    patch_boundary = dataset[2]
    assert patch_boundary.shape == (3, 64, 64)


def test_morphology_encoder():
    """Verify forward pass of feature extractor without classification head."""
    encoder = MorphologyEncoder(backbone="resnet18", pretrained=False)
    x = torch.randn(2, 3, 64, 64)
    out = encoder(x)
    assert out.shape == (2, 512)


def test_extract_morphology_embeddings(synthetic_visium_adata: ad.AnnData):
    """Verify deep embedding extraction and PCA dimensionality reduction."""
    adata = synthetic_visium_adata[:30].copy()  # Subset for fast test
    image = adata.uns["spatial"]["sample_stub"]["images"]["hires"]

    config = MorphologyConfig(
        patch_size=64,
        backbone="resnet18",
        pretrained=False,
        batch_size=16,
        pca_components=8,
    )

    pca_feats = extract_morphology_embeddings(adata, image=image, config=config, device="cpu")

    assert pca_feats.shape == (30, 8)
    assert "X_morphology_pca" in adata.obsm
    assert "X_morphology_raw" in adata.obsm
    assert adata.obsm["X_morphology_raw"].shape == (30, 512)


def test_fuse_multimodal_graph(synthetic_visium_adata: ad.AnnData):
    """Verify multimodal fusion constructs joint latent space and neighbor graph."""
    adata = synthetic_visium_adata[:30].copy()

    # Mock RNA PCA and Morphology PCA
    np.random.seed(42)
    adata.obsm["X_pca"] = np.random.randn(30, 10).astype(np.float32)
    adata.obsm["X_morphology_pca"] = np.random.randn(30, 8).astype(np.float32)

    fused_adata = fuse_multimodal_graph(adata, alpha_morphology=0.35, n_neighbors=5)

    assert "X_fused" in fused_adata.obsm
    assert fused_adata.obsm["X_fused"].shape == (30, 18)
    assert "connectivities" in fused_adata.obsp
    assert "X_umap" in fused_adata.obsm


def test_macenko_morphometry_vit_and_ablation(synthetic_visium_adata: ad.AnnData):
    """Verify Macenko normalization, nuclear morphometry, ViT encoder, gated fusion, and ablation."""
    from spatial_profiler.morphology_cv import (
        ablate_morphology_weights,
        extract_morphometry_table,
        extract_nuclear_morphometry,
        macenko_stain_normalize,
    )

    # Create a synthetic purple-pink H&E-like patch with dark nuclear blobs on pink stroma
    rng = np.random.default_rng(11)
    tile = np.full((128, 128, 3), [225, 180, 205], dtype=np.uint8)
    tile[20:40, 20:40] = [65, 45, 110]
    tile[70:92, 65:88] = [55, 40, 105]
    tile += rng.integers(0, 8, size=tile.shape, dtype=np.uint8)

    norm_tile = macenko_stain_normalize(tile)
    assert norm_tile.shape == tile.shape
    assert norm_tile.dtype == np.uint8

    morph_metrics = extract_nuclear_morphometry(tile)
    assert morph_metrics["nuclei_count"] >= 2.0
    assert morph_metrics["mean_nuclear_area_px"] > 50.0

    vit = MorphologyEncoder(backbone="vit_base_patch16_224", pretrained=False)
    vit_out = vit(torch.randn(2, 3, 64, 64))
    assert vit_out.shape == (2, 768)

    adata = synthetic_visium_adata[:30].copy()
    np.random.seed(42)
    adata.obsm["X_pca"] = np.random.randn(30, 10).astype(np.float32)
    adata.obsm["X_morphology_pca"] = np.random.randn(30, 8).astype(np.float32)
    extract_morphometry_table(adata, image=tile, patch_size=32)
    assert "X_morphometry" in adata.obsm

    fused = fuse_multimodal_graph(
        adata, alpha_morphology=0.35, n_neighbors=5, fusion_mode="gated", include_morphometry=True
    )
    assert fused.obsm["X_fused"].shape == (30, 23)
    assert "morphology_gate_weight" in fused.obs

    ablation_df = ablate_morphology_weights(adata, alphas=(0.0, 0.35, 1.0), n_neighbors=5)
    assert len(ablation_df) == 3
    assert "spatial_continuity" in ablation_df.columns
