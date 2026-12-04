"""PyTorch histology image feature extraction, Macenko normalization, morphometry, and multimodal fusion."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import torch.nn as nn
from PIL import Image
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from torchvision import models, transforms

from spatial_profiler.config import MorphologyConfig

logger = logging.getLogger(__name__)

# Canonical H&E reference stain matrix (Macenko et al., ISBI 2009)
_HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]], dtype=np.float64)
_MAX_C_REF = np.array([1.9705, 1.0308], dtype=np.float64)


def macenko_stain_normalize(
    patch_rgb: np.ndarray,
    io_val: float = 240.0,
    alpha_pct: float = 1.0,
    beta: float = 0.15,
) -> np.ndarray:
    """Normalize H&E brightfield patch staining via Optical Density SVD (Macenko method).

    Gracefully returns the original patch unchanged when tissue foreground pixels are sparse
    (e.g., blank slide border or low-contrast synthetic fixtures).
    """
    img = np.asarray(patch_rgb, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] < 3:
        return np.asarray(patch_rgb, dtype=np.uint8)
    img = img[:, :, :3]
    h, w, _ = img.shape

    od = -np.log10((img.reshape(-1, 3) + 1.0) / io_val)
    od_hat = od[np.all(od > beta, axis=1)]
    if len(od_hat) < 25:
        return np.clip(img, 0, 255).astype(np.uint8)

    try:
        _, eigvecs = np.linalg.eigh(np.cov(od_hat.T))
        v_plane = eigvecs[:, 1:3]
        proj = od_hat @ v_plane
        phi = np.arctan2(proj[:, 1], proj[:, 0])
        min_phi = np.percentile(phi, alpha_pct)
        max_phi = np.percentile(phi, 100.0 - alpha_pct)

        v_min = v_plane @ np.array([np.cos(min_phi), np.sin(min_phi)])
        v_max = v_plane @ np.array([np.cos(max_phi), np.sin(max_phi)])

        if v_min[0] > v_max[0]:
            he = np.column_stack([v_min, v_max])
        else:
            he = np.column_stack([v_max, v_min])

        c_mat, _, _, _ = np.linalg.lstsq(he, od.T, rcond=None)
        max_c = np.percentile(c_mat, 99.0, axis=1)
        max_c = np.where(max_c > 1e-4, max_c, 1.0)
        c_norm = c_mat * (_MAX_C_REF[:, None] / max_c[:, None])

        od_norm = _HE_REF @ c_norm
        rgb_norm = io_val * np.exp(-od_norm * np.log(10.0))
        return np.clip(rgb_norm.T.reshape(h, w, 3), 0, 255).astype(np.uint8)
    except np.linalg.LinAlgError:
        return np.clip(img, 0, 255).astype(np.uint8)


def extract_nuclear_morphometry(patch_rgb: np.ndarray) -> dict[str, float]:
    """Extract interpretable hematoxylin nuclear morphology and eosin stroma metrics from an H&E tile."""
    img = np.asarray(patch_rgb, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] < 3:
        return {
            "nuclei_count": 0.0,
            "mean_nuclear_area_px": 0.0,
            "nuclear_area_cv": 0.0,
            "mean_eccentricity": 0.0,
            "eosin_stroma_fraction": 0.0,
        }

    od = -np.log10((np.clip(img[:, :, :3], 0, 255) + 1.0) / 245.0)
    od_flat = od.reshape(-1, 3)

    # Stain separation onto canonical H&E vectors
    stains, _, _, _ = np.linalg.lstsq(_HE_REF, od_flat.T, rcond=None)
    h_chan = stains[0].reshape(img.shape[0], img.shape[1])
    e_chan = stains[1].reshape(img.shape[0], img.shape[1])

    stroma_mask = (e_chan > 0.15) & (h_chan < np.maximum(0.25, e_chan * 0.85))
    eosin_stroma_fraction = float(np.mean(stroma_mask))

    h_pos = np.clip(h_chan, 0.0, None)
    if float(h_pos.max() - h_pos.min()) < 1e-4:
        return {
            "nuclei_count": 0.0,
            "mean_nuclear_area_px": 0.0,
            "nuclear_area_cv": 0.0,
            "mean_eccentricity": 0.0,
            "eosin_stroma_fraction": eosin_stroma_fraction,
        }

    thresh = threshold_otsu(h_pos)
    nuc_mask = h_pos > max(float(thresh), 0.12)
    labeled = label(nuc_mask)
    props = [p for p in regionprops(labeled) if 8 <= p.area <= 2000]

    if not props:
        return {
            "nuclei_count": 0.0,
            "mean_nuclear_area_px": 0.0,
            "nuclear_area_cv": 0.0,
            "mean_eccentricity": 0.0,
            "eosin_stroma_fraction": eosin_stroma_fraction,
        }

    areas = np.array([float(p.area) for p in props], dtype=np.float64)
    eccs = np.array([float(p.eccentricity) for p in props], dtype=np.float64)
    mean_area = float(np.mean(areas))
    area_cv = float(np.std(areas) / (mean_area + 1e-6))

    return {
        "nuclei_count": float(len(props)),
        "mean_nuclear_area_px": mean_area,
        "nuclear_area_cv": area_cv,
        "mean_eccentricity": float(np.mean(eccs)),
        "eosin_stroma_fraction": eosin_stroma_fraction,
    }


def _crop_spot_patch(image: np.ndarray, cx: int, cy: int, patch_size: int) -> np.ndarray:
    half = patch_size // 2
    h_img, w_img = image.shape[:2]
    x_min = max(0, cx - half)
    x_max = min(w_img, cx + half)
    y_min = max(0, cy - half)
    y_max = min(h_img, cy + half)

    patch = image[y_min:y_max, x_min:x_max]
    if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
        padded = np.zeros((patch_size, patch_size, 3), dtype=image.dtype)
        hp, wp = patch.shape[:2]
        padded[:hp, :wp] = patch[:, :, :3]
        return padded
    return patch[:, :, :3]


class SpotPatchDataset(torch.utils.data.Dataset):
    """PyTorch Dataset extracting square image patches centered on Visium spots."""

    def __init__(
        self,
        image: np.ndarray | Image.Image,
        spatial_coords: np.ndarray,
        patch_size: int = 224,
        transform: transforms.Compose | None = None,
        stain_normalization: str = "none",
    ) -> None:
        self.image = np.array(image)
        self.spatial_coords = spatial_coords
        self.patch_size = patch_size
        self.stain_normalization = stain_normalization

        if transform is None:
            self.transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
        else:
            self.transform = transform

    def __len__(self) -> int:
        return len(self.spatial_coords)

    def __getitem__(self, idx: int) -> torch.Tensor:
        cx, cy = self.spatial_coords[idx]
        patch = _crop_spot_patch(self.image, int(round(cx)), int(round(cy)), self.patch_size)
        if self.stain_normalization == "macenko":
            patch = macenko_stain_normalize(patch)
        pil_patch = Image.fromarray(patch.astype(np.uint8))
        return self.transform(pil_patch)


class MorphologyEncoder(nn.Module):
    """Backbone feature extractor for histological image tiles."""

    def __init__(self, backbone: str = "resnet50", pretrained: bool = True) -> None:
        super().__init__()
        self.backbone_name = backbone

        if backbone == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=weights)
            self.feature_extractor = nn.Sequential(*list(base.children())[:-1], nn.Flatten())
            self.feature_dim = 2048
        elif backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=weights)
            self.feature_extractor = nn.Sequential(*list(base.children())[:-1], nn.Flatten())
            self.feature_dim = 512
        elif backbone == "vit_base_patch16_224":
            weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
            base = models.vit_b_16(weights=weights)
            base.heads = nn.Identity()
            self.feature_extractor = base
            self.feature_dim = 768
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.eval()

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "vit_base_patch16_224" and (x.shape[-2] != 224 or x.shape[-1] != 224):
            x = nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return self.feature_extractor(x)


def extract_morphometry_table(
    adata: ad.AnnData,
    image: np.ndarray | Image.Image,
    patch_size: int = 224,
    coords_key: str = "spatial",
    stain_normalization: str = "none",
) -> pd.DataFrame:
    """Compute interpretable H&E nuclear morphometry covariates for every spatial spot."""
    if coords_key not in adata.obsm:
        raise KeyError(f"adata.obsm['{coords_key}'] is required for morphometry extraction.")

    img_arr = np.asarray(image)
    coords = adata.obsm[coords_key][:, :2]
    records: list[dict[str, float]] = []

    for cx, cy in coords:
        patch = _crop_spot_patch(img_arr, int(round(cx)), int(round(cy)), patch_size)
        if stain_normalization == "macenko":
            patch = macenko_stain_normalize(patch)
        records.append(extract_nuclear_morphometry(patch))

    morph_df = pd.DataFrame(records, index=adata.obs_names)
    adata.obsm["X_morphometry"] = morph_df.to_numpy(dtype=np.float32)
    adata.uns["morphometry_feature_names"] = list(morph_df.columns)
    return morph_df


def extract_morphology_embeddings(
    adata: ad.AnnData,
    image: np.ndarray | Image.Image,
    config: MorphologyConfig | None = None,
    device: str | None = None,
    coords_key: str = "spatial",
) -> np.ndarray:
    """Extract stain-normalized deep CNN/ViT embeddings and optional nuclear morphometry."""
    if config is None:
        config = MorphologyConfig()

    if coords_key not in adata.obsm:
        raise KeyError(f"adata.obsm['{coords_key}'] is required for patch extraction.")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(
        "Extracting morphology features on %s using %s backbone (stain=%s)...",
        device,
        config.backbone,
        config.stain_normalization,
    )

    dataset = SpotPatchDataset(
        image=image,
        spatial_coords=adata.obsm[coords_key][:, :2],
        patch_size=config.patch_size,
        stain_normalization=config.stain_normalization,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )

    encoder = MorphologyEncoder(backbone=config.backbone, pretrained=config.pretrained).to(device)

    all_embeddings: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        feats = encoder(batch).cpu().numpy()
        all_embeddings.append(feats)

    raw_embeddings = np.vstack(all_embeddings)
    adata.obsm["X_morphology_raw"] = raw_embeddings

    n_components = min(config.pca_components, raw_embeddings.shape[0] - 1, raw_embeddings.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    morphology_pca = pca.fit_transform(raw_embeddings)

    adata.obsm["X_morphology_pca"] = morphology_pca
    adata.uns["morphology_pca_variance_ratio"] = pca.explained_variance_ratio_

    if config.extract_nuclear_morphometry:
        extract_morphometry_table(
            adata,
            image=image,
            patch_size=config.patch_size,
            coords_key=coords_key,
            stain_normalization=config.stain_normalization,
        )

    logger.info(
        "Extracted morphology embeddings: %d spots -> %d-d raw -> %d-d PCA",
        adata.n_obs,
        raw_embeddings.shape[1],
        morphology_pca.shape[1],
    )
    return morphology_pca


def fuse_multimodal_graph(
    adata: ad.AnnData,
    alpha_morphology: float = 0.35,
    n_neighbors: int = 15,
    fusion_mode: str = "linear",
    include_morphometry: bool = False,
) -> ad.AnnData:
    """Fuse transcriptomic PCA and morphological image features into a joint latent space."""
    if "X_pca" not in adata.obsm:
        sc.tl.pca(adata, svd_solver="arpack")

    if "X_morphology_pca" not in adata.obsm:
        raise KeyError("obsm['X_morphology_pca'] missing. Run extract_morphology_embeddings first.")

    rna_pca = np.asarray(adata.obsm["X_pca"], dtype=np.float32)
    morph_pca = np.asarray(adata.obsm["X_morphology_pca"], dtype=np.float32)

    rna_norm = rna_pca / (np.linalg.norm(rna_pca, axis=1, keepdims=True) + 1e-8)
    morph_norm = morph_pca / (np.linalg.norm(morph_pca, axis=1, keepdims=True) + 1e-8)

    blocks: list[np.ndarray] = []
    if fusion_mode == "gated":
        # Per-spot adaptive signal-to-noise gate anchored on alpha_morphology prior
        rna_energy = np.linalg.norm(rna_pca, axis=1, keepdims=True)
        morph_energy = np.linalg.norm(morph_pca, axis=1, keepdims=True)
        r_z = rna_energy / (np.median(rna_energy) + 1e-8)
        m_z = morph_energy / (np.median(morph_energy) + 1e-8)
        gate_morph = np.clip(
            alpha_morphology * (m_z / (r_z + m_z + 1e-8) * 2.0),
            0.05,
            0.95,
        )
        gate_rna = 1.0 - gate_morph
        adata.obs["morphology_gate_weight"] = gate_morph.ravel()
        blocks = [gate_rna * rna_norm, gate_morph * morph_norm]
    else:
        w_rna = 1.0 - alpha_morphology
        w_morph = alpha_morphology
        blocks = [w_rna * rna_norm, w_morph * morph_norm]

    if include_morphometry and "X_morphometry" in adata.obsm:
        morphometry = np.asarray(adata.obsm["X_morphometry"], dtype=np.float32)
        m_std = np.std(morphometry, axis=0, keepdims=True)
        m_zscore = (morphometry - np.mean(morphometry, axis=0, keepdims=True)) / np.where(
            m_std > 1e-6, m_std, 1.0
        )
        m_norm = m_zscore / (np.linalg.norm(m_zscore, axis=1, keepdims=True) + 1e-8)
        blocks.append(0.25 * alpha_morphology * m_norm)

    fused_matrix = np.hstack(blocks)
    adata.obsm["X_fused"] = fused_matrix

    sc.pp.neighbors(adata, use_rep="X_fused", n_neighbors=n_neighbors)
    sc.tl.umap(adata)

    logger.info(
        "Constructed multimodal joint graph (mode=%s, alpha=%.2f, latent dim=%d)",
        fusion_mode,
        alpha_morphology,
        fused_matrix.shape[1],
    )
    return adata


def ablate_morphology_weights(
    adata: ad.AnnData,
    alphas: Sequence[float] = (0.0, 0.2, 0.35, 0.5, 0.7, 1.0),
    ground_truth_key: str | None = None,
    n_neighbors: int = 15,
    resolution: float = 0.6,
    fusion_mode: str = "linear",
) -> pd.DataFrame:
    """Benchmark spatial niche separation and spatial continuity across morphology fusion weights."""
    from spatial_profiler.spatial_statistics import build_spatial_neighborhood_graph

    work = adata.copy()
    if "spatial_connectivities" not in work.obsp:
        build_spatial_neighborhood_graph(work)
    sp_adj = work.obsp["spatial_connectivities"]

    rows: list[dict[str, float | str]] = []
    for alpha in alphas:
        fuse_multimodal_graph(
            work,
            alpha_morphology=float(alpha),
            n_neighbors=n_neighbors,
            fusion_mode=fusion_mode,
        )
        cluster_col = f"niche_alpha_{alpha:.2f}"
        sc.tl.leiden(work, resolution=resolution, key_added=cluster_col, random_state=42)
        labels = work.obs[cluster_col].astype(str).to_numpy()

        n_clusters = len(set(labels))
        if n_clusters >= 2 and n_clusters < work.n_obs:
            sil = float(silhouette_score(work.obsm["X_fused"], labels))
        else:
            sil = 0.0

        # Spatial continuity: fraction of spatial neighbor edges sharing identical cluster label
        coo = sp_adj.tocoo()
        if coo.nnz > 0:
            same_label = labels[coo.row] == labels[coo.col]
            spatial_continuity = float(np.mean(same_label))
        else:
            spatial_continuity = 0.0

        rec: dict[str, float | str] = {
            "alpha_morphology": float(alpha),
            "fusion_mode": fusion_mode,
            "n_clusters": float(n_clusters),
            "silhouette_score": round(sil, 4),
            "spatial_continuity": round(spatial_continuity, 4),
        }

        if ground_truth_key and ground_truth_key in work.obs.columns:
            gt = work.obs[ground_truth_key].astype(str).to_numpy()
            rec["ari_vs_truth"] = round(float(adjusted_rand_score(gt, labels)), 4)
            rec["nmi_vs_truth"] = round(float(normalized_mutual_info_score(gt, labels)), 4)

        rows.append(rec)

    return pd.DataFrame(rows)
