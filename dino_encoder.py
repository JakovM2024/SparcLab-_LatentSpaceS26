"""Frozen DINOv2 encoder for the latent safety pipeline.

Wraps a DINOv2 ViT-S/14 (21M params, 384-d output) loaded via torch.hub. The encoder
is completely frozen — no gradients, no fine-tuning. For the pendulum we mean-pool the
256 patch tokens into a single 384-d vector (Phase 1A). Token-level output (Phase 1B)
is available but not used yet.

The same encoder works for sim renders AND real camera images: that's the whole point of
using a foundation model. Switching from sim to hardware = changing the camera, not the encoder.

Usage:
    encoder = DinoEncoder(device="cuda")   # loads weights on first call
    z = encoder(obs)                        # obs: (B, H, W, 3) uint8 → (B, 384)
    z = encoder.encode_tokens(obs)          # → (B, 256, 384) patch tokens (Phase 1B)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DINO_EMBED_DIM = 384       # ViT-S output dimension
DINO_INPUT_SIZE = 224       # expected by ViT-S/14 (224 / 14 = 16 patches per side = 256 tokens)
DINO_MODEL_NAME = "dinov2_vits14"

# ImageNet normalization expected by DINOv2
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DinoEncoder(nn.Module):
    """Frozen DINOv2 ViT-S/14 → mean-pooled 384-d vector.

    Input:  (B, H, W, 3) uint8 images (any resolution; resized to 224x224 internally).
    Output: (B, 384) latent vectors.
    """

    def __init__(self, device="cpu"):
        super().__init__()
        self.register_buffer("img_mean", _MEAN.clone())
        self.register_buffer("img_std", _STD.clone())
        self.vit = torch.hub.load("facebookresearch/dinov2", DINO_MODEL_NAME, trust_repo=True)
        self.vit.eval()
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.to(device)

    @property
    def embed_dim(self):
        return DINO_EMBED_DIM

    def _preprocess(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, H, W, 3) uint8 → (B, 3, 224, 224) normalized float."""
        x = obs.permute(0, 3, 1, 2).float() / 255.0        # (B, 3, H, W)
        x = F.interpolate(x, size=(DINO_INPUT_SIZE, DINO_INPUT_SIZE),
                          mode="bilinear", align_corners=False)
        return (x - self.img_mean) / self.img_std

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, H, W, 3) uint8 → (B, 384) mean-pooled patch features."""
        x = self._preprocess(obs.to(self.img_mean.device))
        out = self.vit.forward_features(x)
        return out["x_norm_patchtokens"].mean(dim=1)         # (B, 384)

    @torch.no_grad()
    def encode_tokens(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, H, W, 3) uint8 → (B, 256, 384) patch tokens (for Phase 1B / DINO-WM)."""
        x = self._preprocess(obs.to(self.img_mean.device))
        out = self.vit.forward_features(x)
        return out["x_norm_patchtokens"]                     # (B, 256, 384)


class PCAProjector(nn.Module):
    """Projects high-dimensional features to a lower dimension via PCA.

    Saved by fit_pca.py, loaded here for use in training and inference.
    """

    def __init__(self, mean, components):
        super().__init__()
        self.register_buffer("mean", mean)                # (D,)
        self.register_buffer("components", components)    # (d, D) where d < D

    @property
    def out_dim(self):
        return self.components.shape[0]

    def forward(self, z):
        return (z - self.mean) @ self.components.T

    @staticmethod
    def load(path, device="cpu"):
        data = torch.load(path, weights_only=True, map_location=device)
        proj = PCAProjector(data["mean"], data["components"])
        return proj.to(device).eval()
