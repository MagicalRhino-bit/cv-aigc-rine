import os
import sys
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionModel, logging as hf_logging

hf_logging.set_verbosity_error()

# Reuse shared utilities from baseline directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dataset import CLIP_MEAN, CLIP_STD
from model import SupervisedContrastiveLoss, compute_binary_metrics


class SRMHighPassFilter(nn.Module):
    """Fixed classic Spatial High-Pass / Steganalysis Rich Model (SRM) filter bank.

    Demonstrates traditional Computer Vision linear spatial filtering:
      - Filter 0: 2nd-order discrete 2D Laplacian (isotropic edge/high-frequency detector)
      - Filter 1: 3x3 SRM square residual filter
      - Filter 2: 5x5 3rd-order SRM residual filter (suppresses smooth semantic content)
    """

    def __init__(self, truncate: float = 3.0):
        super().__init__()
        self.truncate = truncate

        k0 = np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0],
                [0, 1, -4, 1, 0],
                [0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        ) / 4.0

        k1 = np.array(
            [
                [0, 0, 0, 0, 0],
                [0, -1, 2, -1, 0],
                [0, 2, -4, 2, 0],
                [0, -1, 2, -1, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        ) / 4.0

        k2 = np.array(
            [
                [-1, 2, -2, 2, -1],
                [2, -6, 8, -6, 2],
                [-2, 8, -12, 8, -2],
                [2, -6, 8, -6, 2],
                [-1, 2, -2, 2, -1],
            ],
            dtype=np.float32,
        ) / 12.0

        kernels = np.stack([k0, k1, k2], axis=0)[:, None, :, :]  # (3, 1, 5, 5)
        self.register_buffer("kernels", torch.from_numpy(kernels))
        self.register_buffer("clip_mean", torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("clip_std", torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("rgb_to_y", torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # Recover [0, 255] physical luminance from CLIP-normalized RGB
        img = (pixel_values.float() * self.clip_std + self.clip_mean).clamp(0.0, 1.0)
        lum = (img * self.rgb_to_y).sum(dim=1, keepdim=True) * 255.0  # (B, 1, H, W)
        # Apply fixed zero-DC high-pass filters with reflect padding
        lum_pad = F.pad(lum, (2, 2, 2, 2), mode="reflect")
        res = F.conv2d(lum_pad, self.kernels)  # (B, 3, H, W)
        # Standard SRM truncation T=3 normalizes subtle forensic residuals into [-1, 1]
        res = torch.clamp(res, -self.truncate, self.truncate) / self.truncate
        return res


class LightSRMEncoder(nn.Module):
    """Lightweight 3-stage CNN encoder for 3-channel SRM high-pass residual maps."""

    def __init__(self, out_dim: int = 256, dropout: float = 0.35):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(256, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, srm_res: torch.Tensor) -> torch.Tensor:
        feat_map = self.conv(srm_res)  # (B, 128, 28, 28)
        avg_p = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(feat_map, 1).flatten(1)
        return self.head(torch.cat([avg_p, max_p], dim=1))  # (B, 256)


class RINE_CV_Model(nn.Module):
    """RINE-CV: Computer Vision Course Enhanced RINE Architecture.

    Extends baseline RINE (frozen CLIP ViT-L/14 + 24-layer TIE) with three CV pillars:
      1. Feature Manifold Alignment: per-layer LayerNorm(1024) + fast-lr alpha
      2. Local Spatial Texture & Interpretability: 16x16 ViT Spatial Patch Attention Pooling
      3. Traditional High-Pass Filtering: Fixed SRM 5x5 residual filter bank + lightweight CNN
         with learnable residual gated fusion & training modality dropout.
    """

    def __init__(
        self,
        backbone_name: str = "openai/clip-vit-large-patch14",
        hidden_dim: int = 256,
        dropout: float = 0.3,
        srm_drop_prob: float = 0.25,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.srm_drop_prob = srm_drop_prob

        self.backbone = CLIPVisionModel.from_pretrained(backbone_name)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        self.num_layers = self.backbone.config.num_hidden_layers  # 24
        self.embed_dim = self.backbone.config.hidden_size  # 1024

        # 1. Per-layer normalized multi-layer CLS TIE
        self.cls_ln = nn.LayerNorm(self.embed_dim)
        self.proj1 = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.alpha = nn.Parameter(torch.zeros(self.num_layers))

        # 2. 16x16 Spatial Patch Attention branch (local texture + interpretable saliency)
        self.patch_ln = nn.LayerNorm(self.embed_dim)
        self.patch_attn = nn.Sequential(
            nn.Linear(self.embed_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        self.patch_proj = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # 3. Classic SRM Fixed High-Pass Residual Filter + Lightweight CNN
        self.srm_filter = SRMHighPassFilter(truncate=3.0)
        self.srm_encoder = LightSRMEncoder(out_dim=hidden_dim, dropout=dropout + 0.05)

        # Conservative residual fusion gates (initialized so CLIP TIE stays primary)
        self.gate_patch = nn.Parameter(torch.tensor(-1.0))  # sigmoid(-1.0) ~ 0.27
        self.gate_srm = nn.Parameter(torch.tensor(-2.0))    # sigmoid(-2.0) ~ 0.12

        # Final dual-branch head (classification + L2-normalized SupCon embedding)
        self.proj2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def get_layer_weights(self) -> torch.Tensor:
        return F.softmax(self.alpha, dim=0)

    def get_gate_values(self) -> Tuple[float, float]:
        return (
            float(torch.sigmoid(self.gate_patch).item()),
            float(torch.sigmoid(self.gate_srm).item()),
        )

    def forward(self, pixel_values: torch.Tensor, return_extras: bool = False):
        # Frozen CLIP ViT-L/14 feature extraction in no_grad + bf16 autocast
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                outputs = self.backbone(
                    pixel_values=pixel_values,
                    output_hidden_states=True,
                )
                hidden_states = outputs.hidden_states[1:]  # 24 layers, each (B, 257, 1024)
                cls_tokens = torch.stack([h[:, 0, :] for h in hidden_states], dim=1)  # (B, 24, 1024)

        layer_weights = F.softmax(self.alpha, dim=0)  # (24,)

        # Branch A: Per-layer normalized CLS TIE fusion
        cls_x = self.proj1(self.cls_ln(cls_tokens.float()))  # (B, 24, 256)
        cls_fused = torch.einsum("bld,l->bd", cls_x, layer_weights)  # (B, 256)

        # Branch B: Memory-efficient depth-weighted 16x16 Spatial Patch Attention
        patch_fused = None
        for l, h in enumerate(hidden_states):
            w_l = layer_weights[l]
            p_l = h[:, 1:, :].float()
            patch_fused = (w_l * p_l) if patch_fused is None else (patch_fused + w_l * p_l)

        patch_norm = self.patch_ln(patch_fused)  # (B, 256, 1024)
        attn_logits = self.patch_attn(patch_norm).squeeze(-1)  # (B, 256)
        attn_weights = F.softmax(attn_logits, dim=-1)  # (B, 256)
        patch_vec = torch.einsum("bn,bnd->bd", attn_weights, patch_norm)  # (B, 1024)
        patch_feat = self.patch_proj(patch_vec)  # (B, 256)

        # Branch C: Fixed SRM High-Pass Residual CNN
        srm_res = self.srm_filter(pixel_values)  # (B, 3, 224, 224)
        srm_feat = self.srm_encoder(srm_res)     # (B, 256)
        if self.training and self.srm_drop_prob > 0.0:
            keep = (torch.rand(srm_feat.size(0), 1, device=srm_feat.device) > self.srm_drop_prob).float()
            srm_feat = srm_feat * keep / (1.0 - self.srm_drop_prob)

        # Learnable gated residual fusion
        g_patch = torch.sigmoid(self.gate_patch)
        g_srm = torch.sigmoid(self.gate_srm)
        fused = cls_fused + g_patch * patch_feat + g_srm * srm_feat

        feat = self.proj2(fused)  # (B, 256)
        logits = self.classifier(feat).squeeze(-1)  # (B,)
        norm_feat = F.normalize(feat, p=2, dim=-1)  # (B, 256)

        if return_extras:
            extras = {
                "attn_map": attn_weights.view(-1, 16, 16).detach(),
                "srm_res": srm_res.detach(),
                "gate_patch": float(g_patch.item()),
                "gate_srm": float(g_srm.item()),
            }
            return logits, norm_feat, extras
        return logits, norm_feat

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("backbone.")
        }

    def load_trainable_state_dict(self, state: Dict[str, torch.Tensor]):
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad_missing = [k for k in missing if not k.startswith("backbone.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={bad_missing}, unexpected={unexpected}")
