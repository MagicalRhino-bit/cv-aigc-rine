import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionModel, logging as hf_logging
hf_logging.set_verbosity_error()


class RINEModel(nn.Module):
    """RINE (ECCV 2024) architecture:
    - Frozen CLIP ViT-L/14 vision backbone (eval mode, no_grad + bf16 autocast)
    - Extracts CLS tokens from all 24 Transformer layers: (B, 24, 1024)
    - TIE (Trainable Importance Estimator) adaptive multi-layer fusion:
        Linear(1024, 256) + ReLU + Dropout(0.2)
        Softmax(alpha) weighted sum across 24 layers -> (B, 256)
        Linear(256, 256) + ReLU + Dropout(0.2)
        Branch 1: Linear(256, 1) -> binary logit
        Branch 2: L2-normalized (B, 256) features -> Supervised Contrastive Loss
    """

    def __init__(
        self,
        backbone_name: str = "openai/clip-vit-large-patch14",
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = CLIPVisionModel.from_pretrained(backbone_name)

        # Completely freeze backbone parameters and lock eval mode
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        self.num_layers = self.backbone.config.num_hidden_layers  # 24 for ViT-L/14
        self.embed_dim = self.backbone.config.hidden_size  # 1024 for ViT-L/14

        # Trainable TIE & dual-branch head
        self.proj1 = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.alpha = nn.Parameter(torch.zeros(self.num_layers))
        self.proj2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        # Always keep frozen CLIP backbone in eval mode
        self.backbone.eval()
        return self

    def get_layer_weights(self) -> torch.Tensor:
        return F.softmax(self.alpha, dim=0)

    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Extract 24-layer CLS tokens with frozen backbone in no_grad + bf16 autocast
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                outputs = self.backbone(
                    pixel_values=pixel_values,
                    output_hidden_states=True,
                )
                # hidden_states[0] is patch+pos embeddings; [1:25] are the 24 Transformer layers
                cls_tokens = torch.stack(
                    [h[:, 0, :] for h in outputs.hidden_states[1:]], dim=1
                )  # (B, 24, 1024)

        # Cast to fp32 for numerically stable TIE fusion, classification, and SupCon
        x = cls_tokens.float()
        x = self.proj1(x)  # (B, 24, 256)

        layer_weights = F.softmax(self.alpha, dim=0)  # (24,)
        fused = torch.einsum("bld,l->bd", x, layer_weights)  # (B, 256)

        feat = self.proj2(fused)  # (B, 256)
        logits = self.classifier(feat).squeeze(-1)  # (B,)
        norm_feat = F.normalize(feat, p=2, dim=-1)  # (B, 256)
        return logits, norm_feat

    def head_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "proj1": self.proj1.state_dict(),
            "alpha": self.alpha.detach().cpu(),
            "proj2": self.proj2.state_dict(),
            "classifier": self.classifier.state_dict(),
        }

    def load_head_state_dict(self, state: Dict[str, torch.Tensor]):
        self.proj1.load_state_dict(state["proj1"])
        with torch.no_grad():
            self.alpha.copy_(state["alpha"].to(self.alpha.device))
        self.proj2.load_state_dict(state["proj2"])
        self.classifier.load_state_dict(state["classifier"])


class SupervisedContrastiveLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., NeurIPS 2020) for L2-normalized embeddings."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        batch_size = features.shape[0]
        if batch_size <= 1:
            return features.new_tensor(0.0)

        labels = labels.contiguous().view(-1, 1)
        # Positive pair mask (same label, excluding self)
        pos_mask = torch.eq(labels, labels.T).float().to(device)
        logits_mask = 1.0 - torch.eye(batch_size, device=device)
        pos_mask = pos_mask * logits_mask

        # Cosine similarity scaled by temperature
        sim = torch.matmul(features, features.T) / self.temperature
        # Mask self-contrast out before max subtraction
        sim_masked = sim.masked_fill(logits_mask == 0, float("-inf"))
        sim_max, _ = torch.max(sim_masked, dim=1, keepdim=True)
        logits = sim - sim_max.detach()

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        pos_count = pos_mask.sum(dim=1)
        valid = pos_count > 0
        if not torch.any(valid):
            return features.new_tensor(0.0)

        mean_log_prob_pos = (pos_mask[valid] * log_prob[valid]).sum(dim=1) / pos_count[valid]
        return -mean_log_prob_pos.mean()


def compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Exact binary classification metrics (ACC, AP, ROC-AUC, Real_ACC, Fake_ACC)
    implemented in pure NumPy, matching scikit-learn's average_precision_score and roc_auc_score.
    """
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_prob = np.asarray(y_prob, dtype=np.float64).ravel()

    y_pred = (y_prob >= 0.5).astype(np.int64)
    acc = float(np.mean(y_pred == y_true))

    real_mask = y_true == 0
    fake_mask = y_true == 1
    real_acc = float(np.mean(y_pred[real_mask] == 0)) if np.any(real_mask) else float("nan")
    fake_acc = float(np.mean(y_pred[fake_mask] == 1)) if np.any(fake_mask) else float("nan")

    # Need both classes present for AP and ROC-AUC
    n_pos = int(np.sum(fake_mask))
    n_neg = int(np.sum(real_mask))
    if n_pos == 0 or n_neg == 0:
        return {
            "acc": acc,
            "ap": float("nan"),
            "roc_auc": float("nan"),
            "real_acc": real_acc,
            "fake_acc": fake_acc,
        }

    desc_idx = np.argsort(y_prob, kind="mergesort")[::-1]
    y_score_sorted = y_prob[desc_idx]
    y_true_sorted = y_true[desc_idx]

    distinct_idx = np.where(np.diff(y_score_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_true_sorted.size - 1]

    tps = np.cumsum(y_true_sorted)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs - tps).astype(np.float64)

    # Exact sklearn average_precision_score: sum((R_n - R_{n-1}) * P_n)
    precision = tps / (tps + fps)
    recall = tps / float(n_pos)
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

    # Exact sklearn roc_auc_score (trapezoidal area over distinct thresholds)
    tpr = np.r_[0.0, tps / float(n_pos)]
    fpr = np.r_[0.0, fps / float(n_neg)]
    roc_auc = float(np.trapz(tpr, fpr))

    return {
        "acc": acc,
        "ap": ap,
        "roc_auc": roc_auc,
        "real_acc": real_acc,
        "fake_acc": fake_acc,
    }
