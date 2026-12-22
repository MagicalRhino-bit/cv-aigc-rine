import os

# Hard lock strictly to physical GPUs 2 and 3 before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
os.environ.setdefault("HF_HOME", os.path.expanduser("~/cv_aigc_rine/hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import csv
import random
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dataset import (
    FidelityValTransform,
    TEST_BENCHMARK_ROOT,
    scan_image_directory,
    tile_if_small,
)
from model_cv import RINE_CV_Model


def compute_radial_power_spectrum(img_paths: List[str], max_n: int = 200, size: int = 224) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean azimuthally averaged 1D radial log-power spectrum via 2D FFT with Hann window."""
    rng = random.Random(42)
    chosen = list(img_paths)
    rng.shuffle(chosen)
    chosen = chosen[:max_n]

    # Precompute 2D Hann window and radial bin indices
    win_1d = np.hanning(size)
    win_2d = np.outer(win_1d, win_1d).astype(np.float64)
    cy, cx = size // 2, size // 2
    yy, xx = np.indices((size, size))
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_int = np.floor(rr).astype(np.int32)
    max_r = size // 2
    valid = r_int < max_r
    bin_counts = np.bincount(r_int[valid], minlength=max_r).astype(np.float64)

    accum = np.zeros(max_r, dtype=np.float64)
    used = 0
    for p in chosen:
        try:
            with Image.open(p) as im:
                im = tile_if_small(im.convert("RGB"), size)
                w, h = im.size
                left = (w - size) // 2
                top = (h - size) // 2
                crop = im.crop((left, top, left + size, top + size)).convert("L")
                arr = np.asarray(crop, dtype=np.float64) / 255.0
                arr = (arr - arr.mean()) * win_2d
                fft2 = np.fft.fftshift(np.fft.fft2(arr))
                psd = np.log1p(np.abs(fft2) ** 2)
                radial = np.bincount(r_int[valid], weights=psd[valid], minlength=max_r) / np.maximum(bin_counts, 1.0)
                accum += radial
                used += 1
        except Exception:
            continue

    freqs = np.linspace(0.0, 0.5, max_r)
    return freqs, accum / max(1, used)


def plot_fft_analysis(test_root: str, save_path: str):
    """Plot 2D FFT Azimuthal Radial Power Spectrum (Real vs GAN vs Diffusion)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
        }
    )

    def get_paths(gen: str, label: int) -> List[str]:
        samples, _ = scan_image_directory(os.path.join(test_root, gen))
        return [s[0] for s in samples if s[1] == label]

    real_paths = get_paths("progan", 0)[:150] + get_paths("stable_diffusion_v_1_5", 0)[:150]
    progan_fake = get_paths("progan", 1)
    stylegan2_fake = get_paths("stylegan2", 1)
    sd15_fake = get_paths("stable_diffusion_v_1_5", 1)
    sdxl_fake = get_paths("sd_xl", 1)
    dalle2_fake = get_paths("DALLE2", 1)

    freqs, psd_real = compute_radial_power_spectrum(real_paths, max_n=240)
    _, psd_progan = compute_radial_power_spectrum(progan_fake, max_n=200)
    _, psd_sg2 = compute_radial_power_spectrum(stylegan2_fake, max_n=200)
    _, psd_sd15 = compute_radial_power_spectrum(sd15_fake, max_n=200)
    _, psd_sdxl = compute_radial_power_spectrum(sdxl_fake, max_n=200)
    _, psd_dalle = compute_radial_power_spectrum(dalle2_fake, max_n=200)

    psd_gan = 0.5 * (psd_progan + psd_sg2)
    psd_diff = (psd_sd15 + psd_sdxl + psd_dalle) / 3.0

    # Strictly 3 colors: Navy (Real), Terracotta (GAN), Teal (Diffusion)
    c_real, c_gan, c_diff = "#2B4C7E", "#C85A32", "#4FA3A5"

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300)

    # Panel 1: Mean Radial Log-Power Spectrum (skip DC bin 0)
    ax = axes[0]
    ax.plot(freqs[1:], psd_real[1:], color=c_real, linewidth=2.0, label="Real Images")
    ax.plot(freqs[1:], psd_gan[1:], color=c_gan, linewidth=2.0, label="GAN (ProGAN / StyleGAN2)")
    ax.plot(freqs[1:], psd_diff[1:], color=c_diff, linewidth=2.0, label="Diffusion (SD1.5 / SDXL / DALLE2)")
    ax.set_xlabel("Normalized Spatial Frequency (cycles/pixel)", fontsize=10)
    ax.set_ylabel("Mean Log-Power $\\log(1 + |F(r)|^2)$", fontsize=10)
    ax.set_title("2D FFT Azimuthal Radial Power Spectrum", fontsize=11, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)

    # Panel 2: Spectral Residual Delta vs Real (highlights GAN upsampling peaks vs Diffusion roll-off)
    ax2 = axes[1]
    ax2.axhline(0.0, color="#7A869A", linestyle="--", linewidth=0.9)
    ax2.plot(freqs[1:], psd_progan[1:] - psd_real[1:], color=c_gan, linewidth=1.9, linestyle="-", label="ProGAN - Real")
    ax2.plot(freqs[1:], psd_sg2[1:] - psd_real[1:], color=c_gan, linewidth=1.5, linestyle=":", label="StyleGAN2 - Real")
    ax2.plot(freqs[1:], psd_sdxl[1:] - psd_real[1:], color=c_diff, linewidth=1.9, linestyle="-", label="SDXL - Real")
    ax2.plot(freqs[1:], psd_dalle[1:] - psd_real[1:], color=c_real, linewidth=1.6, linestyle="-.", label="DALLE2 - Real")
    ax2.set_xlabel("Normalized Spatial Frequency (cycles/pixel)", fontsize=10)
    ax2.set_ylabel("Spectral Log-Power Shift vs. Real", fontsize=10)
    ax2.set_title("High-Frequency Artifact Signatures by Generator", fontsize=11, fontweight="bold", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(False)
    ax2.legend(frameon=False, loc="upper right", fontsize=8.4, ncol=1)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


@torch.no_grad()
def plot_srm_and_patch_attention(model: RINE_CV_Model, test_root: str, device: torch.device, save_path: str):
    """Visualize classic SRM 5x5 high-pass residual + 16x16 ViT Spatial Patch Attention overlay."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2})
    val_tf = FidelityValTransform(224)

    picks = [
        ("Real (Natural)", os.path.join(test_root, "stable_diffusion_v_1_5"), 0, 12),
        ("ProGAN (Fake)", os.path.join(test_root, "progan"), 1, 25),
        ("SDXL (Fake)", os.path.join(test_root, "sd_xl"), 1, 18),
        ("Midjourney (Fake)", os.path.join(test_root, "Midjourney"), 1, 30),
    ]

    fig, axes = plt.subplots(len(picks), 3, figsize=(8.6, 10.2), dpi=300)
    col_titles = [
        "Input Crop (224x224)",
        "SRM 5x5 High-Pass Residual",
        "ViT 16x16 Patch Attention",
    ]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=10.5, fontweight="bold", pad=8)

    model.eval()
    for r, (label_txt, gen_dir, target_lbl, pick_idx) in enumerate(picks):
        samples, _ = scan_image_directory(gen_dir)
        cand = [s[0] for s in samples if s[1] == target_lbl]
        img_path = cand[min(pick_idx, len(cand) - 1)]

        with Image.open(img_path) as im:
            im = tile_if_small(im.convert("RGB"), 224)
            w, h = im.size
            crop_pil = im.crop(((w - 224) // 2, (h - 224) // 2, (w + 224) // 2, (h + 224) // 2))
            crop_np = np.asarray(crop_pil, dtype=np.float32) / 255.0
            tensor = val_tf(im).unsqueeze(0).to(device)

        logits, _, extras = model(tensor, return_extras=True)
        prob_fake = float(torch.sigmoid(logits).item())

        # SRM 5x5 3rd-order residual (channel 2), scaled cleanly for display
        srm_map = extras["srm_res"][0, 2].cpu().numpy()  # [-1, 1]
        srm_vis = np.clip(np.abs(srm_map), 0.0, 1.0)

        # Upsample 16x16 attention map to 224x224
        attn_16 = extras["attn_map"][0:1, None, :, :]  # (1, 1, 16, 16)
        attn_224 = F.interpolate(attn_16, size=(224, 224), mode="bicubic", align_corners=False)[0, 0].cpu().numpy()
        attn_224 = (attn_224 - attn_224.min()) / (attn_224.max() - attn_224.min() + 1e-8)

        # Col 0: Original crop
        axes[r, 0].imshow(crop_np)
        axes[r, 0].set_ylabel(f"{label_txt}\nP(fake)={prob_fake:.3f}", fontsize=9.2, fontweight="bold", labelpad=6)

        # Col 1: SRM high-pass residual (clean grayscale)
        axes[r, 1].imshow(srm_vis, cmap="gray", vmin=0.0, vmax=0.85)

        # Col 2: Patch Attention Overlay
        axes[r, 2].imshow(crop_np)
        axes[r, 2].imshow(attn_224, cmap="magma", alpha=0.48, vmin=0.0, vmax=1.0)

        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            for sp in axes[r, c].spines.values():
                sp.set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


@torch.no_grad()
def plot_feature_space_and_calibration(
    model: RINE_CV_Model,
    test_root: str,
    base_pred_dir: str,
    v2_pred_dir: str,
    device: torch.device,
    save_path: str,
):
    """2-panel CV Geometry & Calibration diagnostic:
    - Left: 2D PCA of learned 256-d RINE-CV embeddings (Real vs GAN vs Diffusion)
    - Right: Diffusion Fake Score Distribution comparing Baseline RINE vs RINE-CV (threshold=0.5)
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
        }
    )

    val_tf = FidelityValTransform(224)
    rng = random.Random(42)

    def sample_feats(gen_names: List[str], label: int, n_total: int) -> np.ndarray:
        paths = []
        per_gen = max(1, n_total // len(gen_names))
        for g in gen_names:
            samples, _ = scan_image_directory(os.path.join(test_root, g))
            cand = [s[0] for s in samples if s[1] == label]
            rng.shuffle(cand)
            paths.extend(cand[:per_gen])
        feats = []
        batch = []
        for p in paths:
            with Image.open(p) as im:
                batch.append(val_tf(im.convert("RGB")))
            if len(batch) == 64:
                x = torch.stack(batch).to(device)
                _, z = model(x)
                feats.append(z.cpu().numpy())
                batch = []
        if batch:
            x = torch.stack(batch).to(device)
            _, z = model(x)
            feats.append(z.cpu().numpy())
        return np.concatenate(feats, axis=0)

    model.eval()
    f_real = sample_feats(["progan", "stable_diffusion_v_1_5", "sd_xl"], 0, 240)
    f_gan = sample_feats(["progan", "stylegan2", "biggan"], 1, 240)
    f_diff = sample_feats(["stable_diffusion_v_1_5", "sd_xl", "Midjourney", "ADM"], 1, 240)

    X = np.concatenate([f_real, f_gan, f_diff], axis=0)
    X_centered = X - X.mean(axis=0, keepdims=True)
    # Exact 2D PCA via SVD (zero external dependency)
    _, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    var_ratio = (S ** 2) / np.sum(S ** 2)
    Z = X_centered @ Vt[:2].T

    n_r, n_g = len(f_real), len(f_gan)
    c_real, c_gan, c_diff = "#2B4C7E", "#C85A32", "#4FA3A5"

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=300)

    # Panel 1: 2D PCA Feature Space
    ax = axes[0]
    ax.scatter(Z[:n_r, 0], Z[:n_r, 1], s=14, alpha=0.65, color=c_real, edgecolors="none", label="Real")
    ax.scatter(Z[n_r:n_r + n_g, 0], Z[n_r:n_r + n_g, 1], s=14, alpha=0.65, color=c_gan, edgecolors="none", label="GAN Fake")
    ax.scatter(Z[n_r + n_g:, 0], Z[n_r + n_g:, 1], s=14, alpha=0.65, color=c_diff, edgecolors="none", label="Diffusion Fake")
    ax.set_xlabel(f"PC 1 ({var_ratio[0]*100:.1f}% var)", fontsize=10)
    ax.set_ylabel(f"PC 2 ({var_ratio[1]*100:.1f}% var)", fontsize=10)
    ax.set_title("Learned 256-d Feature Manifold (2D PCA)", fontsize=11, fontweight="bold", pad=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.legend(frameon=False, loc="best", fontsize=8.8, markerscale=1.4)

    # Panel 2: Diffusion Fake Score Calibration Histogram (Baseline vs RINE-CV)
    diff_gens = ["ADM", "Glide", "Midjourney", "sd_xl", "stable_diffusion_v_1_4", "stable_diffusion_v_1_5", "wukong", "VQDM", "DALLE2"]

    def load_fake_probs(pred_dir: str) -> np.ndarray:
        vals = []
        for g in diff_gens:
            p = os.path.join(pred_dir, f"{g}.csv")
            if not os.path.exists(p):
                continue
            with open(p, "r") as f:
                for row in csv.DictReader(f):
                    if "1_fake" in row["filename"]:
                        vals.append(float(row["prob_fake"]))
        return np.array(vals, dtype=np.float64)

    base_probs = load_fake_probs(base_pred_dir)
    v2_probs = load_fake_probs(v2_pred_dir)

    ax2 = axes[1]
    bins = np.linspace(0.0, 1.0, 26)
    ax2.hist(base_probs, bins=bins, density=True, alpha=0.45, color="#8E9AAF", label=f"Baseline RINE (Fake ACC {(base_probs>=0.5).mean()*100:.1f}%)")
    ax2.hist(v2_probs, bins=bins, density=True, alpha=0.60, color=c_real, label=f"RINE-CV (Fake ACC {(v2_probs>=0.5).mean()*100:.1f}%)")
    ax2.axvline(0.5, color=c_gan, linestyle="--", linewidth=1.2, label="Threshold = 0.5")
    ax2.set_xlabel("Predicted Fake Probability $P(\\mathrm{fake})$ on Diffusion Fakes", fontsize=10)
    ax2.set_ylabel("Density", fontsize=10)
    ax2.set_title("Diffusion Score Calibration (Baseline vs. RINE-CV)", fontsize=11, fontweight="bold", pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(False)
    ax2.legend(frameon=False, loc="upper center", fontsize=8.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="CV Course Diagnostic Visualizations for RINE-CV")
    parser.add_argument("--test_root", type=str, default=TEST_BENCHMARK_ROOT)
    parser.add_argument("--work_dir", type=str, default=os.path.expanduser("~/cv_aigc_rine/v2_cv"))
    parser.add_argument("--base_pred_dir", type=str, default=os.path.expanduser("~/cv_aigc_rine/outputs/predictions"))
    args = parser.parse_args()

    out_dir = os.path.join(args.work_dir, "outputs")
    ckpt_path = os.path.join(args.work_dir, "checkpoints", "best_rine_cv.pt")
    v2_pred_dir = os.path.join(out_dir, "predictions")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda:0")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = RINE_CV_Model(backbone_name=ckpt.get("backbone", "openai/clip-vit-large-patch14")).to(device)
    model.load_trainable_state_dict(ckpt["trainable_state_dict"])
    model.eval()

    print("[1/3] Computing 2D FFT Azimuthal Radial Power Spectrum...", flush=True)
    plot_fft_analysis(args.test_root, os.path.join(out_dir, "cv_fft_spectrum.png"))

    print("[2/3] Generating SRM High-Pass & 16x16 ViT Spatial Patch Attention Visuals...", flush=True)
    plot_srm_and_patch_attention(model, args.test_root, device, os.path.join(out_dir, "cv_srm_patch_vis.png"))

    print("[3/3] Generating 2D PCA Feature Manifold & Diffusion Calibration Plot...", flush=True)
    plot_feature_space_and_calibration(
        model,
        args.test_root,
        args.base_pred_dir,
        v2_pred_dir,
        device,
        os.path.join(out_dir, "cv_feature_calibration.png"),
    )
    print("All CV diagnostic plots saved to", out_dir, flush=True)


if __name__ == "__main__":
    main()
