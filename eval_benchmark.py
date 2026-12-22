import os

# Hard lock strictly to physical GPUs 2 and 3 before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
os.environ.setdefault("HF_HOME", os.path.expanduser("~/cv_aigc_rine/hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import csv
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from dataset import (
    DIFFUSION_GENERATORS,
    FidelityTenCropTransform,
    GAN_GENERATORS,
    GENERATORS_ORDER,
    ImageDetectionDataset,
    TEST_BENCHMARK_ROOT,
    scan_image_directory,
)
from model import RINEModel, compute_binary_metrics


def init_distributed() -> Tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return rank, local_rank, world_size
    torch.cuda.set_device(0)
    return 0, 0, 1


@torch.no_grad()
def evaluate_generator_10view(
    model: RINEModel,
    gen_dir: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    rank: int,
    world_size: int,
) -> Tuple[bool, List[str], np.ndarray, np.ndarray]:
    """Evaluate a single generator directory using 10-View TTA distributed across ranks.

    Returns (has_labels, rel_paths, labels, probs_fake) on all ranks (populated on rank 0).
    """
    samples, has_labels = scan_image_directory(gen_dir)
    if len(samples) == 0:
        return has_labels, [], np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    shard_samples = samples[rank::world_size]
    ds = ImageDetectionDataset(shard_samples, transform=FidelityTenCropTransform(224))
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    local_paths: List[str] = []
    local_labels: List[np.ndarray] = []
    local_probs: List[np.ndarray] = []

    model.eval()
    for views, labels, rel_paths in loader:
        # views: (B, 10, 3, 224, 224)
        bsz, n_views, c, h, w = views.shape
        flat_views = views.view(bsz * n_views, c, h, w).to(device, non_blocking=True)
        logits, _ = model(flat_views)
        # 10-View TTA: average Sigmoid probabilities across the 10 views
        probs = torch.sigmoid(logits).view(bsz, n_views).mean(dim=1).cpu().numpy()

        local_paths.extend(rel_paths)
        local_labels.append(labels.numpy())
        local_probs.append(probs)

    local_labels_arr = np.concatenate(local_labels) if local_labels else np.empty(0, dtype=np.int64)
    local_probs_arr = np.concatenate(local_probs) if local_probs else np.empty(0, dtype=np.float64)

    if world_size > 1:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, (local_paths, local_labels_arr, local_probs_arr))
        if rank == 0:
            all_paths: List[str] = []
            all_labels_list = []
            all_probs_list = []
            for p_list, l_arr, pr_arr in gathered:
                all_paths.extend(p_list)
                all_labels_list.append(l_arr)
                all_probs_list.append(pr_arr)
            all_labels = np.concatenate(all_labels_list)
            all_probs = np.concatenate(all_probs_list)
            # Sort deterministically by relative path
            order = np.argsort(all_paths)
            all_paths = [all_paths[i] for i in order]
            all_labels = all_labels[order]
            all_probs = all_probs[order]
            return has_labels, all_paths, all_labels, all_probs
        return has_labels, [], np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    else:
        order = np.argsort(local_paths)
        all_paths = [local_paths[i] for i in order]
        return has_labels, all_paths, local_labels_arr[order], local_probs_arr[order]


def plot_layer_weights(layer_weights: np.ndarray, save_path: str):
    """Minimalist academic bar chart of learned CLIP 24-layer Softmax(alpha) weights.
    <= 3 colors, no noisy gridlines, top/right spines removed.
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
        }
    )

    layers = np.arange(1, len(layer_weights) + 1)
    uniform_val = 1.0 / len(layer_weights)
    top3_idx = set(np.argsort(layer_weights)[::-1][:3].tolist())

    color_base = "#2B4C7E"     # Deep academic navy
    color_highlight = "#C85A32"  # Muted terracotta accent
    color_ref = "#7A869A"      # Neutral slate gray

    bar_colors = [color_highlight if i in top3_idx else color_base for i in range(len(layer_weights))]

    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=300)
    bars = ax.bar(layers, layer_weights, width=0.68, color=bar_colors, edgecolor="none")

    ax.axhline(
        uniform_val,
        color=color_ref,
        linestyle="--",
        linewidth=1.0,
        label=f"Uniform ({uniform_val:.3f})",
    )

    # Compact annotations for top-3 layers only
    for idx in sorted(top3_idx):
        val = layer_weights[idx]
        ax.text(
            layers[idx],
            val + max(layer_weights) * 0.025,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=color_highlight,
            fontweight="bold",
        )

    ax.set_xlabel("CLIP ViT-L/14 Transformer Layer", fontsize=10.5, labelpad=6)
    ax.set_ylabel("Softmax($\\alpha$) Weight", fontsize=10.5, labelpad=6)
    ax.set_title("Learned Multi-Layer Importance Weights (RINE TIE)", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xticks(layers)
    ax.set_xticklabels([str(i) for i in layers], fontsize=8.5)
    ax.set_ylim(0, max(layer_weights) * 1.26)
    ax.set_xlim(0.2, len(layer_weights) + 0.8)

    # Minimalist styling: remove top/right spines and gridlines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.tick_params(axis="both", which="both", length=3, color="#555555")

    # Compact legend (2-3 items)
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=color_highlight, label="Top-3 Layers"),
        Patch(facecolor=color_base, label="Other Layers"),
        plt.Line2D([0], [0], color=color_ref, linestyle="--", linewidth=1.0, label=f"Uniform ({uniform_val:.3f})"),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="upper left", ncol=3, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_benchmark_acc_ap(rows: List[Dict], save_path: str):
    """Minimalist academic grouped bar chart of ACC and AP across the 17 generators.
    Strictly 2 primary colors + neutral divider, no noisy gridlines, top/right spines removed.
    """
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
        }
    )

    gen_rows = [r for r in rows if r["Group"] in ("GAN", "Diffusion")]
    if not gen_rows:
        gen_rows = [r for r in rows if r["Group"] != "Summary" and r["ACC"] is not None]
    names = [r["Generator"] for r in gen_rows]
    # Short readable display labels
    display_map = {
        "stable_diffusion_v_1_4": "SD v1.4",
        "stable_diffusion_v_1_5": "SD v1.5",
        "whichfaceisreal": "WFIR",
        "Midjourney": "Midjourney",
        "sd_xl": "SDXL",
    }
    labels = [display_map.get(n, n) for n in names]
    accs = np.array([float(r["ACC"]) for r in gen_rows])
    aps = np.array([float(r["AP"]) for r in gen_rows])

    mean_acc = float(np.mean(accs))
    mean_ap = float(np.mean(aps))
    n_gan = sum(1 for r in gen_rows if r["Group"] == "GAN")

    x = np.arange(len(gen_rows))
    width = 0.36

    color_acc = "#2B4C7E"  # Deep navy
    color_ap = "#4FA3A5"   # Muted teal

    fig, ax = plt.subplots(figsize=(11.5, 4.3), dpi=300)
    ax.bar(x - width / 2, accs, width=width, color=color_acc, label=f"ACC (Mean {mean_acc:.2f}%)")
    ax.bar(x + width / 2, aps, width=width, color=color_ap, label=f"AP (Mean {mean_ap:.2f}%)")

    # Subtle mean reference lines
    ax.axhline(mean_acc, color=color_acc, linestyle=":", linewidth=0.9, alpha=0.8)
    ax.axhline(mean_ap, color=color_ap, linestyle="--", linewidth=0.9, alpha=0.8)

    # Clean vertical group divider between GAN and Diffusion
    if 0 < n_gan < len(gen_rows):
        div_x = n_gan - 0.5
        ax.axvline(div_x, color="#9AA0A6", linestyle="-", linewidth=0.8, alpha=0.85)
        ax.text(
            (n_gan - 1) / 2.0,
            103.5,
            "GAN Models",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#333333",
        )
        ax.text(
            n_gan + (len(gen_rows) - n_gan - 1) / 2.0,
            103.5,
            "Diffusion Models",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#333333",
        )

    ax.set_ylabel("Score (%)", fontsize=10.5, labelpad=6)
    plot_title = "Cross-Generator Benchmark Performance (10-View TTA)" if (0 < n_gan < len(gen_rows)) else "Per-Category Evaluation Performance (ProGAN-Train, 10-View TTA)"
    ax.set_title(plot_title, fontsize=11.5, fontweight="bold", pad=26)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.8)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlim(-0.65, len(gen_rows) - 0.35)

    # Minimalist styling: remove top/right spines and gridlines
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.tick_params(axis="both", which="both", length=3, color="#555555")

    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=9.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def print_summary_table(rows: List[Dict]):
    header = (
        f"{'Generator':<24} {'Group':<10} {'Samples':>8} "
        f"{'ACC(%)':>8} {'AP(%)':>8} {'AUC(%)':>8} {'Real(%)':>8} {'Fake(%)':>8}"
    )
    sep = "-" * len(header)
    print("\n" + "=" * len(header))
    print("RINE (ECCV 2024) 17-Generator Cross-Domain Benchmark Summary (10-View TTA)")
    print("=" * len(header))
    print(header)
    print(sep)
    for r in rows:
        if r["Group"] == "Summary":
            if r["Generator"] == "GAN_Mean":
                print(sep)
        acc_s = f"{r['ACC']:.2f}" if r["ACC"] is not None else "N/A"
        ap_s = f"{r['AP']:.2f}" if r["AP"] is not None else "N/A"
        auc_s = f"{r['ROC_AUC']:.2f}" if r["ROC_AUC"] is not None else "N/A"
        ra_s = f"{r['Real_ACC']:.2f}" if r["Real_ACC"] is not None else "N/A"
        fa_s = f"{r['Fake_ACC']:.2f}" if r["Fake_ACC"] is not None else "N/A"
        print(
            f"{r['Generator']:<24} {r['Group']:<10} {int(r['Num_Samples']):>8d} "
            f"{acc_s:>8} {ap_s:>8} {auc_s:>8} {ra_s:>8} {fa_s:>8}"
        )
    print("=" * len(header) + "\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description="RINE 17-Generator 10-View TTA Benchmark Evaluation")
    parser.add_argument("--test_root", type=str, default=TEST_BENCHMARK_ROOT)
    parser.add_argument("--work_dir", type=str, default=os.path.expanduser("~/cv_aigc_rine"))
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32, help="Per-GPU image batch size (x10 views)")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--plot_only", action="store_true", help="Regenerate plots from existing CSV and ckpt")
    args = parser.parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}")

    ckpt_path = args.checkpoint or os.path.join(args.work_dir, "checkpoints", "best_rine.pt")
    out_dir = args.out_dir or os.path.join(args.work_dir, "outputs")
    pred_dir = os.path.join(out_dir, "predictions")
    summary_csv = os.path.join(out_dir, "benchmark_summary.csv")

    if rank == 0:
        os.makedirs(pred_dir, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    layer_weights = np.array(ckpt["layer_weights"], dtype=np.float64)

    if args.plot_only:
        if rank == 0:
            plot_layer_weights(layer_weights, os.path.join(out_dir, "layer_weights.png"))
            with open(summary_csv, "r") as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                for k in ("ACC", "AP", "ROC_AUC", "Real_ACC", "Fake_ACC"):
                    r[k] = float(r[k]) if r[k] not in ("", "N/A", "nan") else None
                r["Num_Samples"] = int(r["Num_Samples"])
            plot_benchmark_acc_ap(rows, os.path.join(out_dir, "benchmark_acc_ap.png"))
            print_summary_table(rows)
        if world_size > 1:
            dist.destroy_process_group()
        return

    backbone_name = ckpt.get("backbone", "openai/clip-vit-large-patch14")
    model = RINEModel(backbone_name=backbone_name).to(device)
    model.load_head_state_dict(ckpt["head_state_dict"])
    model.eval()

    if rank == 0:
        print("=" * 72)
        print(f"RINE Benchmark Evaluation (10-View TTA) | world_size={world_size} | GPUs={os.environ['CUDA_VISIBLE_DEVICES']}")
        print(f"Checkpoint: {ckpt_path} (best epoch={ckpt.get('epoch')})")
        print(f"Batch size: {args.batch_size} imgs/GPU ({args.batch_size * 10} views/GPU)")
        print("=" * 72, flush=True)
        # Generate layer weights plot right away
        plot_layer_weights(layer_weights, os.path.join(out_dir, "layer_weights.png"))

    # Discover generators in canonical order plus any extra subdirectories if present
    available_dirs = {
        d for d in os.listdir(args.test_root) if os.path.isdir(os.path.join(args.test_root, d))
    }
    generators = [g for g in GENERATORS_ORDER if g in available_dirs]
    for extra in sorted(available_dirs - set(generators)):
        generators.append(extra)

    summary_rows: List[Dict] = []
    t_total = time.time()

    for idx, gen in enumerate(generators, start=1):
        gen_dir = os.path.join(args.test_root, gen)
        t0 = time.time()

        has_labels, rel_paths, labels, probs = evaluate_generator_10view(
            model=model,
            gen_dir=gen_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            rank=rank,
            world_size=world_size,
        )

        if world_size > 1:
            dist.barrier()

        if rank == 0:
            elapsed = time.time() - t0
            preds = (probs >= 0.5).astype(np.int64)

            # Save per-image predictions CSV
            pred_csv_path = os.path.join(pred_dir, f"{gen}.csv")
            with open(pred_csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["filename", "prob_fake", "pred_label"])
                for fn, pr, pl in zip(rel_paths, probs, preds):
                    writer.writerow([fn, f"{float(pr):.6f}", int(pl)])

            group = "GAN" if gen in GAN_GENERATORS else ("Diffusion" if gen in DIFFUSION_GENERATORS else "Other")

            if has_labels and len(labels) > 0:
                m = compute_binary_metrics(labels, probs)
                row = {
                    "Generator": gen,
                    "Group": group,
                    "Num_Samples": len(rel_paths),
                    "ACC": round(m["acc"] * 100.0, 2),
                    "AP": round(m["ap"] * 100.0, 2),
                    "ROC_AUC": round(m["roc_auc"] * 100.0, 2),
                    "Real_ACC": round(m["real_acc"] * 100.0, 2),
                    "Fake_ACC": round(m["fake_acc"] * 100.0, 2),
                }
                summary_rows.append(row)
                print(
                    f"[{idx:02d}/{len(generators):02d}] {gen:<24} ({group:<9}) "
                    f"N={len(rel_paths):>6d} | ACC={row['ACC']:6.2f}% AP={row['AP']:6.2f}% "
                    f"AUC={row['ROC_AUC']:6.2f}% Real={row['Real_ACC']:6.2f}% Fake={row['Fake_ACC']:6.2f}% "
                    f"| {elapsed:5.1f}s ({len(rel_paths)/max(elapsed,1e-6):.1f} img/s)",
                    flush=True,
                )
            else:
                # Pure unlabeled directory -> inference export mode
                row = {
                    "Generator": gen,
                    "Group": "Unlabeled",
                    "Num_Samples": len(rel_paths),
                    "ACC": None,
                    "AP": None,
                    "ROC_AUC": None,
                    "Real_ACC": None,
                    "Fake_ACC": None,
                }
                summary_rows.append(row)
                fake_rate = float(np.mean(preds)) * 100.0 if len(preds) > 0 else 0.0
                print(
                    f"[{idx:02d}/{len(generators):02d}] {gen:<24} (Unlabeled) "
                    f"N={len(rel_paths):>6d} | Predicted Fake={fake_rate:5.2f}% | exported -> {pred_csv_path} ({elapsed:5.1f}s)",
                    flush=True,
                )

    if rank == 0:
        def make_mean_row(name: str, subset: List[Dict]) -> Dict:
            return {
                "Generator": name,
                "Group": "Summary",
                "Num_Samples": sum(int(r["Num_Samples"]) for r in subset),
                "ACC": round(float(np.mean([r["ACC"] for r in subset])), 2),
                "AP": round(float(np.mean([r["AP"] for r in subset])), 2),
                "ROC_AUC": round(float(np.mean([r["ROC_AUC"] for r in subset])), 2),
                "Real_ACC": round(float(np.mean([r["Real_ACC"] for r in subset])), 2),
                "Fake_ACC": round(float(np.mean([r["Fake_ACC"] for r in subset])), 2),
            }

        gan_rows = [r for r in summary_rows if r["Group"] == "GAN" and r["ACC"] is not None]
        diff_rows = [r for r in summary_rows if r["Group"] == "Diffusion" and r["ACC"] is not None]
        all_labeled = [r for r in summary_rows if r["ACC"] is not None]

        if gan_rows:
            summary_rows.append(make_mean_row("GAN_Mean", gan_rows))
        if diff_rows:
            summary_rows.append(make_mean_row("Diffusion_Mean", diff_rows))
        if all_labeled:
            summary_rows.append(make_mean_row("Overall_Mean", all_labeled))

        # Write benchmark_summary.csv
        fieldnames = ["Generator", "Group", "Num_Samples", "ACC", "AP", "ROC_AUC", "Real_ACC", "Fake_ACC"]
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in summary_rows:
                out_r = dict(r)
                for k in ("ACC", "AP", "ROC_AUC", "Real_ACC", "Fake_ACC"):
                    out_r[k] = f"{r[k]:.2f}" if r[k] is not None else "N/A"
                writer.writerow(out_r)

        print_summary_table(summary_rows)

        # Generate academic benchmark comparison plot
        plot_benchmark_acc_ap(summary_rows, os.path.join(out_dir, "benchmark_acc_ap.png"))

        print(f"Total benchmark evaluation time: {(time.time() - t_total)/60.0:.2f} min")
        print(f"Saved summary CSV : {summary_csv}")
        print(f"Saved predictions : {pred_dir}/<generator>.csv")
        print(f"Saved plots       : {os.path.join(out_dir, 'layer_weights.png')}")
        print(f"                    {os.path.join(out_dir, 'benchmark_acc_ap.png')}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
