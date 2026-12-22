import os

# Hard lock strictly to physical GPUs 2 and 3 before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
os.environ.setdefault("HF_HOME", os.path.expanduser("~/cv_aigc_rine/hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import csv
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dataset import (
    DIFFUSION_GENERATORS,
    FidelityTenCropTransform,
    GAN_GENERATORS,
    GENERATORS_ORDER,
    ImageDetectionDataset,
    TEST_BENCHMARK_ROOT,
    scan_image_directory,
)
from eval_benchmark import plot_layer_weights, print_summary_table
from model import compute_binary_metrics
from model_cv import RINE_CV_Model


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
    model: RINE_CV_Model,
    gen_dir: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    rank: int,
    world_size: int,
) -> Tuple[bool, List[str], np.ndarray, np.ndarray]:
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
        bsz, n_views, c, h, w = views.shape
        flat_views = views.view(bsz * n_views, c, h, w).to(device, non_blocking=True)
        logits, _ = model(flat_views)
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
            all_labels_list, all_probs_list = [], []
            for p_list, l_arr, pr_arr in gathered:
                all_paths.extend(p_list)
                all_labels_list.append(l_arr)
                all_probs_list.append(pr_arr)
            all_labels = np.concatenate(all_labels_list)
            all_probs = np.concatenate(all_probs_list)
            order = np.argsort(all_paths)
            return has_labels, [all_paths[i] for i in order], all_labels[order], all_probs[order]
        return has_labels, [], np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    else:
        order = np.argsort(local_paths)
        return has_labels, [local_paths[i] for i in order], local_labels_arr[order], local_probs_arr[order]


def plot_baseline_vs_v2(base_csv: str, v2_rows: List[Dict], save_path: str):
    """Minimalist 2-panel academic comparison: Baseline RINE vs RINE-CV (ACC & AP)."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
        }
    )

    with open(base_csv, "r") as f:
        base_map = {r["Generator"]: r for r in csv.DictReader(f)}

    gen_rows = [r for r in v2_rows if r["Group"] in ("GAN", "Diffusion")]
    if not gen_rows:
        gen_rows = [r for r in v2_rows if r["Group"] != "Summary" and r["ACC"] is not None]
    display_map = {
        "stable_diffusion_v_1_4": "SD v1.4",
        "stable_diffusion_v_1_5": "SD v1.5",
        "whichfaceisreal": "WFIR",
        "sd_xl": "SDXL",
    }
    labels = [display_map.get(r["Generator"], r["Generator"]) for r in gen_rows]
    n_gan = sum(1 for r in gen_rows if r["Group"] == "GAN")

    base_acc = np.array([float(base_map[r["Generator"]]["ACC"]) for r in gen_rows])
    v2_acc = np.array([float(r["ACC"]) for r in gen_rows])
    base_ap = np.array([float(base_map[r["Generator"]]["AP"]) for r in gen_rows])
    v2_ap = np.array([float(r["AP"]) for r in gen_rows])

    x = np.arange(len(gen_rows))
    width = 0.36
    c_base = "#8E9AAF"  # Muted neutral slate (Baseline)
    c_v2 = "#2B4C7E"    # Deep academic navy (RINE-CV)

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.6), dpi=300, sharex=True)

    for ax, b_vals, v_vals, metric in [
        (axes[0], base_acc, v2_acc, "ACC (%)"),
        (axes[1], base_ap, v2_ap, "AP (%)"),
    ]:
        ax.bar(x - width / 2, b_vals, width=width, color=c_base, label=f"Baseline RINE (Mean {b_vals.mean():.2f}%)")
        ax.bar(x + width / 2, v_vals, width=width, color=c_v2, label=f"RINE-CV (Mean {v_vals.mean():.2f}%)")
        if 0 < n_gan < len(gen_rows):
            ax.axvline(n_gan - 0.5, color="#BDBDBD", linestyle="-", linewidth=0.8)
        ax.set_ylabel(metric, fontsize=10.5, labelpad=6)
        ax.set_ylim(0, 114)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(False)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=9)

    if 0 < n_gan < len(gen_rows):
        axes[0].text((n_gan - 1) / 2.0, 103.0, "GAN Models", ha="center", fontsize=9, fontweight="bold", color="#333333")
        axes[0].text(n_gan + (len(gen_rows) - n_gan - 1) / 2.0, 103.0, "Diffusion Models", ha="center", fontsize=9, fontweight="bold", color="#333333")
    plot_title = "Baseline RINE vs. RINE-CV (SRM + Spatial Patch Attn + Calibration)" if (0 < n_gan < len(gen_rows)) else "Baseline RINE vs. RINE-CV on ProGAN-Train (20 Categories, 10-View TTA)"
    axes[0].set_title(plot_title, fontsize=11.5, fontweight="bold", pad=26)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=32, ha="right", fontsize=8.8)
    axes[1].set_xlim(-0.65, len(gen_rows) - 0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="RINE-CV 17-Generator 10-View TTA Benchmark Eval")
    parser.add_argument("--test_root", type=str, default=TEST_BENCHMARK_ROOT)
    parser.add_argument("--work_dir", type=str, default=os.path.expanduser("~/cv_aigc_rine/v2_cv"))
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--base_summary", type=str, default=os.path.expanduser("~/cv_aigc_rine/outputs/benchmark_summary.csv"))
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--plot_only", action="store_true")
    args = parser.parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}")

    ckpt_path = args.checkpoint or os.path.join(args.work_dir, "checkpoints", "best_rine_cv.pt")
    out_dir = args.out_dir or os.path.join(args.work_dir, "outputs")
    pred_dir = os.path.join(out_dir, "predictions")
    summary_csv = os.path.join(out_dir, "benchmark_summary_v2.csv")

    if rank == 0:
        os.makedirs(pred_dir, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    layer_weights = np.array(ckpt["layer_weights"], dtype=np.float64)

    if args.plot_only:
        if rank == 0:
            plot_layer_weights(layer_weights, os.path.join(out_dir, "layer_weights_v2.png"))
            with open(summary_csv, "r") as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                for k in ("ACC", "AP", "ROC_AUC", "Real_ACC", "Fake_ACC"):
                    r[k] = float(r[k]) if r[k] not in ("", "N/A", "nan") else None
                r["Num_Samples"] = int(r["Num_Samples"])
            if os.path.exists(args.base_summary):
                plot_baseline_vs_v2(args.base_summary, rows, os.path.join(out_dir, "benchmark_comparison.png"))
            print_summary_table(rows)
        if world_size > 1:
            dist.destroy_process_group()
        return

    backbone_name = ckpt.get("backbone", "openai/clip-vit-large-patch14")
    model = RINE_CV_Model(backbone_name=backbone_name).to(device)
    model.load_trainable_state_dict(ckpt["trainable_state_dict"])
    model.eval()

    if rank == 0:
        print("=" * 76)
        print(f"RINE-CV 17-Generator Benchmark Eval (10-View TTA) | world_size={world_size} | GPUs={os.environ['CUDA_VISIBLE_DEVICES']}")
        print(f"Checkpoint: {ckpt_path} (best epoch={ckpt.get('epoch')}, g_patch={ckpt.get('gate_patch'):.3f}, g_srm={ckpt.get('gate_srm'):.3f})")
        print("=" * 76, flush=True)
        plot_layer_weights(layer_weights, os.path.join(out_dir, "layer_weights_v2.png"))

    available_dirs = {d for d in os.listdir(args.test_root) if os.path.isdir(os.path.join(args.test_root, d))}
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

        gan_rows = [r for r in summary_rows if r["Group"] == "GAN"]
        diff_rows = [r for r in summary_rows if r["Group"] == "Diffusion"]
        all_rows = [r for r in summary_rows if r["ACC"] is not None]
        if gan_rows:
            summary_rows.append(make_mean_row("GAN_Mean", gan_rows))
        if diff_rows:
            summary_rows.append(make_mean_row("Diffusion_Mean", diff_rows))
        if all_rows:
            summary_rows.append(make_mean_row("Overall_Mean", all_rows))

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
        if os.path.exists(args.base_summary):
            plot_baseline_vs_v2(args.base_summary, summary_rows, os.path.join(out_dir, "benchmark_comparison.png"))
        print(f"Total RINE-CV benchmark eval time: {(time.time() - t_total)/60.0:.2f} min", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
