import os

# Hard lock strictly to physical GPUs 2 and 3 before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
os.environ.setdefault("HF_HOME", os.path.expanduser("~/cv_aigc_rine/hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import csv
import io
import random
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dataset import (
    CLIP_MEAN,
    CLIP_STD,
    FidelityTrainTransform,
    ImageDetectionDataset,
    TRAIN_ROOT,
    scan_image_directory,
    tile_if_small,
)
from model import SupervisedContrastiveLoss, compute_binary_metrics
from model_cv import RINE_CV_Model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def build_leave_classes_out_split(
    train_root: str = TRAIN_ROOT,
    val_classes: Tuple[str, ...] = ("train", "tvmonitor"),
) -> Tuple[List[Tuple[str, int, str]], List[Tuple[str, int, str]], int]:
    """Leave-2-Classes-Out split from progan_train (never touches any test set).
    Evaluates unseen semantic category generalization during checkpoint selection.
    """
    samples, has_labels = scan_image_directory(train_root)
    if not has_labels:
        raise RuntimeError(f"No labeled samples found under {train_root}")

    val_set = set(val_classes)
    train_list, val_list = [], []
    for item in samples:
        cat = item[2].split(os.sep)[0]
        if cat in val_set:
            val_list.append(item)
        else:
            train_list.append(item)
    return train_list, val_list, len(samples)


class PerturbedValDataset(Dataset):
    """Deterministic degradation-stress validation dataset on unseen ProGAN classes.
    Applies fixed per-sample JPEG / mild Gaussian blur stress so checkpoint selection
    reflects true robustness rather than saturating at 100.00% on clean in-domain images.
    """

    def __init__(self, samples: List[Tuple[str, int, str]], crop_size: int = 224):
        self.samples = samples
        self.crop_size = crop_size
        self.center_crop = transforms.CenterCrop(crop_size)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label, rel_path = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            # Deterministic degradation schedule by index (clean / JPEG / blur+JPEG)
            mode = idx % 3
            if mode == 1:
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=60)
                buf.seek(0)
                img = Image.open(buf).convert("RGB")
            elif mode == 2:
                img = img.filter(ImageFilter.GaussianBlur(radius=1.0))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=50)
                buf.seek(0)
                img = Image.open(buf).convert("RGB")

            img = tile_if_small(img, self.crop_size)
            img = self.center_crop(img)
            tensor = self.normalize(self.to_tensor(img))
        return tensor, label, rel_path


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_samples: List[Tuple[str, int, str]],
    batch_size: int,
    num_workers: int,
    device: torch.device,
    rank: int,
    world_size: int,
) -> Dict[str, float]:
    model.eval()
    shard_samples = val_samples[rank::world_size]
    val_ds = PerturbedValDataset(shard_samples, crop_size=224)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    bce_fn = nn.BCEWithLogitsLoss(reduction="sum")
    local_probs, local_labels = [], []
    local_bce_sum, local_count = 0.0, 0

    for images, labels, _ in val_loader:
        images = images.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True).float()
        logits, _ = model(images)
        local_bce_sum += float(bce_fn(logits, labels_dev).item())
        local_count += int(labels.size(0))
        local_probs.append(torch.sigmoid(logits).cpu().numpy())
        local_labels.append(labels.numpy())

    local_probs_arr = np.concatenate(local_probs) if local_probs else np.empty(0, dtype=np.float32)
    local_labels_arr = np.concatenate(local_labels) if local_labels else np.empty(0, dtype=np.int64)

    if world_size > 1:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, (local_probs_arr, local_labels_arr, local_bce_sum, local_count))
        all_probs = np.concatenate([g[0] for g in gathered])
        all_labels = np.concatenate([g[1] for g in gathered])
        total_bce = sum(g[2] for g in gathered)
        total_count = sum(g[3] for g in gathered)
    else:
        all_probs, all_labels = local_probs_arr, local_labels_arr
        total_bce, total_count = local_bce_sum, local_count

    metrics = compute_binary_metrics(all_labels, all_probs)
    metrics["bce"] = total_bce / max(1, total_count)
    metrics["num_samples"] = total_count
    return metrics


def main():
    parser = argparse.ArgumentParser(description="RINE-CV DDP Training on GPUs 2,3")
    parser.add_argument("--train_root", type=str, default=TRAIN_ROOT)
    parser.add_argument("--work_dir", type=str, default=os.path.expanduser("~/cv_aigc_rine/v2_cv"))
    parser.add_argument("--backbone", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_alpha", type=float, default=1e-2)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--supcon_weight", type=float, default=0.1)
    parser.add_argument("--supcon_temp", type=float, default=0.07)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}")
    set_seed(args.seed + rank)

    ckpt_dir = os.path.join(args.work_dir, "checkpoints")
    log_dir = os.path.join(args.work_dir, "logs")
    out_dir = os.path.join(args.work_dir, "outputs")
    if rank == 0:
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)

    train_samples, val_samples, total_samples = build_leave_classes_out_split(
        args.train_root, val_classes=("train", "tvmonitor")
    )

    if rank == 0:
        print("=" * 76)
        print(f"RINE-CV Training (SRM High-Pass + 16x16 Patch Attn + LayerNorm + LabelSmooth)")
        print(f"GPUs={os.environ['CUDA_VISIBLE_DEVICES']} | world_size={world_size} | {torch.cuda.get_device_name(device)}")
        print(f"progan_train total={total_samples} -> 18-class train={len(train_samples)}, 2-unseen-class perturbed val={len(val_samples)}")
        print(f"epochs={args.epochs}, per_gpu_bs={args.batch_size} (global={args.batch_size * world_size})")
        print(f"lr={args.lr}, lr_alpha={args.lr_alpha}, wd={args.weight_decay}, label_smoothing={args.label_smoothing}")
        print("=" * 76, flush=True)

    train_transform = FidelityTrainTransform(
        crop_size=224,
        blur_prob=0.25,
        jpeg_prob=0.50,
        blur_sigma_range=(0.1, 2.0),
        jpeg_quality_range=(30, 95),
    )
    train_ds = ImageDetectionDataset(train_samples, transform=train_transform)
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    model = RINE_CV_Model(backbone_name=args.backbone, dropout=0.3, srm_drop_prob=0.25).to(device)

    # Separate parameter groups: higher lr for alpha/gates, no wd for norms/biases
    fast_params, decay_params, no_decay_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name in ("alpha", "gate_patch", "gate_srm"):
            fast_params.append(p)
        elif p.ndim == 1 or name.endswith(".bias") or "ln" in name or "bn" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    if rank == 0:
        frozen_n = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        train_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model params: frozen={frozen_n:,} | trainable={train_n:,}", flush=True)

    if world_size > 1:
        ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    else:
        ddp_model = model

    bce_criterion = nn.BCEWithLogitsLoss()
    supcon_criterion = SupervisedContrastiveLoss(temperature=args.supcon_temp)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "lr": args.lr, "weight_decay": 0.0},
            {"params": fast_params, "lr": args.lr_alpha, "weight_decay": 0.0},
        ]
    )
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    best_score = -1.0
    best_bce = float("inf")
    best_epoch = -1
    history: List[Dict[str, float]] = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        ddp_model.train()
        raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
        raw_model.backbone.eval()

        running_total = running_bce = running_supcon = 0.0
        num_batches = 0

        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)

            # Label smoothing prevents over-confident logits on ProGAN
            eps = args.label_smoothing
            smooth_targets = labels_dev.float() * (1.0 - eps) + 0.5 * eps

            optimizer.zero_grad(set_to_none=True)
            logits, norm_feat = ddp_model(images)

            loss_bce = bce_criterion(logits, smooth_targets)
            loss_supcon = supcon_criterion(norm_feat, labels_dev)
            loss = loss_bce + args.supcon_weight * loss_supcon

            loss.backward()
            optimizer.step()
            scheduler.step()

            running_total += float(loss.item())
            running_bce += float(loss_bce.item())
            running_supcon += float(loss_supcon.item())
            num_batches += 1

        loss_tensor = torch.tensor(
            [running_total, running_bce, running_supcon, float(num_batches)],
            dtype=torch.float64,
            device=device,
        )
        if world_size > 1:
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        avg_total = float(loss_tensor[0] / loss_tensor[3])
        avg_bce = float(loss_tensor[1] / loss_tensor[3])
        avg_supcon = float(loss_tensor[2] / loss_tensor[3])

        val_metrics = evaluate_val(
            raw_model,
            val_samples,
            batch_size=args.batch_size * 2,
            num_workers=args.num_workers,
            device=device,
            rank=rank,
            world_size=world_size,
        )
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        if rank == 0:
            lw = raw_model.get_layer_weights().detach().cpu().numpy().tolist()
            g_patch, g_srm = raw_model.get_gate_values()
            row = {
                "epoch": epoch,
                "lr": cur_lr,
                "train_loss": avg_total,
                "train_bce": avg_bce,
                "train_supcon": avg_supcon,
                "val_bce": val_metrics["bce"],
                "val_acc": val_metrics["acc"],
                "val_ap": val_metrics["ap"],
                "val_auc": val_metrics["roc_auc"],
                "val_real_acc": val_metrics["real_acc"],
                "val_fake_acc": val_metrics["fake_acc"],
                "gate_patch": g_patch,
                "gate_srm": g_srm,
                "epoch_sec": elapsed,
            }
            history.append(row)

            score = val_metrics["acc"] + val_metrics["ap"]
            is_best = (score > best_score + 1e-6) or (
                abs(score - best_score) <= 1e-6 and val_metrics["bce"] < best_bce
            )

            ckpt_payload = {
                "epoch": epoch,
                "backbone": args.backbone,
                "trainable_state_dict": raw_model.trainable_state_dict(),
                "layer_weights": lw,
                "gate_patch": g_patch,
                "gate_srm": g_srm,
                "val_metrics": val_metrics,
            }
            torch.save(ckpt_payload, os.path.join(ckpt_dir, "last_rine_cv.pt"))

            marker = ""
            if is_best:
                best_score = score
                best_bce = val_metrics["bce"]
                best_epoch = epoch
                torch.save(ckpt_payload, os.path.join(ckpt_dir, "best_rine_cv.pt"))
                marker = " *BEST*"

            print(
                f"Epoch [{epoch:02d}/{args.epochs:02d}] ({elapsed:5.1f}s) | "
                f"Loss={avg_total:.4f} (BCE={avg_bce:.4f}, SC={avg_supcon:.4f}) | "
                f"Val(2-cls stress) ACC={val_metrics['acc']*100:6.2f}% AP={val_metrics['ap']*100:6.2f}% "
                f"BCE={val_metrics['bce']:.4f} | g_patch={g_patch:.3f} g_srm={g_srm:.3f}{marker}",
                flush=True,
            )

        if world_size > 1:
            dist.barrier()

    if rank == 0:
        with open(os.path.join(log_dir, "train_cv_history.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        best_ckpt = torch.load(os.path.join(ckpt_dir, "best_rine_cv.pt"), map_location="cpu")
        lw = np.array(best_ckpt["layer_weights"])
        top5 = np.argsort(lw)[::-1][:5]
        print("=" * 76)
        print(f"RINE-CV training completed in {time.time() - t_start:.1f}s. Best Epoch: {best_epoch}")
        print(f"Learned gates: gate_patch={best_ckpt['gate_patch']:.3f}, gate_srm={best_ckpt['gate_srm']:.3f}")
        print("Top-5 learned CLIP layer weights (1-indexed):")
        for idx in top5:
            print(f"  Layer {idx + 1:02d}: {lw[idx]:.4f}")
        print("=" * 76, flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
