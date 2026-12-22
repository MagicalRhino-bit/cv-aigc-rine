import os

# Hard lock strictly to physical GPUs 2 and 3 before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
os.environ.setdefault("HF_HOME", os.path.expanduser("~/cv_aigc_rine/hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import csv
import json
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from dataset import (
    FidelityTrainTransform,
    FidelityValTransform,
    ImageDetectionDataset,
    TRAIN_ROOT,
    build_progan_train_val_split,
)
from model import RINEModel, SupervisedContrastiveLoss, compute_binary_metrics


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
    # Exact non-overlapping sharding across ranks (zero duplicate padding)
    shard_samples = val_samples[rank::world_size]
    val_ds = ImageDetectionDataset(shard_samples, transform=FidelityValTransform(224))
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    bce_fn = nn.BCEWithLogitsLoss(reduction="sum")
    local_probs: List[np.ndarray] = []
    local_labels: List[np.ndarray] = []
    local_bce_sum = 0.0
    local_count = 0

    for images, labels, _ in val_loader:
        images = images.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True).float()
        logits, _ = model(images)
        local_bce_sum += float(bce_fn(logits, labels_dev).item())
        local_count += int(labels.size(0))
        probs = torch.sigmoid(logits).cpu().numpy()
        local_probs.append(probs)
        local_labels.append(labels.numpy())

    local_probs_arr = np.concatenate(local_probs) if local_probs else np.empty(0, dtype=np.float32)
    local_labels_arr = np.concatenate(local_labels) if local_labels else np.empty(0, dtype=np.int64)

    if world_size > 1:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(
            gathered,
            (local_probs_arr, local_labels_arr, local_bce_sum, local_count),
        )
        all_probs = np.concatenate([g[0] for g in gathered])
        all_labels = np.concatenate([g[1] for g in gathered])
        total_bce = sum(g[2] for g in gathered)
        total_count = sum(g[3] for g in gathered)
    else:
        all_probs = local_probs_arr
        all_labels = local_labels_arr
        total_bce = local_bce_sum
        total_count = local_count

    metrics = compute_binary_metrics(all_labels, all_probs)
    metrics["bce"] = total_bce / max(1, total_count)
    metrics["num_samples"] = total_count
    return metrics


def main():
    parser = argparse.ArgumentParser(description="RINE (ECCV 2024) DDP Training on GPUs 2,3")
    parser.add_argument("--train_root", type=str, default=TRAIN_ROOT)
    parser.add_argument("--work_dir", type=str, default=os.path.expanduser("~/cv_aigc_rine"))
    parser.add_argument("--backbone", type=str, default="openai/clip-vit-large-patch14")
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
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

    # Split progan_train into internal train & stratified 10% validation (never touching test sets)
    train_samples, val_samples, total_samples = build_progan_train_val_split(
        args.train_root, val_ratio=args.val_ratio, seed=args.seed
    )

    # Automatic hyperparameter schedule based on dataset size
    if total_samples > 200_000:
        batch_size = 128
        epochs = 4
    else:
        batch_size = 64  # global batch = 128 across 2 GPUs
        epochs = 10

    if rank == 0:
        print("=" * 72)
        print(f"RINE (ECCV 2024) Training | world_size={world_size} | CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")
        print(f"Physical GPU check: local_rank={local_rank} -> {torch.cuda.get_device_name(device)}")
        print(f"progan_train total={total_samples} -> train={len(train_samples)}, internal_val={len(val_samples)}")
        print(f"Schedule: epochs={epochs}, per_gpu_batch_size={batch_size} (global={batch_size * world_size})")
        print(f"Optimizer: AdamW(lr={args.lr}, wd={args.weight_decay}) + CosineAnnealingLR")
        print(f"Loss: BCEWithLogitsLoss + {args.supcon_weight} * SupCon(temp={args.supcon_temp})")
        print("=" * 72, flush=True)

    train_ds = ImageDetectionDataset(train_samples, transform=FidelityTrainTransform(224))
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )

    model = RINEModel(backbone_name=args.backbone).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    num_trainable = sum(p.numel() for p in trainable_params)

    if rank == 0:
        print(f"Model params: frozen={frozen_params:,} | trainable={num_trainable:,}", flush=True)

    if world_size > 1:
        ddp_model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    else:
        ddp_model = model

    bce_criterion = nn.BCEWithLogitsLoss()
    supcon_criterion = SupervisedContrastiveLoss(temperature=args.supcon_temp)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    total_steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    best_score = -1.0
    best_bce = float("inf")
    best_epoch = -1
    history: List[Dict[str, float]] = []

    train_start = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        ddp_model.train()
        # Extra guarantee: frozen CLIP backbone remains strictly in eval mode
        raw_model = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
        raw_model.backbone.eval()

        running_total = 0.0
        running_bce = 0.0
        running_supcon = 0.0
        num_batches = 0

        for step, (images, labels, _) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels_dev = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits, norm_feat = ddp_model(images)

            loss_bce = bce_criterion(logits, labels_dev.float())
            loss_supcon = supcon_criterion(norm_feat, labels_dev)
            loss = loss_bce + args.supcon_weight * loss_supcon

            loss.backward()
            optimizer.step()
            scheduler.step()

            running_total += float(loss.item())
            running_bce += float(loss_bce.item())
            running_supcon += float(loss_supcon.item())
            num_batches += 1

        # Aggregate training losses across GPUs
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

        # Internal validation (Tile + CenterCrop(224))
        val_metrics = evaluate_val(
            raw_model,
            val_samples,
            batch_size=batch_size * 2,
            num_workers=args.num_workers,
            device=device,
            rank=rank,
            world_size=world_size,
        )

        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        if rank == 0:
            layer_w = raw_model.get_layer_weights().detach().cpu().numpy().tolist()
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
                "epoch_sec": elapsed,
            }
            history.append(row)

            # Select best checkpoint by (val_acc + val_ap), tie-breaking by lowest val_bce
            score = val_metrics["acc"] + val_metrics["ap"]
            is_best = (score > best_score + 1e-6) or (
                abs(score - best_score) <= 1e-6 and val_metrics["bce"] < best_bce
            )

            ckpt_payload = {
                "epoch": epoch,
                "backbone": args.backbone,
                "head_state_dict": raw_model.head_state_dict(),
                "layer_weights": layer_w,
                "val_metrics": val_metrics,
                "train_config": {
                    "total_samples": total_samples,
                    "train_samples": len(train_samples),
                    "val_samples": len(val_samples),
                    "epochs": epochs,
                    "per_gpu_batch_size": batch_size,
                    "world_size": world_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "supcon_weight": args.supcon_weight,
                    "supcon_temp": args.supcon_temp,
                },
            }
            torch.save(ckpt_payload, os.path.join(ckpt_dir, "last_rine.pt"))

            marker = ""
            if is_best:
                best_score = score
                best_bce = val_metrics["bce"]
                best_epoch = epoch
                torch.save(ckpt_payload, os.path.join(ckpt_dir, "best_rine.pt"))
                marker = " *BEST*"

            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:5.1f}s) | "
                f"Loss={avg_total:.4f} (BCE={avg_bce:.4f}, SupCon={avg_supcon:.4f}) | "
                f"Val ACC={val_metrics['acc']*100:6.2f}% AP={val_metrics['ap']*100:6.2f}% "
                f"AUC={val_metrics['roc_auc']*100:6.2f}% BCE={val_metrics['bce']:.4f} | "
                f"LR={cur_lr:.2e}{marker}",
                flush=True,
            )

        if world_size > 1:
            dist.barrier()

    if rank == 0:
        total_time = time.time() - train_start
        hist_path = os.path.join(log_dir, "train_history.csv")
        with open(hist_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        print("=" * 72)
        print(f"Training completed in {total_time:.1f}s. Best checkpoint: Epoch {best_epoch} -> {ckpt_dir}/best_rine.pt")
        best_ckpt = torch.load(os.path.join(ckpt_dir, "best_rine.pt"), map_location="cpu")
        lw = np.array(best_ckpt["layer_weights"])
        top5 = np.argsort(lw)[::-1][:5]
        print("Top-5 learned CLIP layer weights (1-indexed):")
        for idx in top5:
            print(f"  Layer {idx + 1:02d}: {lw[idx]:.4f}")
        print("=" * 72, flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
