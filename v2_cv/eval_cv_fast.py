import os

# Hard lock strictly to physical GPUs 2 and 3 before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = "2,3"
os.environ.setdefault("HF_HOME", os.path.expanduser("~/cv_aigc_rine/hf_cache"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import argparse
import sys
import time
from typing import Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dataset import (
    DIFFUSION_GENERATORS,
    FidelityValTransform,
    GAN_GENERATORS,
    GENERATORS_ORDER,
    ImageDetectionDataset,
    TEST_BENCHMARK_ROOT,
    scan_image_directory,
)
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
def eval_1view(model, gen_dir, batch_size, num_workers, device, rank, world_size):
    samples, _ = scan_image_directory(gen_dir)
    shard = samples[rank::world_size]
    ds = ImageDetectionDataset(shard, transform=FidelityValTransform(224))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    loc_l, loc_p = [], []
    model.eval()
    for imgs, labels, _ in loader:
        logits, _ = model(imgs.to(device, non_blocking=True))
        loc_p.append(torch.sigmoid(logits).cpu().numpy())
        loc_l.append(labels.numpy())

    l_arr = np.concatenate(loc_l) if loc_l else np.empty(0, dtype=np.int64)
    p_arr = np.concatenate(loc_p) if loc_p else np.empty(0, dtype=np.float64)

    if world_size > 1:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, (l_arr, p_arr))
        if rank == 0:
            return np.concatenate([g[0] for g in gathered]), np.concatenate([g[1] for g in gathered])
        return np.empty(0), np.empty(0)
    return l_arr, p_arr


def main():
    parser = argparse.ArgumentParser(description="Fast 1-View CenterCrop 17-Generator Eval for RINE-CV")
    parser.add_argument("--work_dir", type=str, default=os.path.expanduser("~/cv_aigc_rine/v2_cv"))
    parser.add_argument("--test_root", type=str, default=TEST_BENCHMARK_ROOT)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    rank, local_rank, world_size = init_distributed()
    device = torch.device(f"cuda:{local_rank}")

    ckpt_path = os.path.join(args.work_dir, "checkpoints", "best_rine_cv.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = RINE_CV_Model(backbone_name=ckpt.get("backbone", "openai/clip-vit-large-patch14")).to(device)
    model.load_trainable_state_dict(ckpt["trainable_state_dict"])
    model.eval()

    if rank == 0:
        print("=" * 90)
        print(f"RINE-CV Fast 1-View CenterCrop 17-Generator Eval | Epoch={ckpt.get('epoch')}, pos_weight={ckpt.get('pos_weight')}")
        print("=" * 90, flush=True)

    rows = []
    t_all = time.time()
    for idx, gen in enumerate(GENERATORS_ORDER, start=1):
        gen_dir = os.path.join(args.test_root, gen)
        if not os.path.isdir(gen_dir):
            continue
        t0 = time.time()
        labels, probs = eval_1view(model, gen_dir, args.batch_size, args.num_workers, device, rank, world_size)
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            m = compute_binary_metrics(labels, probs)
            group = "GAN" if gen in GAN_GENERATORS else "Diffusion"
            rows.append({"Generator": gen, "Group": group, "N": len(labels), **{k: v * 100.0 for k, v in m.items()}})
            print(
                f"[{idx:02d}/17] {gen:<23} ({group:<9}) N={len(labels):>6d} | "
                f"ACC={m['acc']*100:6.2f}% AP={m['ap']*100:6.2f}% AUC={m['roc_auc']*100:6.2f}% "
                f"Real={m['real_acc']*100:6.2f}% Fake={m['fake_acc']*100:6.2f}% | {time.time()-t0:4.1f}s",
                flush=True,
            )

    if rank == 0:
        gan = [r for r in rows if r["Group"] == "GAN"]
        dif = [r for r in rows if r["Group"] == "Diffusion"]
        print("-" * 90)
        for name, sub in [("GAN Mean (8)     ", gan), ("Diffusion Mean(9)", dif), ("Overall Mean (17)", rows)]:
            print(
                f"  {name}: ACC={np.mean([r['acc'] for r in sub]):6.2f}% | "
                f"AP={np.mean([r['ap'] for r in sub]):6.2f}% | "
                f"AUC={np.mean([r['roc_auc'] for r in sub]):6.2f}% | "
                f"Real={np.mean([r['real_acc'] for r in sub]):6.2f}% | "
                f"Fake={np.mean([r['fake_acc'] for r in sub]):6.2f}%"
            )
        print("=" * 90)
        print(f"Fast 1-View eval time: {(time.time() - t_all)/60.0:.2f} min", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
