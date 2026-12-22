#!/usr/bin/env bash
set -euo pipefail

# Strict GPU lock: physical GPUs 2 and 3 ONLY (never touch GPU 0 or 1)
export CUDA_VISIBLE_DEVICES=2,3
export OMP_NUM_THREADS=4
export HF_HOME="$HOME/cv_aigc_rine/hf_cache"
export HF_ENDPOINT="https://hf-mirror.com"

WORK_DIR="$HOME/cv_aigc_rine"
cd "$WORK_DIR"
mkdir -p checkpoints logs outputs/predictions

echo "============================================================"
echo "[1/3] Checking GPU 2 & 3 status via nvidia-smi"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "============================================================"
nvidia-smi --query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu --format=csv

# Use lowest best-effort I/O priority (ionice -c 2 -n 7) to avoid disk I/O contention
IO_PREFIX=""
if command -v ionice >/dev/null 2>&1; then
    IO_PREFIX="ionice -c 2 -n 7"
fi

echo ""
echo "============================================================"
echo "[2/3] Launching RINE (ECCV 2024) DDP Training on GPUs 2,3"
echo "============================================================"
$IO_PREFIX torchrun \
    --nproc_per_node=2 \
    --master_port=29537 \
    train.py \
    --work_dir "$WORK_DIR" \
    --num_workers 4 \
    2>&1 | tee logs/train.log

echo ""
echo "============================================================"
echo "[3/3] Launching 17-Generator 10-View TTA Benchmark Eval"
echo "============================================================"
$IO_PREFIX torchrun \
    --nproc_per_node=2 \
    --master_port=29538 \
    eval_benchmark.py \
    --work_dir "$WORK_DIR" \
    --checkpoint "$WORK_DIR/checkpoints/best_rine.pt" \
    --batch_size 32 \
    --num_workers 4 \
    2>&1 | tee logs/eval.log
