#!/usr/bin/env bash
set -euo pipefail

# Hard lock strictly to physical GPUs 2 and 3
export CUDA_VISIBLE_DEVICES=2,3
export OMP_NUM_THREADS=4
export HF_HOME="$HOME/cv_aigc_rine/hf_cache"
export HF_ENDPOINT="https://hf-mirror.com"

V2_DIR="$HOME/cv_aigc_rine/v2_cv"
cd "$V2_DIR"
mkdir -p checkpoints logs outputs/predictions

IO_PREFIX=""
if command -v ionice >/dev/null 2>&1; then
    IO_PREFIX="ionice -c 2 -n 7"
fi

nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv

echo "[1/3] Training RINE-CV (8 epochs, GPUs 2,3)..."
$IO_PREFIX torchrun --nproc_per_node=2 --master_port=29547 train_cv.py --work_dir "$V2_DIR" --epochs 8 --num_workers 4 2>&1 | tee logs/train_cv.log

echo "[2/3] Evaluating RINE-CV on 17 Generators (10-View TTA, GPUs 2,3)..."
$IO_PREFIX torchrun --nproc_per_node=2 --master_port=29548 eval_cv.py --work_dir "$V2_DIR" --batch_size 32 --num_workers 4 2>&1 | tee logs/eval_cv.log

echo "[3/3] Generating CV Course Diagnostic Visuals..."
$IO_PREFIX python3 cv_analysis.py --work_dir "$V2_DIR" 2>&1 | tee logs/cv_analysis.log
