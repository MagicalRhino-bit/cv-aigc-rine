# RINE & RINE-CV: AI-Generated Image Detection

基于 **RINE (ECCV 2024)** 的真假图像检测工程，以及融入《计算机视觉》核心课程思想的增强版 **RINE-CV (`v2_cv/`)**。完整多轮实验与消融记录见 [`EXPERIMENTS_SUMMARY.md`](EXPERIMENTS_SUMMARY.md)。

---

## 项目结构

```text
cv-aigc-rine/
├── dataset.py                    # 递归数据加载、大小写无关后缀、原像素循环平铺、训练增强与 10-View TTA
├── model.py                      # Baseline RINE: 冻结 CLIP ViT-L/14 + 24 层 TIE 融合 + SupCon 损失
├── train.py                      # 双卡 DDP + bf16 混合精度训练与内部验证选优
├── eval_benchmark.py             # 10-View TTA 评测与学术绘图（支持 --out_dir 与通用目录）
├── run.sh                        # Baseline 一键训练与评测脚本（锁定物理 GPU 2,3）
├── checkpoints/                  # Baseline 最优/末轮轻量 Head 权重（~1.3 MB/个）
├── logs/                         # Baseline 训练与 ProGAN-Train 评测日志
├── outputs_progan_train/         # Baseline ProGAN-Train 20 类评测结果与图表
│   ├── benchmark_summary.csv
│   ├── benchmark_acc_ap.png
│   └── layer_weights.png
├── EXPERIMENTS_SUMMARY.md        # 全部实验尝试与 CV 课程分析总结
└── v2_cv/                        # 计算机视觉课程增强版 RINE-CV
    ├── model_cv.py               # SRM 固定高通残差分支 + 16x16 ViT 空间 Patch 注意力 + 逐层 LayerNorm
    ├── train_cv.py               # 开放集代价敏感 BCE (pos_weight=4.0) + 留出 2 类压力验证
    ├── eval_cv.py                # 10-View TTA 评测与 Baseline 对比绘图
    ├── eval_cv_fast.py           # 单视角 CenterCrop 快速评测脚本
    ├── cv_analysis.py            # 2D FFT 频谱、SRM/Patch 注意力热力图、2D PCA 流形分析
    ├── run_v2.sh                 # RINE-CV 一键运行脚本
    ├── checkpoints/              # RINE-CV 最优/末轮轻量 Head 权重（~3.3 MB/个）
    ├── logs/                     # RINE-CV 训练与 ProGAN-Train 评测日志
    └── outputs_progan_train/     # RINE-CV ProGAN-Train 20 类评测结果与图表
        ├── benchmark_summary_v2.csv
        ├── benchmark_comparison.png
        └── layer_weights_v2.png
```

---

## 核心方法

### 1. Baseline RINE (ECCV 2024)
- **冻结视觉主干**：`openai/clip-vit-large-patch14` 完全冻结并锁定 `eval()` 模式，在 `torch.no_grad()` 与 `bf16` autocast 下提取全部 24 个 Transformer 层的 `[CLS]` 特征 `(B, 24, 1024)`。
- **TIE 自适应多层融合**：`Linear(1024, 256) + ReLU + Dropout(0.2)` 降维后通过可学习 `Softmax(alpha)` 加权融合 24 层特征，经 `Linear(256, 256) + ReLU + Dropout(0.2)` 分支输出二分类 logit 与 L2 归一化特征。
- **联合优化**：`BCEWithLogitsLoss + 0.1 * SupervisedContrastiveLoss (tau=0.07)`，`AdamW + CosineAnnealingLR`。
- **保真预处理与 10-View TTA**：禁用双线性 `Resize` 以保留高频伪影，小图采用原像素网格循环平铺（Tile）至 >= 224；训练期施加高斯模糊与内存级 JPEG 压缩增强；评测期采用 `FiveCrop(224) + 水平翻转` 10 视角概率均值。

### 2. RINE-CV (`v2_cv/`) 课程增强改进
1. **传统空间高通滤波融合（SRM Filter Bank）**：在亮度通道上固定 3 组零均值 5×5 高通残差核（离散拉普拉斯、3×3 SRM 残差、5×5 三阶 SRM 残差，截断 $T=3$），经轻量 3 层 CNN 与 CLIP 特征做可学习门控融合（配合 25% 模态丢弃防止过拟合）。
2. **局部空间纹理与可解释性（16×16 Spatial Patch Attention）**：复用 24 层空间 Patch Token 进行注意力池化捕捉局部伪影纹理，同时输出 16×16 空间热力图。
3. **特征流形对齐与开放集置信度校准**：逐层 `LayerNorm(1024)` + `alpha` 10× 学习率 + **开放集代价敏感 BCE (`pos_weight=4.0`)** + `Label Smoothing (0.05)` + 留出 2 个未见类别（`train`, `tvmonitor`）抗退化验证选优。

---

## ProGAN-Train 20 类别评测结果（10-View TTA，20,000 张）

| 模型 | 评测样本数 | Mean ACC (%) | Mean AP (%) | Mean ROC-AUC (%) | Real_ACC (%) | Fake_ACC (%) | 备注 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Baseline RINE** | 20,000 | **100.00** | **100.00** | **100.00** | 100.00 | 100.00 | 全部 20 类均 100.00% |
| **RINE-CV (`v2_cv`)** | 20,000 | **100.00** | **100.00** | **100.00** | 99.99 | 100.00 | 19 类 100.00%（含未见验证类 `train`、`tvmonitor`），`person` 类 99.90% |

### Baseline vs. RINE-CV 20 类别对比
![ProGAN-Train Comparison](v2_cv/outputs_progan_train/benchmark_comparison.png)

### Baseline RINE 20 类别 ACC & AP
![ProGAN-Train Baseline](outputs_progan_train/benchmark_acc_ap.png)

### 学到的 CLIP ViT-L/14 24 层权重分布（RINE-CV）
![Layer Weights](v2_cv/outputs_progan_train/layer_weights_v2.png)

---

## 快速运行

```bash
pip install -r requirements.txt

# 1. Baseline RINE 评测（以 ProGAN-Train 为例）
torchrun --nproc_per_node=2 eval_benchmark.py \
    --test_root /data/jdyuan/CV/train/progan_train \
    --work_dir "$PWD" \
    --out_dir "$PWD/outputs_progan_train" \
    --checkpoint "$PWD/checkpoints/best_rine.pt"

# 2. RINE-CV 评测（以 ProGAN-Train 为例）
torchrun --nproc_per_node=2 v2_cv/eval_cv.py \
    --test_root /data/jdyuan/CV/train/progan_train \
    --work_dir "$PWD/v2_cv" \
    --out_dir "$PWD/v2_cv/outputs_progan_train" \
    --base_summary "$PWD/outputs_progan_train/benchmark_summary.csv" \
    --checkpoint "$PWD/v2_cv/checkpoints/best_rine_cv.pt"
```
