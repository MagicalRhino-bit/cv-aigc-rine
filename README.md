# RINE & RINE-CV: Cross-Generator AI-Generated Image Detection

基于 **RINE (ECCV 2024)** 的真假图像检测与跨生成器泛化评测工程，以及融入《计算机视觉》核心课程思想的增强版 **RINE-CV (`v2_cv/`)**。

项目仅在 **ProGAN (20,000 张)** 单源训练集上训练，零样本评测涵盖 **8 个 GAN + 9 个 Diffusion（共 17 个生成模型、152,598 张图像）** 的跨领域基准测试集。

---

## 项目结构

```text
cv-aigc-rine/
├── dataset.py                    # 递归数据加载、大小写无关后缀、原像素循环平铺、训练增强与 10-View TTA
├── model.py                      # Baseline RINE: 冻结 CLIP ViT-L/14 + 24 层 TIE 融合 + SupCon 损失
├── train.py                      # 双卡 DDP + bf16 混合精度训练与内部验证选优
├── eval_benchmark.py             # 17 个生成模型 10-View TTA 基准评测与学术绘图
├── run.sh                        # Baseline 一键训练与评测脚本（锁定物理 GPU 2,3）
├── checkpoints/                  # Baseline 最优/末轮轻量 Head 权重（~1.3 MB/个）
├── logs/                         # Baseline 训练与评测日志
├── outputs/                      # Baseline 汇总表与学术图表
│   ├── benchmark_summary.csv
│   ├── layer_weights.png
│   └── benchmark_acc_ap.png
└── v2_cv/                        # 计算机视觉课程增强版 RINE-CV
    ├── model_cv.py               # SRM 固定高通残差分支 + 16x16 ViT 空间 Patch 注意力 + 逐层 LayerNorm
    ├── train_cv.py               # 留出 2 个未见类别抗退化验证 + Label Smoothing (0.05) + alpha 10x LR
    ├── eval_cv.py                # 17 集 10-View TTA 同口径评测与 Baseline 对比绘图
    ├── cv_analysis.py            # 2D FFT 频谱、SRM/Patch 注意力热力图、2D PCA 流形与概率校准分析
    ├── run_v2.sh                 # RINE-CV 一键训练、评测与诊断分析脚本
    ├── checkpoints/              # RINE-CV 最优/末轮轻量 Head 权重（~3.3 MB/个）
    ├── logs/                     # RINE-CV 训练、评测与分析日志
    └── outputs/                  # RINE-CV 汇总表与全套 CV 分析图表
        ├── benchmark_summary_v2.csv
        ├── benchmark_comparison.png
        ├── layer_weights_v2.png
        ├── cv_fft_spectrum.png
        ├── cv_srm_patch_vis.png
        └── cv_feature_calibration.png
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
3. **特征流形对齐与置信度校准**：逐层 `LayerNorm(1024)` + `alpha` 10× 学习率 + `Label Smoothing (0.05)` + 留出 2 个未见类别（`train`, `tvmonitor`）抗退化验证选优。

---

## 17 跨生成器基准评测结果（10-View TTA）

| Generator | Group | Samples | Base ACC (%) | **RINE-CV ACC (%)** | Base AP (%) | **RINE-CV AP (%)** | Base AUC (%) | **RINE-CV AUC (%)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `progan` | GAN | 8,000 | 100.00 | **100.00** | 100.00 | **100.00** | 100.00 | **100.00** |
| `stylegan` | GAN | 11,982 | 96.52 | 95.37 | 99.88 | **99.96** | 99.88 | **99.96** |
| `stylegan2` | GAN | 15,976 | 91.22 | **91.63** | 99.50 | **99.95** | 99.45 | **99.95** |
| `biggan` | GAN | 4,000 | 99.50 | **99.67** | 99.98 | **99.99** | 99.98 | **99.99** |
| `cyclegan` | GAN | 2,642 | 99.02 | **99.28** | 99.98 | 99.94 | 99.98 | 99.95 |
| `stargan` | GAN | 3,998 | 97.75 | **99.17** | 100.00 | 99.99 | 100.00 | 99.99 |
| `gaugan` | GAN | 10,000 | 99.94 | 99.92 | 100.00 | **100.00** | 100.00 | **100.00** |
| `whichfaceisreal` | GAN | 2,000 | 99.05 | **99.35** | 99.99 | **99.99** | 99.99 | **99.99** |
| `ADM` | Diffusion | 12,000 | 76.63 | 74.90 | 94.80 | **96.73** | 94.47 | **96.77** |
| `DALLE2` | Diffusion | 2,000 | 51.85 | 51.60 | 62.46 | **77.52** | 62.15 | **81.44** |
| `Glide` | Diffusion | 12,000 | 62.94 | **66.38** | 85.33 | **92.53** | 85.23 | **92.66** |
| `Midjourney` | Diffusion | 12,000 | 65.68 | 63.18 | 93.05 | **94.48** | 93.62 | **94.95** |
| `VQDM` | Diffusion | 12,000 | 93.11 | 91.79 | 98.90 | **99.27** | 98.76 | **99.19** |
| `sd_xl` | Diffusion | 4,000 | 60.35 | **61.60** | 94.94 | **97.40** | 95.40 | **97.84** |
| `stable_diffusion_v_1_4` | Diffusion | 12,000 | 85.95 | 77.06 | 98.56 | 98.30 | 98.69 | 98.59 |
| `stable_diffusion_v_1_5` | Diffusion | 16,000 | 85.72 | 76.63 | 98.37 | 98.20 | 98.48 | 98.47 |
| `wukong` | Diffusion | 12,000 | 88.20 | 81.70 | 98.99 | **99.00** | 99.00 | **99.10** |
| **GAN Mean (8)** | **Summary** | **58,598** | 97.88 | **98.05** | 99.92 | **99.98** | 99.91 | **99.98** |
| **Diffusion Mean (9)** | **Summary** | **94,000** | 74.49 | 71.65 | 91.71 | **94.83** | 91.76 | **95.45** |
| **Overall Mean (17)** | **Summary** | **152,598** | 85.50 | 84.07 | 95.57 | **97.25** | 95.59 | **97.58** |

---

## 可视化分析

### Baseline vs. RINE-CV 跨生成器对比
![Benchmark Comparison](v2_cv/outputs/benchmark_comparison.png)

### 学到的 CLIP ViT-L/14 24 层权重分布（RINE-CV）
![Layer Weights](v2_cv/outputs/layer_weights_v2.png)

### 2D FFT 径向功率谱分析（Real vs. GAN vs. Diffusion）
![FFT Spectrum](v2_cv/outputs/cv_fft_spectrum.png)

### SRM 5×5 高通残差与 ViT 16×16 空间注意力热力图
![SRM & Patch Attention](v2_cv/outputs/cv_srm_patch_vis.png)

### 256-d 特征流形（2D PCA）与 Diffusion 概率校准分布
![Feature Space & Calibration](v2_cv/outputs/cv_feature_calibration.png)

### ProGAN-Train 20 类别评测结果（10-View TTA，20,000 张）
- **Baseline RINE**：20 类均达到 `100.00% ACC / 100.00% AP / 100.00% AUC`（详见 `outputs_progan_train/benchmark_summary.csv`）。
- **RINE-CV (`v2_cv`)**：19 类（含训练期留出未见类别 `train`、`tvmonitor`）达到 `100.00% ACC / 100.00% AP`，`person` 类 `99.90% ACC`（20,000 张仅误判 1 张），总均值 `100.00% ACC / 100.00% AP`（详见 `v2_cv/outputs_progan_train/benchmark_summary_v2.csv`）。

![ProGAN-Train Comparison](v2_cv/outputs_progan_train/benchmark_comparison.png)

---

## 快速运行

```bash
pip install -r requirements.txt

# 1. 运行 Baseline RINE 训练与 17 集 10-View TTA 评测（锁定 GPU 2,3）
bash run.sh

# 2. 运行 RINE-CV 课程增强版训练、17 集评测与 CV 诊断分析
bash v2_cv/run_v2.sh
```
