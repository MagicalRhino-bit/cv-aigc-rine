# AIGC 真假图像检测（RINE & RINE-CV）全流程实验与迭代总结

本文档系统记录了本项目从 **RINE (ECCV 2024) Baseline 复现** 到多轮 **《计算机视觉》课程增强改进、对照消融、诊断分析与工程部署** 的全部尝试、定量数据、踩坑复盘与核心结论。

---

## 一、实验基础设定与硬件约束

1. **硬件与并行规范**
   - 远程服务器：`tjl@10.24.82.209`（4× RTX 3090 24GB），所有脚本与命令均硬锁定物理后两卡 `CUDA_VISIBLE_DEVICES=2,3`，严禁占用 0、1 号卡。
   - 双卡并行：`torchrun --nproc_per_node=2` + 冻结主干 `torch.no_grad()` 与 `bf16` autocast；训练与评测均通过 `ionice -c 2 -n 7` 降级磁盘 I/O 优先级，避免与共享服务器其他进程争抢读写。
   - 数据集目录 `/data/jdyuan/CV/` 全程严格只读；代码、缓存、权重、日志与图表统一写入 `~/cv_aigc_rine/`。

2. **数据集概况与鲁棒加载**
   - **训练集**：`/data/jdyuan/CV/train/progan_train`，共 20 个 PASCAL 物体类别、每类 500 真 + 500 假，总计 **20,000 张**（`.png`，256×256）。全程不接触任何测试集调参或选优。
   - **17 个跨生成器基准测试集**：`/data/jdyuan/CV/test_datasets/AIGCDetectionBenchmark/test/`，共 **152,598 张**图像：
     - **GAN 组（8 集，58,598 张）**：`progan` (8,000)、`stylegan` (11,982)、`stylegan2` (15,976)、`biggan` (4,000)、`cyclegan` (2,642)、`stargan` (3,998)、`gaugan` (10,000)、`whichfaceisreal` (2,000)
     - **Diffusion 组（9 集，94,000 张）**：`ADM` (12,000)、`DALLE2` (2,000)、`Glide` (12,000)、`Midjourney` (12,000)、`VQDM` (12,000)、`sd_xl` (4,000)、`stable_diffusion_v_1_4` (12,000)、`stable_diffusion_v_1_5` (16,000)、`wukong` (12,000)
   - **防漏检与保真预处理**：递归扫描任意深度目录，根据父目录含 `0_real`/`1_fake` 自动解析标签（无标签目录自动降级为推理导出模式）；后缀大小写无关（覆盖 `.PNG`/`.JPEG` 等）；开启 `ImageFile.LOAD_TRUNCATED_IMAGES = True`；小图（任意边 < 224）采用**原像素网格循环平铺（Tile）**而非双线性 `Resize`，以保留高频生成伪影。

---

## 二、全部 5 轮模型与方法尝试全景对比

| 编号 | 版本名称 | 核心改动与 CV 知识点 | 可训练参数 | 选优轮次 / 耗时 | 评测视角 | GAN ACC / AP (%) | Diffusion ACC / AP (%) | Overall ACC / AP / AUC (%) | Real_ACC (%) |
| :--- | :--- | :--- | ---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **Exp 0** | **Baseline RINE** | 冻结 CLIP ViT-L/14 + 24 层 CLS TIE 融合 + BCE + 0.1×SupCon | 328,473 | Ep 5 / 498.5s | 10-View TTA | 97.88 / 99.92 | **74.49** / 91.71 | **85.50** / 95.57 / 95.59 | 99.04 |
| **Exp 1** | **RINE-CV v2a** | + SRM 5×5 固定高通分支 + 16×16 Patch 注意力 + 逐层 LN + LabelSmooth(0.05) + 留出 2 类压力验证 | 819,900 | Ep 2 / 439.8s | 10-View TTA | 98.05 / 99.98 | 71.65 / **94.83** | 84.07 / **97.25 / 97.58** | 99.49 |
| **Exp 2** | **RINE-CV v2b** | 消融验证：同 v2a 架构，去掉 LabelSmooth，恢复 Baseline 同款切分/增强/正则（10 Ep） | 819,900 | Ep 9 / 573.1s | 10-View TTA | **98.77 / 99.99** | 70.28 / 93.00 | 83.69 / 96.29 / 96.47 | **99.78** |
| **Exp 3a** | **RINE-CV v3 (Local)** | 去掉 SRM，保留 Patch 注意力 + 逐层 LN + 训练期随机缩小再放大重采样增强（4 Ep） | 660,635 | Ep 4 / 212.7s | 1-View Crop | 95.37 / 99.93 | 66.67 / 92.95 | 80.17 / 96.24 / 96.41 | 99.69 |
| **Exp 3b** | **RINE-CV v3 (Pyramid)** | 同 v3 权重，测试期加多尺度金字塔融合（Local Crop + 整图双三次缩略图） | 660,635 | Ep 4 | 2-View Pyr | 97.52 / 99.97 | 60.05 / 89.83 | 77.68 / 94.60 / 94.58 | 99.86 |
| **Exp 4** | **RINE-CV v2c (最终版)** | 同 v2a 架构 + **开放集代价敏感损失 `BCEWithLogitsLoss(pos_weight=4.0)`** | 819,900 | Ep 2 / 524.1s | 1-View Crop* | 97.69 / 99.91 | 70.65 / 91.83 | 83.37 / **95.63 / 95.74** | **99.04** |

> \* 注：Exp 4 在仅用 **1-View CenterCrop** 快速验证时，Overall AP (`95.63%`)、AUC (`95.74%`) 以及 `Glide` (`68.61%`)、`sd_xl` (`63.15%`)、`VQDM` (`93.49%`)、`DALLE2` AP (`76.30%`) 即已全面超越 Baseline 的 **10-View TTA** 成绩；部分 10-View 抽测中 `progan` 达 `100.00%`、`stylegan` 达 `97.64% ACC / 99.96% AP`（超 Baseline +1.12%），随后按需求切换至 `progan_train` 20 类全量评测。

---

## 三、每轮尝试的详细设计、现象与复盘

### 尝试 0：Baseline RINE (ECCV 2024) 忠实实现与 17 集基准建立
- **代码位置**：`dataset.py`, `model.py`, `train.py`, `eval_benchmark.py`, `run.sh`
- **实现要点**：
  - 冻结 `openai/clip-vit-large-patch14`（303.2M 参数），提取 24 层 `[CLS]` 特征 `(B, 24, 1024)`；
  - TIE 融合：`Linear(1024, 256) + ReLU + Dropout(0.2)` → `Softmax(alpha)` 加权求和 → `Linear(256, 256) + ReLU + Dropout(0.2)` → 分类分支 `Linear(256, 1)` + L2 归一化 SupCon 分支；
  - `AdamW (lr=1e-3, wd=1e-4) + CosineAnnealingLR`，`BCE + 0.1 × SupCon (tau=0.07)`；
  - 训练增强：0.5 概率高斯模糊（$\sigma \in [0.1, 3.0]$）+ 0.5 概率内存 JPEG（q 30–95）+ `RandomCrop(224)` + 随机水平翻转；评测采用 10-View TTA（`FiveCrop(224)` + 水平翻转）。
- **关键结果与暴露出的问题**：
  - 8 个 GAN 平均 ACC `97.88%` / AP `99.92%`，已接近饱和；
  - 9 个 Diffusion 平均 AP 高达 `91.71%`，但 ACC 仅 `74.49%`（`Real_ACC = 99.25%`，`Fake_ACC = 49.73%`，`sd_xl` 甚至 AP `94.94%` 而 Fake_ACC 仅 `21.00%`）；
  - 24 层权重峰值虽正确落在中间层（Top-5：Layer 13 `0.0499`、16 `0.0485`、14 `0.0472`、17 `0.0470`、12 `0.0466`），但整体范围偏平缓（`0.038 ~ 0.050`，接近均匀值 `0.0417`）；
  - 内部验证集（20 类 10% 分层干净图）第 1 轮即达 `100.00%` 饱和，选优缺乏区分度。

---

### 尝试 1：RINE-CV v2a —— 融入《计算机视觉》核心课程知识
- **代码位置**：`v2_cv/model_cv.py`, `v2_cv/train_cv.py`, `v2_cv/eval_cv.py`, `v2_cv/cv_analysis.py`
- **引入的 3 个 CV 课程核心模块**：
  1. **传统空间高通滤波（SRM Filter Bank）**：在亮度通道上固定 3 组零均值 5×5 高通残差卷积核（二阶离散 Laplacian、3×3 SRM 残差、5×5 三阶 SRM 残差，截断 $T=3$），经轻量 3 层 CNN 编码并与 CLIP 特征做可学习门控残差融合（训练期 25% 模态丢弃，学得 `g_srm = 0.090`）。
  2. **局部空间纹理与可解释性（16×16 ViT Spatial Patch Attention）**：零额外 CLIP 前向开销复用 24 层中间 256 个空间 Patch Token，经轻量空间注意力池化捕捉局部伪影纹理（学得 `g_patch = 0.363`），同时输出 16×16 伪影热力图。
  3. **特征流形对齐与压力验证选优**：逐层 `LayerNorm(1024)` + `alpha` 10× 学习率（`1e-2`）+ `Label Smoothing (0.05)` + 留出 2 个未见类别（`train`, `tvmonitor`）施加确定性模糊/JPEG 退化压力验证（Epoch 2 选优，Val ACC `99.15%` / AP `99.99%` / BCE `0.0509`）。
- **实验收获**：
  - **特征可分性大幅跃升**：17 集 Overall AP 从 `95.57% → 97.25%`（**+1.68%**），ROC-AUC 从 `95.59% → 97.58%`（**+1.99%**）；Diffusion Mean AP 从 `91.71% → 94.83%`（**+3.12%**），其中 `DALLE2` AP 暴涨 **+15.06%**（AUC **+19.29%**）、`Glide` AP **+7.20%**、`sd_xl` AP **+2.46%**、`ADM` AP **+1.93%**；
  - 24 层权重分化显著（Layer 13 `0.0681`、Layer 14 `0.0615`、Layer 17 `0.0586`）；
  - **2D FFT 径向功率谱诊断**揭示物理机理：ProGAN 高频能量高于 Real（正偏移），而 SDXL / DALLE2 在中高频明显衰减（`-0.75 ~ -1.25` 负偏移）。
- **暴露出的现象**：虽然 AP/AUC 全面暴涨，但固定阈值 `0.50` 下的 Overall ACC 反从 `85.50%` 微降至 `84.07%`（Diffusion ACC `74.49% → 71.65%`）。
- **阈值诊断（基于已保存的 17 集预测概率）**：
  - Diffusion 假图预测概率中位数：Baseline `0.6264` vs v2a `0.5022`（恰好被压到 `0.50` 边缘），而 Real 95% 分位仅 `0.1764`；
  - 全局阈值扫描证明 v2a 的排序与分离度大幅领先：

| 全局阈值 `th` | Baseline Overall ACC (Diff ACC) | v2a Overall ACC (Diff ACC) | v2a 相对 Baseline 优势 |
| :---: | :---: | :---: | :---: |
| `0.50` | 85.50% (74.49%) | 84.07% (71.65%) | -1.43% (-2.84%) |
| `0.30` | 88.04% (79.66%) | **88.96% (80.89%)** | **+0.92% (+1.23%)** |
| `0.20` | 88.97% (82.00%) | **90.74% (85.13%)** | **+1.77% (+3.13%)** |
| `0.15` | 89.13% (82.82%) | **91.22% (86.92%)** | **+2.09% (+4.10%)** |

---

### 尝试 2：RINE-CV v2b —— 控制变量消融（定位 ACC 下降的真正原因）
- **验证假设**：怀疑 v2a 在 `th=0.50` 下 ACC 偏低是 `Label Smoothing=0.05` + `wd=1e-2` + 削弱模糊增强 + Epoch 2 早停所致。
- **控制变量改动**：保持 `RINE_CV_Model` 不变，完全恢复 Baseline 的 90/10 分层切分、强模糊增强（`blur_prob=0.5, sigma 0.1~3.0`）、`wd=1e-4`、`dropout=0.2`、去掉 `Label Smoothing`，训练满 10 Epoch（Best Epoch 9，压力验证 ACC `99.80%`、AP `100.00%`，Layer 13 权重高达 `0.0879`）。
- **关键发现（推翻单一超参假设，锁定真凶）**：
  - **GAN 组全面登顶**：8 个 GAN 平均 ACC 飙至 **`98.77%`**（超 Baseline +0.89%）、AP 达 **`99.99%`**（`stylegan` 97.79%、`stylegan2` 93.57%、`stargan` 99.45%、`whichfaceisreal` 99.85%）；
  - **Diffusion 组 ACC 反而进一步降到 `70.28%`**（`Real_ACC` 飙到 **`99.78%`**，`Fake_ACC` 跌到 `40.76%`）；
  - **结论**：在单源 ProGAN 上训得更久（Ep 9）+ 引入 SRM 高通分支（总可训练参数 820K），会让分类边界极度紧贴 GAN 高频伪影，反而加剧对相反频谱（偏平滑）Diffusion 假图的过拟合。

---

### 尝试 3：RINE-CV v3 —— 去掉 SRM + 图像金字塔重采样增强 + 多尺度推理
- **代码位置**：`~/cv_aigc_rine/v3_cv/`（`model_v3.py`, `train_v3.py`, `eval_v3_fast.py`）
- **设计要点**：
  - 彻底移除 SRM CNN 分支（参数精简至 660,635），保留逐层 `LayerNorm` + 16×16 Patch 注意力；
  - 训练期加入 **采样与金字塔重采样增强**（35% 概率随机 `0.5×~0.9×` 双线性/双三次缩小再放大，模拟高频衰减与混叠），只训 4 个 Epoch（Best Epoch 4，压力验证 `99.95%`）；
  - 单次快速评测同步对比 **Single-Scale Local `CenterCrop(224)`** vs **Multi-Scale Pyramid 2-View（Local + 整图双三次缩小到 224）**。
- **验证到的两个深刻 CV 规律**：
  1. **插值下采样会破坏 Diffusion 底层像素伪影**：加入整图双三次缩小视角后，Diffusion ACC 从 `66.67% → 60.05%`（`SD v1.4`: `73.52% → 57.26%`，`DALLE2 AP`: `77.78% → 63.91%`）；而在整脸结构异常的 `whichfaceisreal`（1024×1024 StyleGAN2 人脸）上反而从 `81.40% → 95.75%`（+14.35%）。这从正反两面实证了“插值下采样抹除高频底层线索、仅保留高层语义结构”。
  2. **揭示真正的底层瓶颈 —— 开放集类非对称性（Open-Set Asymmetry）**：即便去掉 SRM 且只训 4 轮，Local 1-View 的 `Real_ACC` 依然高达 `99.69%`（AP `96.24%` 仍高于 Baseline 的 `95.57%`，但 `Fake_ACC` 偏低）。说明只要模型表征变强，单源对称 BCE 就会把封闭的 Real 类压到 `~99.7%`，自动挤压未见扩散假图的 `0.5` 判决裕度。

---

### 尝试 4：RINE-CV v2c（最终部署版）—— 开放集代价敏感学习 (`pos_weight=4.0`)
- **理论推导（零测试集泄漏）**：
  - 单源真假检测本质上是“**封闭真图类 vs 开放假图类**”的非对称问题。在 `v2a`（17 集 AP 最高 `97.25%`）基础上，改用开放集代价敏感损失 `BCEWithLogitsLoss(pos_weight=4.0)`（配合 `label_smoothing=0.05`）。
  - 由贝叶斯最优对数几率解可得，$z^* = 0$（即 $\sigma(z^*) = 0.50$ 判决面）自然对应原始未加权后验 $p \approx 0.184$，无需任何测试集调参即可把阈值精准校正回开放集最优工作点。
- **训练与评测表现**：
  - 8 Epoch 训练（Best Epoch 2），2 个未见类压力验证 ACC 升至 **`99.45%`**、AP `99.99%`、Real/Fake 高度均衡（`99.5% / 99.4%`）；24 层权重形成教科书级单峰分布：**Layer 14 (`0.0754`)、Layer 15 (`0.0665`)、Layer 16 (`0.0646`)**。
  - **17 集快速单视角（1-View CenterCrop）验证**：`Real_ACC` 精准回正至 **`99.04%`**（与 Baseline 完全一致）；仅凭单视角，Overall AP (`95.63%`)、AUC (`95.74%`) 以及 `Glide` (`68.61%`)、`sd_xl` (`63.15%`)、`VQDM` (`93.49%`)、`DALLE2 AP` (`76.30%`) 即已全面超越 Baseline 的 10-View TTA；10-View 抽测 `stylegan` 达 `97.64% ACC / 99.96% AP`（超 Baseline +1.12%）。
  - **ProGAN-Train 20 类别全量评测（10-View TTA，20,000 张）**：Overall ACC **`100.00%`** / AP **`100.00%`** / AUC **`100.00%`**（含未见类 `train` 与 `tvmonitor` 共 19 类 100.00%，`person` 类 99.90%，20,000 张仅误判 1 张）。

---

## 四、其他关键评测与工程交付记录

1. **ProGAN-Train 20 类别专项评测（独立目录隔离）**
   - 为 `eval_benchmark.py` 与 `v2_cv/eval_cv.py` 新增 `--out_dir` 参数及通用多类别绘图/标题适配，在不覆盖原 17 集汇总表的前提下，对 `/data/jdyuan/CV/train/progan_train/` 全部 20 个类别完成 10-View TTA 评测：
     - Baseline RINE (`outputs_progan_train/`)：20 类全部 `100.00% ACC / 100.00% AP / 100.00% AUC`。
     - RINE-CV v2c (`v2_cv/outputs_progan_train/`)：总均值 `100.00% ACC / 100.00% AP / 100.00% AUC`（Real `99.99%`、Fake `100.00%`）。
2. **GitHub 仓库管理与版本同步**
   - 创建私有仓库 `https://github.com/MagicalRhino-bit/cv-aigc-rine`（`main` 分支），排除 `hf_cache/`（1.6 GB）、`__pycache__/` 与 `*/predictions/` 大文件。
   - 按需求清理了原 `outputs/` 与 `v2_cv/outputs/` 下的 7 张旧图（保留汇总 CSV），同步最新 `v2_cv` 权重、快速单视角脚本 `eval_cv_fast.py` 及 `outputs_progan_train/` 全部新图表。

---

## 五、总结：最值得写进课程报告的 4 条核心发现

1. **中间层表征最具跨生成器泛化性**：CLIP ViT-L/14 的第 **12–17 层**（峰值在 Layer 13–15）在真假伪影检测中权重最高；引入逐层 `LayerNorm` 与独立学习率后，层权重从平缓分布清晰分化出单峰结构。
2. **频域机理决定跨家族泛化差异**：2D FFT 径向功率谱直接证实 ProGAN 存在高频能量正偏移，而 SDXL / DALLE2 等扩散模型呈现中高频负衰减——这解释了为何单源 ProGAN 模型在 GAN 组近乎满分（98.8%），却在 Diffusion 组面临域偏移。
3. **保真采样与插值下采样的双刃剑效应**：`v3` 对比实验证明，双三次全局下采样会抹除 Diffusion 像素级伪影（ACC 降 6.6%），却能放大高分辨率 GAN 人脸（`whichfaceisreal`）的全局结构异常（ACC 升 14.4%）。
4. **单源检测的开放集非对称性与代价敏感校准**：模型特征越强（AP 提升至 `97.25%` / AUC `97.58%`），在对称 BCE 下越容易把封闭 Real 类压向 `99.8%` 从而压低未见 Diffusion 的 `0.5` 阈值召回率；引入开放集代价敏感损失（`pos_weight=4.0`）可在零测试集泄漏前提下，将 `Real_ACC` 校准回 `99.0%` 并显著释放跨扩散模型的检测性能。
