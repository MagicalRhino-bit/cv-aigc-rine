import io
import math
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFile, ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

# Allow loading slightly truncated images safely
ImageFile.LOAD_TRUNCATED_IMAGES = True

VALID_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

TRAIN_ROOT = "/data/jdyuan/CV/train/progan_train"
TEST_BENCHMARK_ROOT = "/data/jdyuan/CV/test_datasets/AIGCDetectionBenchmark/test"

GENERATORS_ORDER = [
    "progan",
    "stylegan",
    "stylegan2",
    "biggan",
    "cyclegan",
    "stargan",
    "gaugan",
    "whichfaceisreal",
    "ADM",
    "DALLE2",
    "Glide",
    "Midjourney",
    "VQDM",
    "sd_xl",
    "stable_diffusion_v_1_4",
    "stable_diffusion_v_1_5",
    "wukong",
]

GAN_GENERATORS = {
    "progan",
    "stylegan",
    "stylegan2",
    "biggan",
    "cyclegan",
    "stargan",
    "gaugan",
    "whichfaceisreal",
}

DIFFUSION_GENERATORS = {
    "ADM",
    "DALLE2",
    "Glide",
    "Midjourney",
    "VQDM",
    "sd_xl",
    "stable_diffusion_v_1_4",
    "stable_diffusion_v_1_5",
    "wukong",
}


def scan_image_directory(root_dir: str) -> Tuple[List[Tuple[str, int, str]], bool]:
    """Recursively scan root_dir for image files with case-insensitive extensions.

    Automatically assigns labels by inspecting parent directory path components:
      - '0_real' -> label 0
      - '1_fake' -> label 1
      - otherwise -> label -1 (unlabeled)

    Returns:
      samples: sorted list of (abs_path, label, rel_path)
      has_labels: True if labeled samples (0_real/1_fake) are found;
                  False if directory is pure unlabeled (auto-switches to unlabeled inference mode).
    """
    labeled_samples: List[Tuple[str, int, str]] = []
    unlabeled_samples: List[Tuple[str, int, str]] = []

    root_dir = os.path.abspath(root_dir)
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames.sort()
        rel_dir = os.path.relpath(dirpath, root_dir)
        parts = [] if rel_dir == "." else rel_dir.split(os.sep)

        if "0_real" in parts:
            label = 0
        elif "1_fake" in parts:
            label = 1
        else:
            label = -1

        for fname in sorted(filenames):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VALID_EXTS:
                continue
            abs_path = os.path.join(dirpath, fname)
            rel_path = fname if rel_dir == "." else os.path.join(rel_dir, fname)
            if label in (0, 1):
                labeled_samples.append((abs_path, label, rel_path))
            else:
                unlabeled_samples.append((abs_path, -1, rel_path))

    if len(labeled_samples) > 0:
        labeled_samples.sort(key=lambda x: x[2])
        return labeled_samples, True
    else:
        unlabeled_samples.sort(key=lambda x: x[2])
        return unlabeled_samples, False


def build_progan_train_val_split(
    train_root: str = TRAIN_ROOT,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> Tuple[List[Tuple[str, int, str]], List[Tuple[str, int, str]], int]:
    """Stratified train/val split from progan_train by (category, label).

    Never touches any test set.
    Returns (train_samples, val_samples, total_count).
    """
    samples, has_labels = scan_image_directory(train_root)
    if not has_labels:
        raise RuntimeError(f"No 0_real/1_fake labeled samples found under {train_root}")

    groups: Dict[Tuple[str, int], List[Tuple[str, int, str]]] = {}
    for item in samples:
        _, label, rel_path = item
        cat = rel_path.split(os.sep)[0]
        groups.setdefault((cat, label), []).append(item)

    rng = random.Random(seed)
    train_list: List[Tuple[str, int, str]] = []
    val_list: List[Tuple[str, int, str]] = []

    for key in sorted(groups.keys()):
        group_items = list(groups[key])
        rng.shuffle(group_items)
        n_val = max(1, int(round(len(group_items) * val_ratio)))
        val_list.extend(group_items[:n_val])
        train_list.extend(group_items[n_val:])

    train_list.sort(key=lambda x: x[2])
    val_list.sort(key=lambda x: x[2])
    return train_list, val_list, len(samples)


def tile_if_small(img: Image.Image, min_size: int = 224) -> Image.Image:
    """Fidelity-preserving cyclic pixel-grid tiling when width or height < min_size.

    Never uses bilinear/bicubic resize so high-frequency artifacts are preserved.
    """
    w, h = img.size
    if w >= min_size and h >= min_size:
        return img
    arr = np.asarray(img)
    reps_h = math.ceil(min_size / h)
    reps_w = math.ceil(min_size / w)
    if arr.ndim == 3:
        tiled = np.tile(arr, (reps_h, reps_w, 1))
    else:
        tiled = np.tile(arr, (reps_h, reps_w))
    return Image.fromarray(tiled)


class FidelityTrainTransform:
    """Training preprocessing for RINE:
    - With p=0.5: Gaussian blur (sigma in [0.1, 3.0])
    - With p=0.5: In-memory JPEG compression (quality in [30, 95])
    - Cyclic pixel tiling if H < 224 or W < 224 (no bilinear Resize)
    - RandomCrop(224) + RandomHorizontalFlip + CLIP normalization
    """

    def __init__(
        self,
        crop_size: int = 224,
        blur_prob: float = 0.5,
        jpeg_prob: float = 0.5,
        blur_sigma_range: Tuple[float, float] = (0.1, 3.0),
        jpeg_quality_range: Tuple[int, int] = (30, 95),
    ):
        self.crop_size = crop_size
        self.blur_prob = blur_prob
        self.jpeg_prob = jpeg_prob
        self.blur_sigma_range = blur_sigma_range
        self.jpeg_quality_range = jpeg_quality_range
        self.random_crop = transforms.RandomCrop(crop_size)
        self.random_hflip = transforms.RandomHorizontalFlip(p=0.5)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        if random.random() < self.blur_prob:
            sigma = random.uniform(self.blur_sigma_range[0], self.blur_sigma_range[1])
            img = img.filter(ImageFilter.GaussianBlur(radius=sigma))

        if random.random() < self.jpeg_prob:
            quality = random.randint(self.jpeg_quality_range[0], self.jpeg_quality_range[1])
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")

        img = tile_if_small(img, self.crop_size)
        img = self.random_crop(img)
        img = self.random_hflip(img)
        tensor = self.to_tensor(img)
        return self.normalize(tensor)


class FidelityValTransform:
    """Validation preprocessing: cyclic pixel tiling (if < 224) + CenterCrop(224) + CLIP norm."""

    def __init__(self, crop_size: int = 224):
        self.crop_size = crop_size
        self.center_crop = transforms.CenterCrop(crop_size)
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = tile_if_small(img, self.crop_size)
        img = self.center_crop(img)
        return self.normalize(self.to_tensor(img))


class FidelityTenCropTransform:
    """10-View TTA preprocessing: cyclic pixel tiling (if < 224) + FiveCrop(224) + horizontal flips."""

    def __init__(self, crop_size: int = 224):
        self.crop_size = crop_size
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD)

    def __call__(self, img: Image.Image) -> torch.Tensor:
        img = tile_if_small(img, self.crop_size)
        crops = TF.five_crop(img, (self.crop_size, self.crop_size))
        views = list(crops) + [TF.hflip(c) for c in crops]
        tensors = [self.normalize(self.to_tensor(v)) for v in views]
        return torch.stack(tensors, dim=0)  # (10, 3, 224, 224)


class ImageDetectionDataset(Dataset):
    """Dataset returning (image_tensor, label, rel_path) with robust PIL RGB loading."""

    def __init__(
        self,
        samples: List[Tuple[str, int, str]],
        transform=None,
    ):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label, rel_path = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        return img, label, rel_path
