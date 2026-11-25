"""Domain-shift robust data augmentations and D4 Test-Time Augmentation (TTA) helpers."""

import random
from typing import List, Tuple

import torch
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD


class RandomRot90:
    """Apply an exact lossless 0, 90, 180, or 270-degree rotation to a PIL image."""

    def __call__(self, img):
        k = random.randint(0, 3)
        if k == 0:
            return img
        return img.rotate(90 * k)


class RandomChannelGain:
    """Apply random multiplicative per-channel RGB gain shifts on a [0, 1] float tensor.

    Simulates sensor color casts (magenta, green, cyan shifts observed in ~25.6% of test images)
    so the backbone learns color-invariant galaxy morphology features.
    """

    def __init__(self, gain_range: Tuple[float, float] = (0.75, 1.25), p: float = 0.5):
        self.gain_range = gain_range
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.p:
            return tensor
        # Sample independent multiplicative scale factor per R/G/B channel
        gains = torch.empty(3, 1, 1, dtype=tensor.dtype).uniform_(
            self.gain_range[0], self.gain_range[1]
        )
        return torch.clamp(tensor * gains, 0.0, 1.0)


class RandomRGBNoise:
    """Inject additive per-pixel RGB Gaussian/speckle noise uniformly across all classes.

    Breaks the spurious training correlation where extreme RGB noise (hotpixel_mean > 12)
    appears in 99.7% of cases inside classes {2, 3, 5, 6}.
    """

    def __init__(self, std_range: Tuple[float, float] = (0.01, 0.08), p: float = 0.35):
        self.std_range = std_range
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.p:
            return tensor
        # Sample noise standard deviation uniformly per image and clamp back to valid [0, 1] range
        std = random.uniform(self.std_range[0], self.std_range[1])
        noise = torch.randn_like(tensor) * std
        return torch.clamp(tensor + noise, 0.0, 1.0)


def build_transforms(preset: str = "d4_baseline", img_size: int = 256):
    """Build (train_tfms, val_tfms) for a named augmentation preset."""
    # Optional resize step (no-op when running at native 256x256 resolution)
    resize_step = (
        [transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC)]
        if img_size != 256
        else []
    )
    normalize_step = [transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]

    # Deterministic validation and test preprocessing pipeline
    val_tfms = transforms.Compose(resize_step + [transforms.ToTensor()] + normalize_step)

    if preset == "d4_baseline":
        # Pure lossless D4 dihedral symmetries (used in E01 baseline & E02 cleaning ablation)
        train_tfms = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRot90(),
            ]
            + resize_step
            + [transforms.ToTensor()]
            + normalize_step
        )
    elif preset == "domain_shift_v1":
        # Targeted domain-shift pipeline addressing all EDA-identified test shifts:
        # 1) Geometric invariance (D4 + full 360-deg rotation + mild scale/translation)
        # 2) Strong hue/color & per-channel gain invariance (for ~25.6% color-shifted test images)
        # 3) Gaussian blur (for ~7-10% smooth/blurred test images with hotpixel_mean < 3.5)
        # 4) Uniform RGB noise across all classes (breaks {2,3,5,6} noise shortcut)
        # 5) RandomErasing cutout (builds robustness to rectangular occlusions)
        train_tfms = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRot90(),
                transforms.RandomAffine(
                    degrees=180.0,
                    translate=(0.06, 0.06),
                    scale=(0.90, 1.10),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.35, hue=0.20)],
                    p=0.70,
                ),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5, sigma=(0.4, 1.5))],
                    p=0.25,
                ),
            ]
            + resize_step
            + [
                transforms.ToTensor(),
                RandomChannelGain(gain_range=(0.75, 1.25), p=0.50),
                RandomRGBNoise(std_range=(0.01, 0.08), p=0.35),
            ]
            + normalize_step
            + [
                transforms.RandomErasing(p=0.20, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0.0),
            ]
        )
    else:
        raise ValueError(f"Unknown augmentation preset: '{preset}'. Expected 'd4_baseline' or 'domain_shift_v1'.")

    return train_tfms, val_tfms


def get_d4_tta_views(batch: torch.Tensor) -> List[torch.Tensor]:
    """Generate all 8 lossless dihedral D4 views (4 rotations x 2 flips) of a (B, C, H, W) tensor."""
    views = []
    # Apply 0, 90, 180, 270 degree rotations on original and horizontally flipped batches
    flipped = torch.flip(batch, dims=[3])
    for k in range(4):
        views.append(torch.rot90(batch, k=k, dims=[2, 3]))
        views.append(torch.rot90(flipped, k=k, dims=[2, 3]))
    return views
