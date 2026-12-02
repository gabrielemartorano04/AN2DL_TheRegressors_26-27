"""Domain-shift robust data augmentations, MixUp, and D4 Test-Time Augmentation (TTA) helpers."""

import random
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

from src.config import IMAGENET_MEAN, IMAGENET_STD


class RandomRot90:
    """Apply an exact lossless 0, 90, 180, or 270-degree rotation to a PIL image."""

    def __call__(self, img):
        k = random.randint(0, 3)
        if k == 0:
            return img
        return img.rotate(90 * k)


class RandomReflectAffine:
    """Continuous rotation, scale, and translation using reflect padding (no black corners).

    Standard torchvision.transforms.RandomAffine defaults to fill=0, which introduces artificial
    pitch-black corner triangles against dark starry galaxy backgrounds (RGB ~30-40).
    Using cv2.BORDER_REFLECT_101 preserves natural sky background statistics around corners.
    """

    def __init__(
        self,
        degrees: float = 180.0,
        translate: float = 0.05,
        scale: Tuple[float, float] = (0.92, 1.08),
        p: float = 0.80,
    ):
        self.degrees = float(degrees)
        self.translate = float(translate)
        self.scale = scale
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img

        arr = np.asarray(img)
        h, w = arr.shape[:2]

        # Sample continuous affine parameters uniformly
        angle = random.uniform(-self.degrees, self.degrees)
        scale_factor = random.uniform(self.scale[0], self.scale[1])
        tx = random.uniform(-self.translate, self.translate) * w
        ty = random.uniform(-self.translate, self.translate) * h

        # Build 2x3 affine matrix around image center and apply translation
        center = (w * 0.5, h * 0.5)
        mat = cv2.getRotationMatrix2D(center, angle, scale_factor)
        mat[0, 2] += tx
        mat[1, 2] += ty

        # Warp with BORDER_REFLECT_101 to avoid artificial black corner edges
        warped = cv2.warpAffine(
            arr,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return Image.fromarray(warped)


class RandomChannelGain:
    """Apply random multiplicative per-channel RGB gain shifts on a [0, 1] float tensor.

    Simulates sensor color casts (magenta, green, cyan shifts observed in ~25.6% of test images)
    so the backbone learns color-invariant galaxy morphology features.
    """

    def __init__(self, gain_range: Tuple[float, float] = (0.70, 1.30), p: float = 0.45):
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


class RandomChannelPermutation:
    """Randomly permute RGB channels on a [0, 1] float tensor.

    Directly targets exact non-RGB channel orderings discovered in test_forensic_stats.csv
    where RBG (6.92% test vs 0.85% train, 8.1x) and BRG (6.27% test vs 0.78% train, 8.0x)
    and GRB/GBR/BGR (40.6% of test) cannot be reproduced exactly by HSV hue rotation alone.
    """

    _PERMS: Tuple[Tuple[int, int, int], ...] = (
        (0, 2, 1),  # RBG
        (1, 0, 2),  # GRB
        (1, 2, 0),  # GBR
        (2, 0, 1),  # BRG
        (2, 1, 0),  # BGR
    )

    def __init__(self, p: float = 0.15, grb_bias: bool = False):
        self.p = float(p)
        self.grb_bias = bool(grb_bias)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.p:
            return tensor
        if self.grb_bias:
            # Weight 65% toward {GRB, GBR, BGR} (40.6% of test) and 35% toward {RBG, BRG}
            perm = random.choices(self._PERMS, weights=[0.175, 0.25, 0.20, 0.175, 0.20], k=1)[0]
        else:
            perm = random.choice(self._PERMS)
        return tensor[list(perm), :, :]


class RandomSkyPedestalGamma:
    """Simulate dark-sky (bg_r < 28, 11.8% of test, 0% in train) and bright-sky background shifts.

    Operating on [0, 1] RGB tensors, either subtracts a sky pedestal with contrast gamma > 1
    (reproducing crisp pitch-black sky test cutouts) or adds mild sky lift with gamma < 1.
    """

    def __init__(self, p: float = 0.35, dark_prob: float = 0.58):
        self.p = float(p)
        self.dark_prob = float(dark_prob)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() >= self.p:
            return tensor
        if random.random() < self.dark_prob:
            # Dark-sky regime: subtract sky pedestal (~8..23 uint8) + mild contrast gamma stretch
            pedestal = random.uniform(0.03, 0.09)
            gamma = random.uniform(1.08, 1.38)
            out = torch.clamp((tensor - pedestal) / max(1.0 - pedestal, 0.5), 0.0, 1.0)
            return torch.clamp(out.pow(gamma), 0.0, 1.0)
        # Bright-sky regime: mild background lift (~5..18 uint8) + gentle gamma compression
        lift = random.uniform(0.02, 0.07)
        gamma = random.uniform(0.86, 0.98)
        out = torch.clamp(tensor.pow(gamma) + lift, 0.0, 1.0)
        return out


class RandomMultiScaleCrop:
    """Randomly crop a central/jittered 200..244px galaxy patch and resize back to 256px.

    Directly encodes ADVICE 29/11 multi-scale invariance during training (matching the E09b/E10
    crop_224 & crop_200 gains) while keeping full-frame context on the remaining images.
    """

    def __init__(self, min_crop: int = 200, max_crop: int = 244, p: float = 0.35, jitter_frac: float = 0.25):
        self.min_crop = int(min_crop)
        self.max_crop = int(max_crop)
        self.p = float(p)
        self.jitter_frac = float(jitter_frac)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        crop_sz = random.randint(min(self.min_crop, w), min(self.max_crop, w))
        max_off_x = max(0, w - crop_sz)
        max_off_y = max(0, h - crop_sz)
        # Keep crop tightly centered around the target center galaxy (AIRLab Official discussion/762918)
        cx = max_off_x // 2
        cy = max_off_y // 2
        jx = int(round(max_off_x * self.jitter_frac))
        jy = int(round(max_off_y * self.jitter_frac))
        left = max(0, min(max_off_x, cx + random.randint(-jx, jx)))
        top = max(0, min(max_off_y, cy + random.randint(-jy, jy)))
        cropped = img.crop((left, top, left + crop_sz, top + crop_sz))
        return cropped.resize((w, h), Image.Resampling.BICUBIC)


class RandomDownscaleBlur:
    """Apply physical optical defocus via bilinear downsampling followed by bicubic upscaling.

    Unlike a fixed 5x5 Gaussian kernel alone, downsampling to 55%-88% resolution and upscaling
    back reproduces telescope PSF / seeing softening matching the real test Laplacian variance
    distribution (50% of test < 712, 25% < 398 vs only 18.2% and 0.5% in normal clean train).
    """

    def __init__(self, scale_range: Tuple[float, float] = (0.55, 0.88), p: float = 0.30):
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.p = float(p)

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        scale = random.uniform(self.scale_range[0], self.scale_range[1])
        sw = max(16, int(round(w * scale)))
        sh = max(16, int(round(h * scale)))
        small = img.resize((sw, sh), Image.Resampling.BILINEAR)
        return small.resize((w, h), Image.Resampling.BICUBIC)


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


class DeterministicShiftedTransform:
    """Reproducible domain-shifted validation transform keyed by image index.

    Supports two evaluation regimes:
    - version='v1': legacy E03-E07 mirror (~26% hue/gain shift, ~10% blur, ~15% RGB noise).
    - version='v2': test-aligned ShiftedVal_v2 mirror matching real test statistics per ADVICE 27/11:
      * 50% optical smoothness/defocus matching real test laplacian_var (<712 in 50% of test, <398 in 25%):
        25% moderate RandomDownscaleBlur (0.72..0.88) + 25% strong defocus/blur (0.52..0.72 or GaussianBlur)
      * 26% color domain shift split cleanly into 13% exact RandomChannelPermutation (RBG/BRG/etc.)
        and 13% full-wheel hue/saturation/gain shift
      * 5% mild RGB sensor noise
    """

    def __init__(
        self,
        img_size: int = 256,
        seed: int = 2026,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
        version: str = "v1",
    ):
        self.img_size = int(img_size)
        self.seed = int(seed)
        self.mean = list(mean)
        self.std = list(std)
        self.version = str(version)
        if self.version not in ("v1", "v2"):
            raise ValueError(f"Unsupported DeterministicShiftedTransform version '{self.version}'. Expected 'v1' or 'v2'.")

    def _call_v1(self, img: Image.Image, idx: int) -> torch.Tensor:
        # Derive deterministic per-sample RNGs so evaluation is identical across runs and num_workers
        rng = random.Random(self.seed + int(idx))
        torch_gen = torch.Generator().manual_seed(self.seed + int(idx) * 1009)

        if self.img_size != 256:
            img = TF.resize(
                img,
                [self.img_size, self.img_size],
                interpolation=transforms.InterpolationMode.BICUBIC,
            )

        # 26% probability: strong full-wheel hue + saturation shift (magenta/green/cyan regimes)
        apply_color_shift = rng.random() < 0.26
        if apply_color_shift:
            hue_factor = rng.choice([-1.0, 1.0]) * rng.uniform(0.22, 0.50)
            sat_factor = rng.uniform(0.85, 1.45)
            bright_factor = rng.uniform(0.90, 1.15)
            img = TF.adjust_hue(img, hue_factor)
            img = TF.adjust_saturation(img, sat_factor)
            img = TF.adjust_brightness(img, bright_factor)

        # 10% probability: Gaussian blur simulating smooth/defocused test regime
        if rng.random() < 0.10:
            sigma = rng.uniform(0.8, 1.6)
            img = TF.gaussian_blur(img, kernel_size=[5, 5], sigma=[sigma, sigma])

        tensor = TF.to_tensor(img)

        # Apply per-channel multiplicative gain shift alongside color-shifted samples
        if apply_color_shift:
            gains = torch.tensor(
                [rng.uniform(0.70, 1.30) for _ in range(3)],
                dtype=tensor.dtype,
            ).view(3, 1, 1)
            tensor = torch.clamp(tensor * gains, 0.0, 1.0)

        # 15% probability: additive RGB sensor noise across all classes
        if rng.random() < 0.15:
            std = rng.uniform(0.02, 0.06)
            noise = torch.randn(tensor.shape, generator=torch_gen, dtype=tensor.dtype) * std
            tensor = torch.clamp(tensor + noise, 0.0, 1.0)

        return TF.normalize(tensor, mean=self.mean, std=self.std)

    def _call_v2(self, img: Image.Image, idx: int) -> torch.Tensor:
        # Derive deterministic per-sample RNGs so evaluation is identical across runs and num_workers
        rng = random.Random(self.seed + int(idx))
        torch_gen = torch.Generator().manual_seed(self.seed + int(idx) * 1009)

        # 1) Apply optical smoothness/defocus at native 256x256 BEFORE resizing to target img_size
        u_blur = rng.random()
        w, h = img.size
        if u_blur < 0.25:
            # Moderate optical softening matching test laplacian_var [398, 712)
            scale = rng.uniform(0.72, 0.88)
            sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
            img = img.resize((sw, sh), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BICUBIC)
        elif u_blur < 0.50:
            # Strong defocus/blur matching test laplacian_var [90, 398)
            if rng.random() < 0.50:
                scale = rng.uniform(0.52, 0.72)
                sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
                img = img.resize((sw, sh), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BICUBIC)
            else:
                sigma = rng.uniform(0.55, 1.35)
                img = TF.gaussian_blur(img, kernel_size=[5, 5], sigma=[sigma, sigma])

        # 2) Resize to backbone input resolution after simulating native sensor optical blur
        if self.img_size != w or self.img_size != h:
            img = TF.resize(
                img,
                [self.img_size, self.img_size],
                interpolation=transforms.InterpolationMode.BICUBIC,
            )

        # 3) 26% color domain shift split cleanly between exact channel swaps (13%) and hue shift (13%)
        u_col = rng.random()
        apply_perm = u_col < 0.13
        apply_hue = 0.13 <= u_col < 0.26
        if apply_hue:
            hue_factor = rng.choice([-1.0, 1.0]) * rng.uniform(0.22, 0.50)
            sat_factor = rng.uniform(0.85, 1.45)
            bright_factor = rng.uniform(0.90, 1.15)
            img = TF.adjust_hue(img, hue_factor)
            img = TF.adjust_saturation(img, sat_factor)
            img = TF.adjust_brightness(img, bright_factor)

        tensor = TF.to_tensor(img)

        if apply_perm:
            perm = rng.choice(RandomChannelPermutation._PERMS)
            tensor = tensor[list(perm), :, :]
        elif apply_hue:
            gains = torch.tensor(
                [rng.uniform(0.72, 1.28) for _ in range(3)],
                dtype=tensor.dtype,
            ).view(3, 1, 1)
            tensor = torch.clamp(tensor * gains, 0.0, 1.0)

        # 4) 5% mild additive RGB sensor noise (aligned with rare noisy test galaxies)
        if rng.random() < 0.05:
            std = rng.uniform(0.015, 0.04)
            noise = torch.randn(tensor.shape, generator=torch_gen, dtype=tensor.dtype) * std
            tensor = torch.clamp(tensor + noise, 0.0, 1.0)

        return TF.normalize(tensor, mean=self.mean, std=self.std)

    def __call__(self, img: Image.Image, idx: int) -> torch.Tensor:
        if self.version == "v2":
            return self._call_v2(img, idx)
        return self._call_v1(img, idx)


def build_transforms(
    preset: str = "d4_baseline",
    img_size: int = 256,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
):
    """Build (train_tfms, val_tfms) for a named augmentation preset and backbone normalization."""
    # Optional resize step (no-op when running at native 256x256 resolution)
    resize_step = (
        [transforms.Resize((img_size, img_size), interpolation=transforms.InterpolationMode.BICUBIC)]
        if img_size != 256
        else []
    )
    normalize_step = [transforms.Normalize(mean=list(mean), std=list(std))]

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
        # Legacy prototype domain-shift preset kept for backward compatibility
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
    elif preset == "domain_shift_v2":
        # E03+ production preset tailored to forensic EDA shifts without hurting normal-color features:
        # 1) Exact D4 symmetries + reflect-padded continuous affine rotation/scale/shift (zero black corners)
        # 2) Mild photometric jitter (p=0.55) + full-wheel hue=0.50 color shift (p=0.40) for magenta/green/cyan test regime
        # 3) Gaussian blur (p=0.25, sigma=0.4..1.8) for the ~7-10% smooth/blurred test images
        # 4) Per-channel RGB gain (0.70..1.30, p=0.45) + uniform RGB noise across all classes (breaks {2,3,5,6} shortcut)
        # 5) RandomErasing cutout (p=0.20) for occlusion/crop invariance
        train_tfms = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRot90(),
                RandomReflectAffine(degrees=180.0, translate=0.05, scale=(0.92, 1.08), p=0.80),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.18, contrast=0.20, saturation=0.25, hue=0.08)],
                    p=0.55,
                ),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.10, contrast=0.12, saturation=0.35, hue=0.50)],
                    p=0.40,
                ),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5, sigma=(0.4, 1.8))],
                    p=0.25,
                ),
            ]
            + resize_step
            + [
                transforms.ToTensor(),
                RandomChannelGain(gain_range=(0.70, 1.30), p=0.45),
                RandomRGBNoise(std_range=(0.01, 0.08), p=0.35),
            ]
            + normalize_step
            + [
                transforms.RandomErasing(p=0.20, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0),
            ]
        )
    elif preset == "domain_shift_v3":
        # E06+ forensic-calibrated preset refined from test_forensic_stats & E05 insights:
        # 1) D4 symmetries + reflect-padded affine warp (zero artificial corner borders)
        # 2) Mild photometric jitter (p=0.50) + full-wheel hue=0.50 (p=0.30) + exact RandomChannelPermutation(p=0.15)
        #    covering ~40.5% strong color/channel shifts (8x RBG/BRG prevalence in test) while keeping ~59.5% natural colors
        # 3) Higher Gaussian smoothing rate (p=0.40, sigma=0.30..1.65) matching globally 2.3x smoother test laplacian_var
        # 4) Moderated uniform RGB noise (p=0.25, std=0.01..0.06) to break {2,3,5,6} shortcut without blurring faint c0/c7 arms
        # 5) Mild RandomErasing (p=0.18) for occlusion robustness
        train_tfms = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRot90(),
                RandomReflectAffine(degrees=180.0, translate=0.05, scale=(0.92, 1.08), p=0.80),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.18, contrast=0.20, saturation=0.22, hue=0.06)],
                    p=0.50,
                ),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.10, contrast=0.12, saturation=0.30, hue=0.50)],
                    p=0.30,
                ),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5, sigma=(0.30, 1.65))],
                    p=0.40,
                ),
            ]
            + resize_step
            + [
                transforms.ToTensor(),
                RandomChannelPermutation(p=0.15),
                RandomChannelGain(gain_range=(0.72, 1.28), p=0.40),
                RandomRGBNoise(std_range=(0.01, 0.06), p=0.25),
            ]
            + normalize_step
            + [
                transforms.RandomErasing(p=0.18, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0.0),
            ]
        )
    elif preset == "domain_shift_v4":
        # E08+ optical-defocus & sharpness-calibrated preset targeting the 48x test shift on lap < 398:
        # 1) D4 symmetries + reflect-padded continuous affine warp
        # 2) Mild photometric jitter (p=0.50) + full-wheel hue=0.50 (p=0.30) + RandomChannelPermutation (p=0.15)
        # 3) Physical RandomDownscaleBlur (0.55..0.88x -> 256, p=0.30) + GaussianBlur (p=0.30, sigma=0.30..1.65)
        #    covering ~51% smooth/defocused training views matching test's 50% laplacian_var < 712
        # 4) Gentle uniform RGB noise (p=0.20, std=0.01..0.05) + mild RandomErasing (p=0.15)
        train_tfms = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRot90(),
                RandomReflectAffine(degrees=180.0, translate=0.05, scale=(0.92, 1.08), p=0.80),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.18, contrast=0.20, saturation=0.22, hue=0.06)],
                    p=0.50,
                ),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.10, contrast=0.12, saturation=0.30, hue=0.50)],
                    p=0.30,
                ),
                RandomDownscaleBlur(scale_range=(0.55, 0.88), p=0.30),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5, sigma=(0.30, 1.65))],
                    p=0.30,
                ),
            ]
            + resize_step
            + [
                transforms.ToTensor(),
                RandomChannelPermutation(p=0.15),
                RandomChannelGain(gain_range=(0.72, 1.28), p=0.40),
                RandomRGBNoise(std_range=(0.01, 0.05), p=0.20),
            ]
            + normalize_step
            + [
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0.0),
            ]
        )
    elif preset == "domain_shift_v5":
        # E11+ forensic-complete Noisy Student preset closing ALL 4 deficits discovered in E09b/E10:
        # 1) D4 symmetries + reflect-padded affine + RandomMultiScaleCrop (200..244px, p=0.35, ADVICE 29/11)
        # 2) Extended physical RandomDownscaleBlur (0.35..0.88x = ~90..225px, p=0.35) covering the ~92.7px FFT cutoff
        #    on Test Ultra-Blurry (lap < 200, 9.4% of test) + mild GaussianBlur (p=0.25)
        # 3) GRB/GBR/BGR-biased RandomChannelPermutation (p=0.22) + hue=0.50 (p=0.30) + wider ChannelGain (0.68..1.32)
        #    directly targeting the -4.70% GRB/GBR/BGR performance gap (40.6% of test)
        # 4) RandomSkyPedestalGamma (p=0.35) covering Dark-Sky (bg_r < 28, 11.8% of test, 0% in train) & Bright-Sky
        # 5) Mild uniform RGB noise (p=0.18) + RandomErasing (p=0.15)
        train_tfms = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRot90(),
                RandomReflectAffine(degrees=180.0, translate=0.05, scale=(0.92, 1.08), p=0.80),
                RandomMultiScaleCrop(min_crop=200, max_crop=244, p=0.35),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.18, contrast=0.20, saturation=0.24, hue=0.06)],
                    p=0.50,
                ),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.10, contrast=0.12, saturation=0.32, hue=0.50)],
                    p=0.30,
                ),
                RandomDownscaleBlur(scale_range=(0.35, 0.88), p=0.35),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5, sigma=(0.30, 1.65))],
                    p=0.25,
                ),
            ]
            + resize_step
            + [
                transforms.ToTensor(),
                RandomChannelPermutation(p=0.22, grb_bias=True),
                RandomChannelGain(gain_range=(0.68, 1.32), p=0.45),
                RandomSkyPedestalGamma(p=0.35, dark_prob=0.58),
                RandomRGBNoise(std_range=(0.01, 0.05), p=0.18),
            ]
            + normalize_step
            + [
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.10), ratio=(0.3, 3.3), value=0.0),
            ]
        )
    elif preset == "domain_shift_v5b":
        # E11b upgraded Student preset combining E11a forensics + AIRLab Official 762918 + ADVICE 01/12:
        # 1) Tighter center-galaxy alignment (translate=0.03, MultiScaleCrop jitter_frac=0.12) because host
        #    explicitly confirmed the label ALWAYS refers to the center galaxy even with corner companions
        # 2) Boosted GRB/GBR/BGR channel permutation (p=0.25) to close the remaining +4.0% GRB error gap
        # 3) Lighter RandomErasing (p=0.10) per ADVICE 01/12 Regularisation alongside calibrated Gen-2 soft PLs
        train_tfms = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRot90(),
                RandomReflectAffine(degrees=180.0, translate=0.03, scale=(0.93, 1.08), p=0.80),
                RandomMultiScaleCrop(min_crop=200, max_crop=244, p=0.35, jitter_frac=0.12),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.18, contrast=0.20, saturation=0.24, hue=0.06)],
                    p=0.50,
                ),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.10, contrast=0.12, saturation=0.32, hue=0.50)],
                    p=0.30,
                ),
                RandomDownscaleBlur(scale_range=(0.35, 0.88), p=0.35),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5, sigma=(0.30, 1.65))],
                    p=0.22,
                ),
            ]
            + resize_step
            + [
                transforms.ToTensor(),
                RandomChannelPermutation(p=0.25, grb_bias=True),
                RandomChannelGain(gain_range=(0.68, 1.32), p=0.45),
                RandomSkyPedestalGamma(p=0.35, dark_prob=0.58),
                RandomRGBNoise(std_range=(0.01, 0.045), p=0.15),
            ]
            + normalize_step
            + [
                transforms.RandomErasing(p=0.10, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0.0),
            ]
        )
    elif preset == "domain_shift_v6":
        # E12d+ labeled-train preset: domain_shift_v5b with stronger, tighter center-galaxy multi-scale crop
        # matching the c224/c200 dominance and center-galaxy labeling guarantee.
        train_tfms = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRot90(),
                RandomReflectAffine(degrees=180.0, translate=0.03, scale=(0.93, 1.08), p=0.80),
                RandomMultiScaleCrop(min_crop=184, max_crop=244, p=0.45, jitter_frac=0.10),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.18, contrast=0.20, saturation=0.24, hue=0.06)],
                    p=0.50,
                ),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.10, contrast=0.12, saturation=0.32, hue=0.50)],
                    p=0.30,
                ),
                RandomDownscaleBlur(scale_range=(0.35, 0.88), p=0.35),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=5, sigma=(0.30, 1.65))],
                    p=0.22,
                ),
            ]
            + resize_step
            + [
                transforms.ToTensor(),
                RandomChannelPermutation(p=0.25, grb_bias=True),
                RandomChannelGain(gain_range=(0.68, 1.32), p=0.45),
                RandomSkyPedestalGamma(p=0.35, dark_prob=0.58),
                RandomRGBNoise(std_range=(0.01, 0.045), p=0.15),
            ]
            + normalize_step
            + [
                transforms.RandomErasing(p=0.10, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0.0),
            ]
        )
    elif preset == "domain_shift_pl_v6":
        # Dedicated Noisy Student preset for real test pseudo-labels: omits RandomDownscaleBlur
        # and RandomSkyPedestalGamma because test images already exhibit real optical defocus and dark-sky shifts.
        train_tfms = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                RandomRot90(),
                RandomReflectAffine(degrees=180.0, translate=0.03, scale=(0.93, 1.08), p=0.80),
                RandomMultiScaleCrop(min_crop=184, max_crop=244, p=0.45, jitter_frac=0.10),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.12, contrast=0.14, saturation=0.18, hue=0.04)],
                    p=0.45,
                ),
                transforms.RandomApply(
                    [transforms.GaussianBlur(kernel_size=3, sigma=(0.20, 0.70))],
                    p=0.10,
                ),
            ]
            + resize_step
            + [
                transforms.ToTensor(),
                RandomChannelPermutation(p=0.10, grb_bias=False),
                RandomChannelGain(gain_range=(0.82, 1.18), p=0.30),
                RandomRGBNoise(std_range=(0.005, 0.025), p=0.12),
            ]
            + normalize_step
            + [
                transforms.RandomErasing(p=0.10, scale=(0.02, 0.08), ratio=(0.3, 3.3), value=0.0),
            ]
        )
    else:
        raise ValueError(
            f"Unknown augmentation preset: '{preset}'. "
            "Expected 'd4_baseline', 'domain_shift_v1', 'domain_shift_v2', 'domain_shift_v3', 'domain_shift_v4', 'domain_shift_v5', 'domain_shift_v5b', 'domain_shift_v6', or 'domain_shift_pl_v6'."
        )

    return train_tfms, val_tfms


def mixup_batch(
    imgs: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 10,
    alpha: float = 0.2,
    p: float = 0.35,
    label_smoothing: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply optional batch MixUp (AN2DL Lecture 07) paired with uniform label smoothing.

    Always returns soft target distributions of shape (B, num_classes) so a unified soft-target
    cross-entropy objective handles both MixUp and standard label-smoothed batches seamlessly.
    """
    one_hot = F.one_hot(targets.long(), num_classes=num_classes).float()
    if label_smoothing > 0.0:
        smooth_targets = (1.0 - float(label_smoothing)) * one_hot + float(label_smoothing) / float(num_classes)
    else:
        smooth_targets = one_hot

    if random.random() >= float(p) or float(alpha) <= 0.0 or imgs.size(0) < 2:
        return imgs, smooth_targets

    lam = float(np.random.beta(float(alpha), float(alpha)))
    perm = torch.randperm(imgs.size(0), device=imgs.device)
    mixed_imgs = lam * imgs + (1.0 - lam) * imgs[perm]
    mixed_targets = lam * smooth_targets + (1.0 - lam) * smooth_targets[perm]
    return mixed_imgs, mixed_targets


def get_d4_tta_views(batch: torch.Tensor, n_views: int = 8) -> List[torch.Tensor]:
    """Generate 4 or 8 lossless dihedral D4 views of a (B, C, H, W) tensor.

    - n_views=8: all 4 rotations (0, 90, 180, 270) x original + horizontal flip.
    - n_views=4: balanced fast subset [orig, rot90, rot180, hflip] for rapid test TTA.
    """
    n_views = int(n_views)
    if n_views == 8:
        views = []
        flipped = torch.flip(batch, dims=[3])
        for k in range(4):
            views.append(torch.rot90(batch, k=k, dims=[2, 3]))
            views.append(torch.rot90(flipped, k=k, dims=[2, 3]))
        return views
    if n_views == 4:
        return [
            batch,
            torch.rot90(batch, k=1, dims=[2, 3]),
            torch.rot90(batch, k=2, dims=[2, 3]),
            torch.flip(batch, dims=[3]),
        ]
    raise ValueError(f"Unsupported D4 TTA view count: {n_views}. Expected 4 or 8.")
