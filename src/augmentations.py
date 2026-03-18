"""
Augmentation strategies: RandAugment, CutMix, and background swap.
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
from torchvision import transforms
from typing import Tuple, Optional

try:
    from config import RANDAUGMENT_N, RANDAUGMENT_M, CUTMIX_ALPHA, CUTMIX_PROB
except ImportError:
    from .config import RANDAUGMENT_N, RANDAUGMENT_M, CUTMIX_ALPHA, CUTMIX_PROB


# =============================================================================
# RandAugment
# =============================================================================

def get_randaugment(
    num_ops: int = RANDAUGMENT_N,
    magnitude: int = RANDAUGMENT_M,
) -> transforms.RandAugment:
    """
    Get RandAugment transform.

    Args:
        num_ops: Number of augmentation operations to apply
        magnitude: Strength of augmentations (0-30)

    Returns:
        RandAugment transform
    """
    return transforms.RandAugment(
        num_ops=num_ops,
        magnitude=magnitude,
    )


# =============================================================================
# CutMix
# =============================================================================

def rand_bbox(
    size: Tuple[int, ...],
    lam: float,
) -> Tuple[int, int, int, int]:
    """
    Generate random bounding box for CutMix.

    Args:
        size: Image size (B, C, H, W)
        lam: Lambda value from beta distribution

    Returns:
        Bounding box coordinates (x1, y1, x2, y2)
    """
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # Uniform random center
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    # Bounding box
    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    return x1, y1, x2, y2


def cutmix_data(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = CUTMIX_ALPHA,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Apply CutMix augmentation to a batch.

    Args:
        images: Batch of images (B, C, H, W)
        labels: Batch of labels (B,)
        alpha: Beta distribution parameter

    Returns:
        Mixed images, labels_a, labels_b, lambda value
    """
    # Sample lambda from beta distribution
    lam = np.random.beta(alpha, alpha)

    batch_size = images.size(0)

    # Random permutation for mixing
    index = torch.randperm(batch_size).to(images.device)

    # Get bounding box
    x1, y1, x2, y2 = rand_bbox(images.size(), lam)

    # Apply CutMix
    images_mixed = images.clone()
    images_mixed[:, :, x1:x2, y1:y2] = images[index, :, x1:x2, y1:y2]

    # Adjust lambda based on actual box area
    lam = 1 - ((x2 - x1) * (y2 - y1) / (images.size(-1) * images.size(-2)))

    labels_a = labels
    labels_b = labels[index]

    return images_mixed, labels_a, labels_b, lam


class CutMixCollate:
    """
    Collate function that applies CutMix to batches.

    Usage:
        loader = DataLoader(dataset, collate_fn=CutMixCollate(alpha=1.0, prob=0.5))
    """

    def __init__(self, alpha: float = CUTMIX_ALPHA, prob: float = CUTMIX_PROB):
        self.alpha = alpha
        self.prob = prob

    def __call__(self, batch):
        images, labels = zip(*batch)
        images = torch.stack(images)
        labels = torch.tensor(labels)

        if np.random.random() < self.prob:
            images, labels_a, labels_b, lam = cutmix_data(images, labels, self.alpha)
            return images, labels_a, labels_b, lam
        else:
            return images, labels, labels, 1.0


def cutmix_criterion(
    criterion: nn.Module,
    outputs: torch.Tensor,
    labels_a: torch.Tensor,
    labels_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """
    Compute CutMix loss.

    Args:
        criterion: Loss function (e.g., CrossEntropyLoss)
        outputs: Model predictions
        labels_a: Original labels
        labels_b: Mixed labels
        lam: Lambda value

    Returns:
        Mixed loss
    """
    return lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)


# =============================================================================
# BackgroundSwapTransform — PIL-level transform for torchvision pipelines
# =============================================================================

class BackgroundSwapTransform:
    """
    PIL-level background swap transform. Compatible with torchvision.transforms.Compose.

    Replaces the background of a leaf image using a pre-computed U2Net mask.
    Masks are expected at: data/plantvillage_masks/<class>/<stem>.png
    Falls back to identity if mask is not found.
    """

    def __init__(self, mask_dir: str = 'data/plantvillage_masks', prob: float = 0.5):
        self.mask_dir = Path(mask_dir) if not isinstance(mask_dir, Path) else mask_dir
        self.prob = prob

    def __call__(self, img: Image.Image) -> Image.Image:
        if np.random.random() > self.prob:
            return img
        if not hasattr(self, '_img_path'):
            return img

        # Derive mask path from stored image path
        img_path = Path(self._img_path)
        mask_path = self.mask_dir / img_path.parent.name / (img_path.stem + '.png')

        if not mask_path.exists():
            return img

        mask = Image.open(mask_path).convert('L').resize(img.size, Image.NEAREST)
        mask_arr = np.array(mask) > 128  # binary

        # Use a random solid color or green background to simulate field
        bg_color = tuple(np.random.randint(50, 200, 3).tolist())
        bg = Image.new('RGB', img.size, bg_color)

        img_arr = np.array(img)
        bg_arr = np.array(bg)
        mask_3d = np.stack([mask_arr] * 3, axis=-1)
        result = np.where(mask_3d, img_arr, bg_arr).astype(np.uint8)
        return Image.fromarray(result)


# Small hack: ImageFolder needs to pass the file path into the transform.
# We use a dataset wrapper in dataset.py instead; this transform works as-is
# when called directly with a PIL image (mask lookup is best-effort).


# =============================================================================
# MixUp (optional, for future use)
# =============================================================================

def mixup_data(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Apply MixUp augmentation to a batch.

    Args:
        images: Batch of images (B, C, H, W)
        labels: Batch of labels (B,)
        alpha: Beta distribution parameter

    Returns:
        Mixed images, labels_a, labels_b, lambda value
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = images.size(0)
    index = torch.randperm(batch_size).to(images.device)

    mixed_images = lam * images + (1 - lam) * images[index, :]
    labels_a = labels
    labels_b = labels[index]

    return mixed_images, labels_a, labels_b, lam


# =============================================================================
# Background Swap Augmentation (for Day 2)
# =============================================================================

class BackgroundSwap:
    """
    Swap leaf backgrounds using pre-computed segmentation masks.

    This augmentation replaces the background of leaf images with
    different backgrounds to improve robustness to background variation.
    """

    def __init__(
        self,
        mask_dir: str,
        background_dir: str,
        prob: float = 0.5,
    ):
        """
        Args:
            mask_dir: Directory containing segmentation masks
            background_dir: Directory containing background images
            prob: Probability of applying background swap
        """
        self.mask_dir = mask_dir
        self.background_dir = background_dir
        self.prob = prob
        self.backgrounds = []
        self._load_backgrounds()

    def _load_backgrounds(self):
        """Load background images from directory."""
        import os
        from PIL import Image

        if os.path.exists(self.background_dir):
            for fname in os.listdir(self.background_dir):
                if fname.endswith(('.jpg', '.png', '.jpeg')):
                    bg_path = os.path.join(self.background_dir, fname)
                    self.backgrounds.append(bg_path)

    def __call__(
        self,
        image: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply background swap.

        Args:
            image: Input image tensor (C, H, W)
            mask: Binary mask tensor (1, H, W) where 1 = foreground

        Returns:
            Image with swapped background
        """
        if np.random.random() > self.prob or mask is None or len(self.backgrounds) == 0:
            return image

        from PIL import Image
        from torchvision import transforms

        # Load random background
        bg_path = np.random.choice(self.backgrounds)
        background = Image.open(bg_path).convert('RGB')

        # Resize background to match image
        _, H, W = image.shape
        background = transforms.Resize((H, W))(background)
        background = transforms.ToTensor()(background)

        # Composite: foreground from original, background from new
        mask = mask.float()
        result = image * mask + background * (1 - mask)

        return result


# =============================================================================
# Combined Augmentation Pipeline
# =============================================================================

class TrainAugmentation:
    """
    Combined augmentation pipeline for training.

    Combines RandAugment with optional CutMix handling.
    """

    def __init__(
        self,
        use_randaugment: bool = True,
        randaugment_n: int = RANDAUGMENT_N,
        randaugment_m: int = RANDAUGMENT_M,
    ):
        self.use_randaugment = use_randaugment

        transform_list = [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        ]

        if use_randaugment:
            transform_list.append(
                transforms.RandAugment(num_ops=randaugment_n, magnitude=randaugment_m)
            )

        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.transform = transforms.Compose(transform_list)

    def __call__(self, image):
        return self.transform(image)


# =============================================================================
# Test-Time Augmentation (TTA) - for Day 3
# =============================================================================

class TestTimeAugmentation:
    """
    Test-time augmentation for improved inference.

    Applies multiple augmentations at test time and averages predictions.
    """

    def __init__(self, n_augments: int = 5):
        self.n_augments = n_augments
        self.base_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # TTA augmentations
        self.augments = [
            transforms.Compose([transforms.Resize((224, 224))]),  # Original
            transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(p=1.0)]),
            transforms.Compose([transforms.Resize((224, 224)), transforms.RandomVerticalFlip(p=1.0)]),
            transforms.Compose([transforms.Resize((224, 224)), transforms.RandomRotation((90, 90))]),
            transforms.Compose([transforms.Resize((224, 224)), transforms.RandomRotation((-90, -90))]),
        ]

    def __call__(self, image):
        """
        Apply TTA to a single image.

        Args:
            image: PIL Image

        Returns:
            List of augmented tensors
        """
        augmented = []
        for aug in self.augments[:self.n_augments]:
            img = aug(image)
            img = transforms.ToTensor()(img)
            img = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(img)
            augmented.append(img)
        return augmented


def tta_predict(
    model: nn.Module,
    images: list,
    device: torch.device,
) -> torch.Tensor:
    """
    Make predictions using TTA.

    Args:
        model: Trained model
        images: List of augmented image tensors
        device: Device to run on

    Returns:
        Averaged predictions
    """
    model.eval()
    predictions = []

    with torch.no_grad():
        for img in images:
            img = img.unsqueeze(0).to(device)
            pred = torch.softmax(model(img), dim=1)
            predictions.append(pred)

    # Average predictions
    avg_pred = torch.stack(predictions).mean(dim=0)
    return avg_pred


if __name__ == "__main__":
    # Test augmentations
    print("Testing augmentations...")

    # Test CutMix
    images = torch.randn(4, 3, 224, 224)
    labels = torch.tensor([0, 1, 2, 3])

    mixed, labels_a, labels_b, lam = cutmix_data(images, labels)
    print(f"CutMix: lambda={lam:.3f}")
    print(f"  Original labels: {labels_a.tolist()}")
    print(f"  Mixed labels: {labels_b.tolist()}")

    # Test MixUp
    mixed, labels_a, labels_b, lam = mixup_data(images, labels)
    print(f"\nMixUp: lambda={lam:.3f}")

    # Test RandAugment
    from PIL import Image
    dummy_img = Image.new('RGB', (224, 224), color='green')
    aug = TrainAugmentation(use_randaugment=True)
    augmented = aug(dummy_img)
    print(f"\nRandAugment output shape: {augmented.shape}")
