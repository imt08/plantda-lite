"""
Dataset loaders for PlantVillage and PlantDoc datasets.
"""

import os
from pathlib import Path
from typing import Optional, Tuple, List

import torch
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image

try:
    from config import (
        PLANTVILLAGE_DIR,
        PLANTDOC_DIR,
        IMAGE_SIZE,
        MEAN,
        STD,
        VAL_SPLIT,
        BATCH_SIZE,
        NUM_WORKERS,
        DEBUG_MAX_SAMPLES,
    )
except ImportError:
    from .config import (
        PLANTVILLAGE_DIR,
        PLANTDOC_DIR,
        IMAGE_SIZE,
        MEAN,
        STD,
        VAL_SPLIT,
        BATCH_SIZE,
        NUM_WORKERS,
        DEBUG_MAX_SAMPLES,
    )


def get_train_transforms(use_randaugment: bool = False, use_bgswap: bool = False) -> transforms.Compose:
    """Get training transforms with optional RandAugment and background swap."""
    transform_list = [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
    ]

    if use_randaugment:
        from augmentations import get_randaugment
        transform_list.append(get_randaugment())

    if use_bgswap:
        from augmentations import BackgroundSwapTransform
        transform_list.append(BackgroundSwapTransform())

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    return transforms.Compose(transform_list)


def get_val_transforms() -> transforms.Compose:
    """Get validation/test transforms (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


class CachedImageFolder(ImageFolder):
    """
    ImageFolder with RAM caching. Loads all images into memory on first epoch
    to eliminate repeated JPEG decoding overhead on subsequent epochs.
    """

    def __init__(self, root, transform=None):
        super().__init__(root=root, transform=transform)
        self._cache: dict = {}
        print(f"  Caching {len(self.samples)} images into RAM...")
        for idx, (path, _) in enumerate(self.samples):
            self._cache[idx] = self.loader(path)
        print(f"  Cache ready.")

    def __getitem__(self, index):
        img = self._cache[index]
        target = self.targets[index]
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target


class PlantVillageDataset(CachedImageFolder):
    """
    PlantVillage dataset wrapper.

    Expected directory structure:
    plantvillage/
    ├── Apple___Apple_scab/
    │   ├── image1.jpg
    │   └── ...
    ├── Apple___Black_rot/
    └── ...
    """

    def __init__(
        self,
        root: str = str(PLANTVILLAGE_DIR),
        transform: Optional[transforms.Compose] = None,
        split: str = "train",
    ):
        if transform is None:
            transform = get_train_transforms() if split == "train" else get_val_transforms()

        super().__init__(root=root, transform=transform)
        self.split = split


class PlantDocDataset(CachedImageFolder):
    """
    PlantDoc dataset wrapper with RAM caching.

    Expected directory structure:
    plantdoc/
    ├── test/
    │   ├── Apple_Scab/
    │   └── ...
    └── train/  (optional, we mainly use test for zero-shot eval)
    """

    def __init__(
        self,
        root: str = str(PLANTDOC_DIR),
        transform: Optional[transforms.Compose] = None,
        split: str = "test",
    ):
        if transform is None:
            transform = get_val_transforms()

        # PlantDoc has train/test subdirectories
        data_path = os.path.join(root, split) if os.path.exists(os.path.join(root, split)) else root

        super().__init__(root=data_path, transform=transform)
        self.split = split


def get_class_mapping(plantvillage_classes: List[str], plantdoc_classes: List[str]) -> dict:
    """
    Create mapping between PlantVillage and PlantDoc class names.

    PlantVillage format: "Apple___Apple_scab"
    PlantDoc format: "Apple Scab" or "Apple_Scab"

    Returns dict mapping PlantDoc class index to PlantVillage class index.
    """
    # Normalize class names for matching
    def normalize(name: str) -> str:
        return name.lower().replace("___", "_").replace(" ", "_").replace("-", "_")

    pv_normalized = {normalize(c): i for i, c in enumerate(plantvillage_classes)}
    mapping = {}

    for pd_idx, pd_class in enumerate(plantdoc_classes):
        pd_norm = normalize(pd_class)
        # Try exact match first
        if pd_norm in pv_normalized:
            mapping[pd_idx] = pv_normalized[pd_norm]
        else:
            # Try partial matching
            for pv_norm, pv_idx in pv_normalized.items():
                if pd_norm in pv_norm or pv_norm in pd_norm:
                    mapping[pd_idx] = pv_idx
                    break

    return mapping


def get_plantvillage_loaders(
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    use_randaugment: bool = False,
    use_bgswap: bool = False,
    debug: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Get PlantVillage train and validation data loaders.

    Args:
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes
        use_randaugment: Whether to use RandAugment
        debug: If True, use only DEBUG_MAX_SAMPLES samples

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create full dataset
    full_dataset = PlantVillageDataset(
        transform=get_train_transforms(use_randaugment, use_bgswap),
        split="train"
    )

    # Split into train/val
    total_size = len(full_dataset)
    val_size = int(total_size * VAL_SPLIT)
    train_size = total_size - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Apply validation transforms to val set
    val_dataset.dataset.transform = get_val_transforms()

    # Debug mode: use subset
    if debug:
        train_indices = list(range(min(DEBUG_MAX_SAMPLES, len(train_dataset))))
        val_indices = list(range(min(DEBUG_MAX_SAMPLES // 10, len(val_dataset))))
        train_dataset = Subset(train_dataset, train_indices)
        val_dataset = Subset(val_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
    )

    return train_loader, val_loader


def get_plantdoc_loader(
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    split: str = "test",
    debug: bool = False,
) -> DataLoader:
    """
    Get PlantDoc data loader for zero-shot evaluation.

    Args:
        batch_size: Batch size
        num_workers: Number of worker processes
        split: "train" or "test"
        debug: If True, use only DEBUG_MAX_SAMPLES samples

    Returns:
        DataLoader for PlantDoc
    """
    dataset = PlantDocDataset(split=split)

    if debug:
        indices = list(range(min(DEBUG_MAX_SAMPLES, len(dataset))))
        dataset = Subset(dataset, indices)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return loader


def get_unlabeled_plantdoc_loader(
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    debug: bool = False,
    transductive: bool = False,
) -> DataLoader:
    """
    Get PlantDoc loader for domain adaptation (unlabeled, for MMD).

    We use PlantDoc images without labels for unsupervised domain adaptation.

    Args:
        batch_size: Batch size
        num_workers: Number of worker processes
        debug: If True, use only DEBUG_MAX_SAMPLES samples
        transductive: If True, use ALL PlantDoc images (train + test) for MMD.
                      This matches MSUN's evaluation protocol where the same
                      images are used for domain adaptation and evaluation.
                      If False (default), use only train split (inductive protocol).

    Returns:
        DataLoader for unlabeled PlantDoc
    """
    if transductive:
        # Load both train and test splits and combine them
        print("  Loading PlantDoc in transductive mode (train + test combined)...")
        try:
            train_dataset = PlantDocDataset(split="train")
            test_dataset = PlantDocDataset(split="test")
            # Combine datasets using ConcatDataset
            from torch.utils.data import ConcatDataset
            dataset = ConcatDataset([train_dataset, test_dataset])
            print(f"  Combined dataset: {len(dataset)} images (train: {len(train_dataset)}, test: {len(test_dataset)})")
        except FileNotFoundError:
            print("  Warning: Could not load both splits, falling back to test only")
            dataset = PlantDocDataset(split="test")
    else:
        # Use train split only (inductive protocol - our default)
        try:
            dataset = PlantDocDataset(split="train")
        except FileNotFoundError:
            dataset = PlantDocDataset(split="test")

    if debug:
        indices = list(range(min(DEBUG_MAX_SAMPLES, len(dataset))))
        dataset = Subset(dataset, indices)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )

    return loader


def get_dataset_info(dataset_name: str = "plantvillage") -> dict:
    """Get information about a dataset."""
    if dataset_name == "plantvillage":
        dataset = PlantVillageDataset()
        return {
            "name": "PlantVillage",
            "num_classes": len(dataset.classes),
            "num_samples": len(dataset),
            "classes": dataset.classes,
        }
    elif dataset_name == "plantdoc":
        dataset = PlantDocDataset()
        return {
            "name": "PlantDoc",
            "num_classes": len(dataset.classes),
            "num_samples": len(dataset),
            "classes": dataset.classes,
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


if __name__ == "__main__":
    # Test dataset loading
    print("Testing dataset loading...")

    # Check if data directories exist
    print(f"\nPlantVillage dir exists: {PLANTVILLAGE_DIR.exists()}")
    print(f"PlantDoc dir exists: {PLANTDOC_DIR.exists()}")

    if PLANTVILLAGE_DIR.exists():
        info = get_dataset_info("plantvillage")
        print(f"\nPlantVillage: {info['num_samples']} samples, {info['num_classes']} classes")

        train_loader, val_loader = get_plantvillage_loaders(debug=True)
        print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

        # Test one batch
        images, labels = next(iter(train_loader))
        print(f"Batch shape: {images.shape}, Labels shape: {labels.shape}")

    if PLANTDOC_DIR.exists():
        info = get_dataset_info("plantdoc")
        print(f"\nPlantDoc: {info['num_samples']} samples, {info['num_classes']} classes")
