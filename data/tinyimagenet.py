"""
data/tinyimagenet.py
--------------------
Loads TinyImageNet dataset using ImageFolder format.
Expected dataset structure:
    dataset/
        train/  (class subfolders)
        val/    (class subfolders)
"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_loaders(data_root: str = "dataset", batch_size: int = 32):
    """
    Returns train and validation DataLoaders for TinyImageNet.

    Args:
        data_root: Path to the dataset folder (contains train/ and val/)
        batch_size: Number of samples per batch

    Returns:
        train_loader, val_loader
    """

    # Standard ImageNet-style normalization
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    # Training transforms: resize to 64x64, convert to tensor, normalize
    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    # Validation transforms: same (no augmentation needed)
    val_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    # Load datasets from disk using ImageFolder
    train_dataset = datasets.ImageFolder(
        root=f"{data_root}/train",
        transform=train_transform
    )
    val_dataset = datasets.ImageFolder(
        root=f"{data_root}/val",
        transform=val_transform
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,          # Shuffle training data each epoch
        num_workers=2,         # Parallel data loading workers
        pin_memory=True        # Speeds up GPU transfers
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,         # No need to shuffle validation
        num_workers=2,
        pin_memory=True
    )

    print(f"[Data] Train samples: {len(train_dataset)}, "
          f"Val samples: {len(val_dataset)}, "
          f"Classes: {len(train_dataset.classes)}")

    return train_loader, val_loader
