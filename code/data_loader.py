"""
CIFAR-10 Data Loading and Preprocessing

This module handles loading the CIFAR-10 dataset and applying necessary
preprocessing (normalization). It provides clean interfaces for both
training and test data.

Author: CS523 Fall 2025 Project Team
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import numpy as np


# CIFAR-10 Statistics (computed from training set)
# These are standard values used in most CIFAR-10 research
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)  # RGB channel means
CIFAR10_STD = (0.2470, 0.2435, 0.2616)   # RGB channel standard deviations


def get_cifar10_test_loader(batch_size=128, num_workers=4, download=True, data_dir='./data'):
    """
    Get DataLoader for CIFAR-10 test set with standard normalization.

    Args:
        batch_size (int): Number of images per batch
        num_workers (int): Number of subprocesses for data loading
        download (bool): Whether to download CIFAR-10 if not present
        data_dir (str): Directory to store/load CIFAR-10 data

    Returns:
        DataLoader: PyTorch DataLoader for test set
        Dataset: The underlying test dataset

    Example:
        >>> test_loader, test_dataset = get_cifar10_test_loader(batch_size=256)
        >>> for images, labels in test_loader:
        >>>     # images shape: [256, 3, 32, 32]
        >>>     # labels shape: [256]
        >>>     predictions = model(images)
    """
    # Define preprocessing transforms
    # Only normalization is applied (no augmentation for test set)
    transform_test = transforms.Compose([
        transforms.ToTensor(),  # Convert PIL Image to tensor [0, 1]
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),  # Normalize to ~N(0, 1)
    ])

    # Load CIFAR-10 test dataset
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,  # Test set
        download=download,
        transform=transform_test
    )

    # Create DataLoader for efficient batching
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # Don't shuffle test set for reproducibility
        num_workers=num_workers,
        pin_memory=True  # Speeds up GPU transfer
    )

    return test_loader, test_dataset


def get_cifar10_test_images_raw(num_samples=None, data_dir='./data'):
    """
    Get raw CIFAR-10 test images as PIL Images (no normalization).
    Useful for applying corruptions before normalization.

    Args:
        num_samples (int, optional): Number of samples to load (None = all 10,000)
        data_dir (str): Directory containing CIFAR-10 data

    Returns:
        list: List of tuples (PIL.Image, label)

    Example:
        >>> images_and_labels = get_cifar10_test_images_raw(num_samples=100)
        >>> pil_image, label = images_and_labels[0]
        >>> # Now you can apply corruptions to pil_image
    """
    # Load without any transforms to get raw PIL Images
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=None  # No preprocessing
    )

    # Get subset if requested
    if num_samples is not None:
        num_samples = min(num_samples, len(test_dataset))
        indices = range(num_samples)
        images_and_labels = [test_dataset[i] for i in indices]
    else:
        images_and_labels = list(test_dataset)

    return images_and_labels


class CorruptedCIFAR10Dataset(Dataset):
    """
    Custom Dataset for corrupted CIFAR-10 images.

    This allows you to apply corruptions on-the-fly during data loading,
    or load pre-generated corrupted images.

    Args:
        images (list): List of PIL Images
        labels (list): List of integer labels (0-9)
        corruption_fn (callable, optional): Function to apply to each image
        normalize (bool): Whether to apply standard CIFAR-10 normalization

    Example:
        >>> from corruptions import apply_gaussian_blur
        >>> images, labels = get_cifar10_test_images_raw()
        >>>
        >>> # Create dataset with blur corruption
        >>> def blur_fn(img):
        >>>     return apply_gaussian_blur(img, severity=0.5)
        >>>
        >>> corrupted_dataset = CorruptedCIFAR10Dataset(
        >>>     images=[img for img, _ in images],
        >>>     labels=[label for _, label in images],
        >>>     corruption_fn=blur_fn
        >>> )
        >>>
        >>> loader = DataLoader(corrupted_dataset, batch_size=128)
    """

    def __init__(self, images, labels, corruption_fn=None, normalize=True):
        """Initialize corrupted dataset."""
        self.images = images  # List of PIL Images
        self.labels = labels  # List of integer labels
        self.corruption_fn = corruption_fn  # Optional corruption function
        self.normalize = normalize

        # Normalization transform
        if self.normalize:
            self.normalize_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
            ])
        else:
            self.normalize_transform = transforms.ToTensor()

    def __len__(self):
        """Return dataset size."""
        return len(self.images)

    def __getitem__(self, idx):
        """
        Get a single item from the dataset.

        Args:
            idx (int): Index

        Returns:
            tuple: (image_tensor, label)
                - image_tensor: [3, 32, 32] normalized tensor
                - label: integer class label (0-9)
        """
        # Get image and label
        image = self.images[idx]
        label = self.labels[idx]

        # Apply corruption if specified
        if self.corruption_fn is not None:
            image = self.corruption_fn(image)

        # Convert to tensor and normalize
        image_tensor = self.normalize_transform(image)

        return image_tensor, label


def get_class_names():
    """
    Get CIFAR-10 class names.

    Returns:
        list: List of 10 class names

    Example:
        >>> class_names = get_class_names()
        >>> print(class_names[0])  # 'airplane'
    """
    return [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]


def denormalize_image(normalized_tensor):
    """
    Reverse CIFAR-10 normalization for visualization.

    Args:
        normalized_tensor (torch.Tensor): Normalized image tensor [3, 32, 32]

    Returns:
        torch.Tensor: Denormalized tensor in range [0, 1]

    Example:
        >>> # After getting a batch from DataLoader
        >>> images, labels = next(iter(test_loader))
        >>> img = images[0]  # Shape: [3, 32, 32], normalized
        >>> img_display = denormalize_image(img)
        >>> # Now you can use img_display with matplotlib
    """
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)

    # Reverse normalization: x_original = x_normalized * std + mean
    denormalized = normalized_tensor * std + mean

    # Clip to [0, 1] range for safe display
    denormalized = torch.clamp(denormalized, 0, 1)

    return denormalized


if __name__ == "__main__":
    """
    Test the data loading functions.
    Run this file directly to verify CIFAR-10 loading works:
        python code/data_loader.py
    """
    print("Testing CIFAR-10 data loading...")

    # Test 1: Load test set with DataLoader
    print("\nTest 1: Loading test set with DataLoader...")
    test_loader, test_dataset = get_cifar10_test_loader(batch_size=128)
    print(f"  Test dataset size: {len(test_dataset)} images")
    print(f"  Number of batches: {len(test_loader)}")

    # Get one batch
    images, labels = next(iter(test_loader))
    print(f"  Batch shape: {images.shape}")  # Should be [128, 3, 32, 32]
    print(f"  Labels shape: {labels.shape}")  # Should be [128]
    print(f"  Image value range: [{images.min():.2f}, {images.max():.2f}]")

    # Test 2: Load raw images
    print("\nTest 2: Loading raw PIL images...")
    images_and_labels = get_cifar10_test_images_raw(num_samples=10)
    pil_image, label = images_and_labels[0]
    print(f"  First image type: {type(pil_image)}")
    print(f"  First image size: {pil_image.size}")  # Should be (32, 32)
    print(f"  First image label: {label} ({get_class_names()[label]})")

    # Test 3: Class names
    print("\nTest 3: CIFAR-10 classes:")
    class_names = get_class_names()
    for i, name in enumerate(class_names):
        print(f"  Class {i}: {name}")

    print("\nAll tests passed! ✓")
