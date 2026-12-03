"""
PyTorch Dataset classes for training.

- WikiArtDataset: loads art images with style labels (for VGG fine-tuning)
- ContentStyleDataset: pairs content + style images (for AdaIN training)
- FlatImageDataset: loads all images from a directory (for content or style)
"""

import os
import random
from pathlib import Path
from typing import Optional, List, Tuple, Dict

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


class WikiArtDataset(Dataset):
    """
    WikiArt dataset organized by style subdirectories.

    Structure:
      root/
        impressionism/
          img1.jpg
          ...
        cubism/
          img2.jpg
          ...
    """

    def __init__(
        self,
        root: str,
        image_size: int = 256,
        split: str = "train",
        train_ratio: float = 0.85,
    ):
        self.root = Path(root)
        self.image_size = image_size

        # Discover style categories
        self.classes = sorted([
            d.name for d in self.root.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        ])
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.num_classes = len(self.classes)

        # Collect all image paths
        all_samples = []
        for cls_name in self.classes:
            cls_dir = self.root / cls_name
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                for img_path in cls_dir.glob(ext):
                    all_samples.append((str(img_path), self.class_to_idx[cls_name]))

        # Split train/val
        random.seed(42)
        random.shuffle(all_samples)
        split_idx = int(len(all_samples) * train_ratio)

        if split == "train":
            self.samples = all_samples[:split_idx]
        else:
            self.samples = all_samples[split_idx:]

        # Transforms
        if split == "train":
            self.transform = transforms.Compose([
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
            image = self.transform(image)
            return image, label
        except Exception:
            # Return a random other sample if this one fails
            return self.__getitem__(random.randint(0, len(self) - 1))


class FlatImageDataset(Dataset):
    """
    Loads all images from a flat directory (or nested).
    Used for content images (COCO) or style images.
    Returns transformed tensors without labels.
    """

    def __init__(
        self,
        root: str,
        image_size: int = 256,
        crop_size: Optional[int] = None,
        max_images: Optional[int] = None,
    ):
        self.root = Path(root)
        self.image_size = image_size
        self.crop_size = crop_size or image_size

        # Collect images
        self.images = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            self.images.extend(self.root.rglob(ext))
        self.images.sort()

        if max_images and len(self.images) > max_images:
            random.seed(42)
            self.images = random.sample(self.images, max_images)

        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomCrop(self.crop_size),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        path = self.images[idx]
        try:
            image = Image.open(str(path)).convert("RGB")
            image = self.transform(image)
            return image
        except Exception:
            return self.__getitem__(random.randint(0, len(self) - 1))


class ContentStyleDataset(Dataset):
    """
    Pairs random content images with random style images.
    Used for AdaIN training.

    Each __getitem__ returns (content_image, style_image) both as tensors.
    """

    def __init__(
        self,
        content_dir: str,
        style_dir: str,
        image_size: int = 256,
        crop_size: int = 256,
        max_content: Optional[int] = None,
        max_style: Optional[int] = None,
    ):
        self.content_dataset = FlatImageDataset(
            content_dir, image_size=image_size + 32, crop_size=crop_size,
            max_images=max_content,
        )
        self.style_dataset = FlatImageDataset(
            style_dir, image_size=image_size + 32, crop_size=crop_size,
            max_images=max_style,
        )

    def __len__(self):
        return len(self.content_dataset)

    def __getitem__(self, idx):
        content = self.content_dataset[idx]
        style_idx = random.randint(0, len(self.style_dataset) - 1)
        style = self.style_dataset[style_idx]
        return content, style
