
from pathlib import Path
import json
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance


# ImageNet normalization values for pretrained ResNet34
IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


class CamVidDataset(Dataset):

    def __init__(
        self,
        root,
        split="train",
        image_size=(320, 240),
        class_mapping_path="dataset/class_mapping.json"
    ):
        self.root = Path(root)
        self.image_size = image_size
        self.split = split

        # Augmentation is applied only to training data
        self.augment = split == "train"

        self.image_dir = self.root / split
        self.mask_dir = self.root / f"{split}_labels"

        with open(class_mapping_path, "r", encoding="utf-8") as f:
            self.class_mapping = json.load(f)

        self.color_to_id = {}

        for name, info in self.class_mapping.items():
            if name == "Void":
                continue

            rgb = tuple(info["rgb"])
            self.color_to_id[rgb] = info["id"]

        self.images = sorted(self.image_dir.glob("*.png"))
        self.samples = []

        for image_path in self.images:
            mask_path = self.mask_dir / f"{image_path.stem}_L.png"

            if not mask_path.exists():
                mask_path = self.mask_dir / f"{image_path.stem}.png"

            if mask_path.exists():
                self.samples.append((image_path, mask_path))

        print(
            f"{self.split}: "
            f"{len(self.samples)} samples loaded"
        )

    def __len__(self):
        return len(self.samples)

    def convert_mask(self, mask):

        mask = np.array(mask.convert("RGB"))

        height, width, _ = mask.shape

        class_mask = np.full(
            (height, width),
            255,
            dtype=np.uint8
        )

        for rgb, class_id in self.color_to_id.items():

            matches = np.all(mask == rgb, axis=2)
            class_mask[matches] = class_id

        return class_mask

    def apply_augmentation(self, image, mask):

        # Horizontal flip: image and mask must flip together
        if random.random() < 0.5:

            image = image.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

            mask = mask.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

        # Color augmentation: image only
        if random.random() < 0.5:

            brightness = random.uniform(0.8, 1.2)
            contrast = random.uniform(0.8, 1.2)
            saturation = random.uniform(0.8, 1.2)

            image = ImageEnhance.Brightness(
                image
            ).enhance(brightness)

            image = ImageEnhance.Contrast(
                image
            ).enhance(contrast)

            image = ImageEnhance.Color(
                image
            ).enhance(saturation)

        return image, mask

    def __getitem__(self, index):

        image_path, mask_path = self.samples[index]

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("RGB")

        # Apply augmentation before resizing
        if self.augment:
            image, mask = self.apply_augmentation(
                image,
                mask
            )

        image = image.resize(
            self.image_size,
            Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            self.image_size,
            Image.Resampling.NEAREST
        )

        mask = self.convert_mask(mask)

        # Convert image to [0, 1]
        image = np.array(
            image,
            dtype=np.float32
        ) / 255.0

        # ImageNet normalization
        image = (
            image - IMAGENET_MEAN
        ) / IMAGENET_STD

        image = torch.from_numpy(
            image.copy()
        ).permute(2, 0, 1)

        mask = torch.from_numpy(
            mask.astype(np.int64)
        )

        return image, mask
