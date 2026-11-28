
import csv
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from dataset import CamVidDataset


ROOT = "dataset/raw/camvid"
CLASS_MAPPING = "dataset/class_mapping.json"

NUM_CLASSES = 31
IGNORE_INDEX = 255
IMAGE_SIZE = (320, 240)


# Load training dataset
dataset = CamVidDataset(
    root=ROOT,
    split="train",
    image_size=IMAGE_SIZE,
    class_mapping_path=CLASS_MAPPING
)

# Disable augmentation for accurate distribution analysis
dataset.augment = False

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)


# Count pixels for each class
class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
total_valid_pixels = 0

print("\nAnalyzing training class distribution...\n")

for batch_idx, (images, masks) in enumerate(loader):

    masks = masks.numpy()

    valid_masks = masks[masks != IGNORE_INDEX]

    counts = np.bincount(
        valid_masks,
        minlength=NUM_CLASSES
    )

    class_counts += counts
    total_valid_pixels += len(valid_masks)

    if (batch_idx + 1) % 20 == 0:
        print(f"Processed batches: {batch_idx + 1}/{len(loader)}")


# Load class names
import json

with open(CLASS_MAPPING, "r", encoding="utf-8") as f:
    mapping = json.load(f)

class_names = {
    info["id"]: name
    for name, info in mapping.items()
    if name != "Void"
}


# Calculate frequencies
frequencies = class_counts / total_valid_pixels

present_classes = frequencies > 0

median_frequency = np.median(
    frequencies[present_classes]
)


# Display results
print("\n" + "=" * 75)
print("TRAINING SET CLASS DISTRIBUTION")
print("=" * 75)

print(
    f"{'ID':<5}"
    f"{'Class':<25}"
    f"{'Pixel Count':>18}"
    f"{'Frequency':>15}"
)

print("-" * 75)

for class_id in range(NUM_CLASSES):

    name = class_names.get(
        class_id,
        f"Unknown_{class_id}"
    )

    count = class_counts[class_id]
    frequency = frequencies[class_id] * 100

    print(
        f"{class_id:<5}"
        f"{name:<25}"
        f"{count:>18,}"
        f"{frequency:>14.4f}%"
    )

print("-" * 75)
print(f"Total valid pixels: {total_valid_pixels:,}")
print(f"Median class frequency: {median_frequency * 100:.6f}%")

# Save results
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

csv_path = output_dir / "class_distribution.csv"

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.writer(f)

    writer.writerow([
        "Class ID",
        "Class Name",
        "Pixel Count",
        "Frequency",
        "Frequency Percentage"
    ])

    for class_id in range(NUM_CLASSES):

        writer.writerow([
            class_id,
            class_names.get(class_id, "Unknown"),
            int(class_counts[class_id]),
            float(frequencies[class_id]),
            float(frequencies[class_id] * 100)
        ])

print(f"\nDistribution saved to: {csv_path}")
print("\nAnalysis completed successfully!")
