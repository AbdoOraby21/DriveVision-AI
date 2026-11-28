
from pathlib import Path
from PIL import Image
from collections import Counter
import csv

ROOT = Path("dataset/raw/camvid")

# Load official class colors
class_colors = {}

with open(ROOT / "class_dict.csv", newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        rgb = tuple(int(row[c].strip()) for c in ("r", "g", "b"))
        class_colors[rgb] = row["name"].strip()

print("Number of classes:", len(class_colors))

color_counts = Counter()
mask_modes = Counter()
total_masks = 0

for folder in ["train_labels", "val_labels", "test_labels"]:
    paths = list((ROOT / folder).glob("*.png"))

    for path in paths:
        with Image.open(path) as image:
            mask_modes[image.mode] += 1
            image = image.convert("RGB")

            # Count colors without sorting every pixel
            color_counts.update(image.getdata())

        total_masks += 1

    print(f"{folder}: inspected {len(paths)} masks")

unknown = {
    color: count
    for color, count in color_counts.items()
    if color not in class_colors
}

print("\n=== MASK INSPECTION ===")
print("Masks inspected:", total_masks)
print("Original mask modes:", mask_modes)
print("Unique colors:", len(color_counts))
print("Unknown colors:", len(unknown))

print("\n=== MOST FREQUENT UNKNOWN COLORS ===")

for color, count in Counter(unknown).most_common(20):
    print(f"{color} | pixels={count:,}")

known_pixels = sum(
    count for color, count in color_counts.items()
    if color in class_colors
)

unknown_pixels = sum(unknown.values())
total_pixels = known_pixels + unknown_pixels

print("\n=== PIXEL SUMMARY ===")
print(f"Known pixels: {known_pixels:,} ({known_pixels/total_pixels*100:.2f}%)")
print(f"Unknown pixels: {unknown_pixels:,} ({unknown_pixels/total_pixels*100:.2f}%)")
