import pathlib
from PIL import Image
import csv

ROOT = pathlib.Path("dataset/raw/camvid")

# Read class dictionary
class_dict = {}

with open(ROOT / "class_dict.csv", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)

    for row in reader:
        name = row["name"].strip()
        rgb = (
            int(row["r"].strip()),
            int(row["g"].strip()),
            int(row["b"].strip())
        )
        class_dict[rgb] = name

print("Number of classes:", len(class_dict))

# Inspect dataset
splits = {
    "Train": ("train", "train_labels"),
    "Validation": ("val", "val_labels"),
    "Test": ("test", "test_labels"),
}

all_colors = set()
size_mismatches = []

for split, (image_folder, label_folder) in splits.items():

    images = sorted((ROOT / image_folder).glob("*.png"))
    labels = sorted((ROOT / label_folder).glob("*.png"))

    label_map = {
        p.stem.removesuffix("_L"): p
        for p in labels
    }

    for image_path in images:
        label_path = label_map.get(image_path.stem)

        if label_path is None:
            continue

        with Image.open(image_path) as image:
            image_size = image.size

        with Image.open(label_path) as mask:
            mask = mask.convert("RGB")
            mask_size = mask.size

            colors = set(mask.getdata())
            all_colors.update(colors)

        if image_size != mask_size:
            size_mismatches.append(
                (image_path.name, image_size, mask_size)
            )

    print(f"{split}: inspected {len(images)} images")

unknown_colors = all_colors - set(class_dict.keys())

print("\n=== MASK INSPECTION ===")
print("Classes in CSV:", len(class_dict))
print("Unique colors in masks:", len(all_colors))
print("Unknown colors:", len(unknown_colors))
print("Image/Mask size mismatches:", len(size_mismatches))

if unknown_colors:
    print("\nUnknown RGB colors:")
    for color in sorted(unknown_colors):
        print(color)

if size_mismatches:
    print("\nSize mismatch examples:")
    for item in size_mismatches[:10]:
        print(item)

print("\n=== CLASS COLORS ===")
for rgb, name in class_dict.items():
    print(f"{name}: {rgb}")
