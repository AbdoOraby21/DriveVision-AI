
from pathlib import Path

ROOT = Path("dataset/raw/camvid")

splits = {
    "Train": ("train", "train_labels"),
    "Validation": ("val", "val_labels"),
    "Test": ("test", "test_labels"),
}

for split_name, (image_dir, label_dir) in splits.items():
    images = sorted((ROOT / image_dir).glob("*.png"))
    labels = sorted((ROOT / label_dir).glob("*.png"))

    label_stems = {
        label.stem.removesuffix("_L")
        for label in labels
    }

    image_stems = {image.stem for image in images}

    matched = image_stems & label_stems
    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    print(f"\n=== {split_name} ===")
    print(f"Images: {len(images)}")
    print(f"Labels: {len(labels)}")
    print(f"Matched: {len(matched)}")
    print(f"Missing Labels: {len(missing_labels)}")
    print(f"Missing Images: {len(missing_images)}")

    if missing_labels:
        print("Examples missing labels:", list(missing_labels)[:5])

    if missing_images:
        print("Examples missing images:", list(missing_images)[:5])
