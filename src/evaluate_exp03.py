
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CamVidDataset
from model import create_model


# ================= CONFIG =================

ROOT = "dataset/raw/camvid"
CLASS_MAPPING = "dataset/class_mapping.json"
CHECKPOINT_PATH = "checkpoints/exp03_best_model.pth"

OUTPUT_DIR = Path("outputs/exp03")

NUM_CLASSES = 31
IGNORE_INDEX = 255
IMAGE_SIZE = (320, 240)
BATCH_SIZE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ================= CLASS NAMES =================

with open(CLASS_MAPPING, "r", encoding="utf-8") as f:
    class_mapping = json.load(f)

class_names = {
    info["id"]: name
    for name, info in class_mapping.items()
    if name != "Void"
}


# ================= DATASET =================

test_dataset = CamVidDataset(
    root=ROOT,
    split="test",
    image_size=IMAGE_SIZE,
    class_mapping_path=CLASS_MAPPING
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print(f"Test samples: {len(test_dataset)}")
print(f"Device: {DEVICE}")


# ================= LOAD CHECKPOINT =================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = create_model(num_classes=NUM_CLASSES)

# Support both checkpoint formats
state_dict = checkpoint.get(
    "model_state_dict",
    checkpoint.get("model")
)

if state_dict is None:
    raise KeyError(
        "Model weights not found in checkpoint."
    )

model.load_state_dict(state_dict)
model = model.to(DEVICE)
model.eval()

print(f"\nCheckpoint: {CHECKPOINT_PATH}")
print(f"Loaded epoch: {checkpoint['epoch']}")

best_val_miou = checkpoint.get("val_miou")

if best_val_miou is not None:
    print(
        f"Best validation mIoU: "
        f"{best_val_miou:.4f}"
    )


# ================= CLASS WEIGHTS =================

if "class_weights" not in checkpoint:
    raise KeyError(
        "Class weights not found in Experiment 03 checkpoint."
    )

class_weights = torch.as_tensor(
    checkpoint["class_weights"],
    dtype=torch.float32,
    device=DEVICE
)

if class_weights.numel() != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} class weights, "
        f"got {class_weights.numel()}."
    )

print("\nLoaded class weights from checkpoint.")


# ================= LOSS =================

criterion = nn.CrossEntropyLoss(
    weight=class_weights,
    ignore_index=IGNORE_INDEX
)


# ================= EVALUATION =================

confusion_matrix = torch.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=torch.int64,
    device=DEVICE
)

total_loss = 0.0

with torch.no_grad():

    for batch_idx, (images, masks) in enumerate(test_loader):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, masks)
        total_loss += loss.item()

        predictions = torch.argmax(outputs, dim=1)

        valid = masks != IGNORE_INDEX

        encoded = (
            NUM_CLASSES * masks[valid] +
            predictions[valid]
        )

        confusion_matrix += torch.bincount(
            encoded,
            minlength=NUM_CLASSES * NUM_CLASSES
        ).reshape(NUM_CLASSES, NUM_CLASSES)

        if (batch_idx + 1) % 10 == 0:
            print(
                f"Processed batches: "
                f"{batch_idx + 1}/{len(test_loader)}"
            )


# ================= METRICS =================

confusion_matrix = confusion_matrix.float()

true_positive = torch.diag(confusion_matrix)

ground_truth = confusion_matrix.sum(dim=1)
predicted = confusion_matrix.sum(dim=0)

union = ground_truth + predicted - true_positive

iou = true_positive / union.clamp(min=1)

valid_classes = union > 0

mean_iou = iou[valid_classes].mean()

pixel_accuracy = (
    true_positive.sum() /
    confusion_matrix.sum().clamp(min=1)
)

test_loss = total_loss / len(test_loader)


# ================= RESULTS =================

print("\n" + "=" * 55)
print("       EXPERIMENT 03 - TEST RESULTS")
print("=" * 55)

print(f"Test Loss:       {test_loss:.4f}")
print(f"Pixel Accuracy:  {pixel_accuracy.item() * 100:.2f}%")
print(f"Mean IoU:        {mean_iou.item() * 100:.2f}%")

print("\nClass-wise IoU:")
print("-" * 55)

class_results = []

for class_id in range(NUM_CLASSES):

    class_name = class_names.get(
        class_id,
        f"Unknown_{class_id}"
    )

    if valid_classes[class_id]:
        score = iou[class_id].item() * 100

        print(f"{class_name:<22} {score:>7.2f}%")

        class_results.append({
            "class_id": class_id,
            "class_name": class_name,
            "iou": round(score, 4)
        })

    else:
        print(f"{class_name:<22} No samples")

        class_results.append({
            "class_id": class_id,
            "class_name": class_name,
            "iou": None
        })

print("=" * 55)


# ================= SAVE RESULTS =================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

summary = {
    "experiment": "Experiment 03 - Class Weighting",
    "checkpoint": CHECKPOINT_PATH,
    "epoch": checkpoint["epoch"],
    "validation_miou": (
        float(best_val_miou)
        if best_val_miou is not None
        else None
    ),
    "test_loss": float(test_loss),
    "test_pixel_accuracy": float(pixel_accuracy.item()),
    "test_miou": float(mean_iou.item()),
    "test_samples": len(test_dataset),
    "class_results": class_results
}

with open(
    OUTPUT_DIR / "test_results.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

with open(
    OUTPUT_DIR / "class_iou.csv",
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["class_id", "class_name", "iou"]
    )

    writer.writeheader()
    writer.writerows(class_results)

print("\nResults saved successfully:")
print(OUTPUT_DIR / "test_results.json")
print(OUTPUT_DIR / "class_iou.csv")

print("\nEXPERIMENT 03 TEST EVALUATION FINISHED")
