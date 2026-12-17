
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

# Load the best checkpoint from Experiment 04
CHECKPOINT_PATH = "checkpoints/exp04_best_model.pth"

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

# ================= MODEL =================

model = create_model(num_classes=NUM_CLASSES)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

print(f"\nCheckpoint: {CHECKPOINT_PATH}")
print(f"Loaded epoch: {checkpoint['epoch']}")
print(f"Best validation mIoU: {checkpoint['val_miou']:.4f}")

# ================= EVALUATION =================

criterion = nn.CrossEntropyLoss(
    ignore_index=IGNORE_INDEX
)

confusion_matrix = torch.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=torch.int64,
    device=DEVICE
)

total_loss = 0.0
total_samples = 0

with torch.no_grad():

    for batch_idx, (images, masks) in enumerate(test_loader):

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        outputs = model(images)

        loss = criterion(outputs, masks)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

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

test_loss = total_loss / total_samples

# ================= RESULTS =================

print("\n" + "=" * 55)
print("       EXPERIMENT 04 - TEST RESULTS")
print("=" * 55)

print(f"Test Loss:       {test_loss:.4f}")
print(f"Pixel Accuracy:  {pixel_accuracy.item() * 100:.2f}%")
print(f"Mean IoU:        {mean_iou.item() * 100:.2f}%")

print("\nClass-wise IoU:")
print("-" * 55)

for class_id in range(NUM_CLASSES):

    class_name = class_names.get(
        class_id,
        f"Unknown_{class_id}"
    )

    if valid_classes[class_id]:
        score = iou[class_id].item() * 100
        print(f"{class_name:<22} {score:>7.2f}%")
    else:
        print(f"{class_name:<22} No samples")

print("=" * 55)

# ================= CONFUSION MATRIX =================

print("\nConfusion Matrix:")
print(confusion_matrix.cpu().numpy().astype(int))