from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from dataset import CamVidDataset
from model import create_model


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = "dataset/raw/camvid"
CLASS_MAPPING = "dataset/class_mapping.json"

NUM_CLASSES = 31
IGNORE_INDEX = 255

IMAGE_SIZE = (320, 240)
BATCH_SIZE = 4
EPOCHS = 60

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)
BEST_CHECKPOINT = CHECKPOINT_DIR / "exp02_best_model.pth"
LAST_CHECKPOINT = CHECKPOINT_DIR / "exp02_last_model.pth"

# ==========================================
# REPRODUCIBILITY
# ==========================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = True


# ==========================================
# METRICS
# ==========================================

def update_confusion_matrix(confusion_matrix, predictions, targets):

    predictions = torch.argmax(predictions, dim=1)

    valid = targets != IGNORE_INDEX

    predictions = predictions[valid]
    targets = targets[valid]

    encoded = NUM_CLASSES * targets + predictions

    confusion_matrix += torch.bincount(
        encoded,
        minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    return confusion_matrix


def calculate_metrics(confusion_matrix):

    confusion_matrix = confusion_matrix.float()

    true_positive = torch.diag(confusion_matrix)

    ground_truth = confusion_matrix.sum(dim=1)
    predicted = confusion_matrix.sum(dim=0)

    union = ground_truth + predicted - true_positive

    iou = true_positive / union.clamp(min=1)

    valid_classes = union > 0

    mean_iou = iou[valid_classes].mean().item()

    pixel_accuracy = (
        true_positive.sum() / confusion_matrix.sum().clamp(min=1)
    ).item()

    return pixel_accuracy, mean_iou


# ==========================================
# DATASET
# ==========================================

print("\nLoading datasets...")

train_dataset = CamVidDataset(
    root=ROOT,
    split="train",
    image_size=IMAGE_SIZE,
    class_mapping_path=CLASS_MAPPING
)

val_dataset = CamVidDataset(
    root=ROOT,
    split="val",
    image_size=IMAGE_SIZE,
    class_mapping_path=CLASS_MAPPING
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)


# ==========================================
# MODEL
# ==========================================

print("\nCreating model...")

model = create_model(num_classes=NUM_CLASSES)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss(
    ignore_index=IGNORE_INDEX
)

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3,
    min_lr=1e-6
)

scaler = GradScaler(enabled=(DEVICE.type == "cuda"))


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_one_epoch(epoch):

    model.train()

    total_loss = 0.0

    confusion_matrix = torch.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=torch.int64,
    device=DEVICE
)
    for batch_index, (images, masks) in enumerate(train_loader):

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        masks = masks.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=(DEVICE.type == "cuda")):

            outputs = model(images)
            loss = criterion(outputs, masks)

        scaler.scale(loss).backward()

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        confusion_matrix = update_confusion_matrix(
            confusion_matrix,
            outputs.detach(),
            masks
        )

        if (batch_index + 1) % 20 == 0:
            print(
                f"  Batch [{batch_index + 1}/{len(train_loader)}]"
                f" | Loss: {loss.item():.4f}"
            )

    avg_loss = total_loss / len(train_loader)

    pixel_acc, mean_iou = calculate_metrics(confusion_matrix)

    return avg_loss, pixel_acc, mean_iou


# ==========================================
# VALIDATION FUNCTION
# ==========================================

def validate():

    model.eval()

    total_loss = 0.0

    confusion_matrix = torch.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=torch.int64,
        device=DEVICE
    )

    with torch.no_grad():

        for images, masks in val_loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            masks = masks.to(
                DEVICE,
                non_blocking=True
            )

            with autocast(enabled=(DEVICE.type == "cuda")):

                outputs = model(images)
                loss = criterion(outputs, masks)

            total_loss += loss.item()

            confusion_matrix = update_confusion_matrix(
                confusion_matrix,
                outputs,
                masks
            )

    avg_loss = total_loss / len(val_loader)

    pixel_acc, mean_iou = calculate_metrics(confusion_matrix)

    return avg_loss, pixel_acc, mean_iou


# ==========================================
# TRAINING LOOP
# ==========================================

if __name__ == "__main__":

    print("\n================================")
    print("DRIVEVISION-AI TRAINING")
    print("================================")

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)

    best_miou = -1.0

    for epoch in range(EPOCHS):

        print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

        train_loss, train_acc, train_miou = train_one_epoch(epoch)

        val_loss, val_acc, val_miou = validate()

        scheduler.step(val_miou)

        current_lr = optimizer.param_groups[0]["lr"]

        print("\n--- TRAIN RESULTS ---")
        print(f"Loss:         {train_loss:.4f}")
        print(f"Pixel Acc:    {train_acc:.4f}")
        print(f"Mean IoU:     {train_miou:.4f}")

        print("\n--- VALIDATION RESULTS ---")
        print(f"Loss:         {val_loss:.4f}")
        print(f"Pixel Acc:    {val_acc:.4f}")
        print(f"Mean IoU:     {val_miou:.4f}")

        print(f"\nLearning Rate: {current_lr:.7f}")

        if DEVICE.type == "cuda":
            memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"Peak GPU Memory: {memory:.2f} GB")
            torch.cuda.reset_peak_memory_stats()

        # Save latest checkpoint
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_miou": val_miou,
            "val_loss": val_loss
        }

        torch.save(
            checkpoint,
            LAST_CHECKPOINT
        )

        # Save best model
        if val_miou > best_miou:

            best_miou = val_miou

            torch.save(
                checkpoint,
                BEST_CHECKPOINT
            )

            print("\nNew BEST model saved!")

        print(f"\nBest Validation mIoU: {best_miou:.4f}")

    print("\n================================")
    print("TRAINING FINISHED")
    print("Best mIoU:", round(best_miou, 4))
    print("================================")
