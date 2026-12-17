from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from PIL import Image
from torch.utils.data import DataLoader

from dataset import CamVidDataset
from model import create_model


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = "dataset/raw/camvid"
CLASS_MAPPING = "dataset/class_mapping_exp05.json"

NUM_CLASSES = 22
IGNORE_INDEX = 255

IMAGE_SIZE = (320, 240)
BATCH_SIZE = 4
EPOCHS = 100

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

MAX_CLASS_WEIGHT = 5.0

# Loss = CE_WEIGHT * Weighted CE + DICE_WEIGHT * Dice Loss
CE_WEIGHT = 0.5
DICE_WEIGHT = 0.5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_DIR = Path("checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)

BEST_CHECKPOINT = CHECKPOINT_DIR / "exp05_best_model.pth"
LAST_CHECKPOINT = CHECKPOINT_DIR / "exp05_last_model.pth"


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
# CLASS WEIGHTS
# Same method used in Experiment 03
# ==========================================

def calculate_class_weights(dataset):
    print("\nCalculating class weights...")

    class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for index, (image_path, mask_path) in enumerate(dataset.samples):
        mask = Image.open(mask_path).convert("RGB")
        mask = mask.resize(IMAGE_SIZE, Image.Resampling.NEAREST)

        class_mask = dataset.convert_mask(mask)
        valid_pixels = class_mask[class_mask != IGNORE_INDEX]

        counts = np.bincount(valid_pixels, minlength=NUM_CLASSES)
        class_counts += counts

        if (index + 1) % 100 == 0:
            print(f"Processed masks: {index + 1}/{len(dataset)}")

    total_pixels = class_counts.sum()

    if total_pixels == 0:
        raise RuntimeError("No valid training pixels found!")

    frequencies = class_counts / total_pixels
    present_classes = class_counts > 0

    median_frequency = np.median(frequencies[present_classes])

    weights = np.zeros(NUM_CLASSES, dtype=np.float32)

    # Square Root Median Frequency Balancing
    weights[present_classes] = np.sqrt(
        median_frequency / frequencies[present_classes]
    )

    weights = np.clip(weights, 0.0, MAX_CLASS_WEIGHT)
    weights[present_classes] /= weights[present_classes].mean()

    weights_tensor = torch.tensor(
        weights, dtype=torch.float32, device=DEVICE
    )


    class_names = {
    i: name for i, name in enumerate([
        "Animal",
        "Structure",
        "Bicyclist",
        "Building",
        "Vehicle",
        "CartLuggagePram",
        "Child",
        "Column_Pole",
        "Barrier",
        "LaneMarking",
        "Misc_Text",
        "OtherMoving",
        "ParkingBlock",
        "Pedestrian",
        "Road",
        "RoadShoulder",
        "Sidewalk",
        "SignSymbol",
        "Sky",
        "TrafficCone",
        "TrafficLight",
        "Vegetation",
    ])
}

    print("\n" + "=" * 65)
    print("EXPERIMENT 05 - CLASS WEIGHTS")
    print("=" * 65)
    print(f"{'ID':<5}{'Class':<25}{'Pixels':>15}{'Weight':>12}")
    print("-" * 65)

    for class_id in range(NUM_CLASSES):
        name = class_names.get(class_id, f"Unknown_{class_id}")
        count = class_counts[class_id]
        weight = weights[class_id]

        if count == 0:
            print(f"{class_id:<5}{name:<25}{count:>15,}{'N/A':>12}")
        else:
            print(f"{class_id:<5}{name:<25}{count:>15,}{weight:>12.4f}")

    print("-" * 65)
    print(f"Total valid pixels: {total_pixels:,}")
    print(f"Median frequency: {median_frequency:.8f}")
    print(f"Maximum weight cap: {MAX_CLASS_WEIGHT}")
    print("=" * 65)

    return weights_tensor, class_counts


# ==========================================
# DICE LOSS
# ==========================================

def calculate_dice_loss(logits, targets):
    """
    Multi-class Dice Loss.
    Pixels with IGNORE_INDEX are excluded from the calculation.
    """
    valid_mask = targets != IGNORE_INDEX

    # Replace ignored labels before one-hot encoding.
    safe_targets = targets.clone()
    safe_targets[~valid_mask] = 0

    probabilities = torch.softmax(logits.float(), dim=1)

    targets_one_hot = F.one_hot(
        safe_targets, num_classes=NUM_CLASSES
    ).permute(0, 3, 1, 2).float()

    valid_mask = valid_mask.unsqueeze(1)

    probabilities = probabilities * valid_mask
    targets_one_hot = targets_one_hot * valid_mask

    intersection = (probabilities * targets_one_hot).sum(dim=(0, 2, 3))
    denominator = (
        probabilities.sum(dim=(0, 2, 3))
        + targets_one_hot.sum(dim=(0, 2, 3))
    )

    dice_score = (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    return 1.0 - dice_score.mean()


def combined_loss(logits, targets):
    ce_loss = criterion(logits, targets)
    dice_loss = calculate_dice_loss(logits, targets)

    total_loss = CE_WEIGHT * ce_loss + DICE_WEIGHT * dice_loss
    return total_loss, ce_loss.detach(), dice_loss.detach()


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
        encoded, minlength=NUM_CLASSES * NUM_CLASSES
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
# MODEL & LOSS
# ==========================================

print("\nCreating model...")

model = create_model(num_classes=NUM_CLASSES)
model = model.to(DEVICE)

class_weights, class_counts = calculate_class_weights(train_dataset)

criterion = nn.CrossEntropyLoss(
    weight=class_weights,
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

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(DEVICE.type == "cuda")
)


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_one_epoch():
    model.train()

    total_loss = 0.0
    total_ce_loss = 0.0
    total_dice_loss = 0.0

    confusion_matrix = torch.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=torch.int64,
        device=DEVICE
    )

    for batch_index, (images, masks) in enumerate(train_loader):
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=DEVICE.type,
            enabled=(DEVICE.type == "cuda")
        ):
            outputs = model(images)
            loss, ce_loss_value, dice_loss_value = combined_loss(outputs, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_ce_loss += ce_loss_value.item()
        total_dice_loss += dice_loss_value.item()

        confusion_matrix = update_confusion_matrix(
            confusion_matrix, outputs.detach(), masks
        )

        if (batch_index + 1) % 20 == 0:
            print(
                f"  Batch [{batch_index + 1}/{len(train_loader)}]"
                f" | Loss: {loss.item():.4f}"
            )

    avg_loss = total_loss / len(train_loader)
    avg_ce_loss = total_ce_loss / len(train_loader)
    avg_dice_loss = total_dice_loss / len(train_loader)

    pixel_acc, mean_iou = calculate_metrics(confusion_matrix)

    return avg_loss, avg_ce_loss, avg_dice_loss, pixel_acc, mean_iou


# ==========================================
# VALIDATION FUNCTION
# ==========================================

def validate():
    model.eval()

    total_loss = 0.0
    total_ce_loss = 0.0
    total_dice_loss = 0.0

    confusion_matrix = torch.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=torch.int64,
        device=DEVICE
    )

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(DEVICE, non_blocking=True)
            masks = masks.to(DEVICE, non_blocking=True)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda")
            ):
                outputs = model(images)
                loss, ce_loss_value, dice_loss_value = combined_loss(outputs, masks)

            total_loss += loss.item()
            total_ce_loss += ce_loss_value.item()
            total_dice_loss += dice_loss_value.item()

            confusion_matrix = update_confusion_matrix(
                confusion_matrix, outputs, masks
            )

    avg_loss = total_loss / len(val_loader)
    avg_ce_loss = total_ce_loss / len(val_loader)
    avg_dice_loss = total_dice_loss / len(val_loader)

    pixel_acc, mean_iou = calculate_metrics(confusion_matrix)

    return avg_loss, avg_ce_loss, avg_dice_loss, pixel_acc, mean_iou


# ==========================================
# TRAINING LOOP
# ==========================================

if __name__ == "__main__":
    print("\n================================")
    print("DRIVEVISION-AI")
    print("EXPERIMENT 05 - WEIGHTED CE + DICE LOSS")
    print("================================")

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print(f"Loss: {CE_WEIGHT} * Weighted CE + {DICE_WEIGHT} * Dice Loss")

    best_miou = -1.0

    for epoch in range(EPOCHS):
        print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

        (
            train_loss,
            train_ce,
            train_dice,
            train_acc,
            train_miou
        ) = train_one_epoch()

        (
            val_loss,
            val_ce,
            val_dice,
            val_acc,
            val_miou
        ) = validate()

        scheduler.step(val_miou)
        current_lr = optimizer.param_groups[0]["lr"]

        print("\n--- TRAIN RESULTS ---")
        print(f"Total Loss:   {train_loss:.4f}")
        print(f"Weighted CE:  {train_ce:.4f}")
        print(f"Dice Loss:    {train_dice:.4f}")
        print(f"Pixel Acc:    {train_acc:.4f}")
        print(f"Mean IoU:     {train_miou:.4f}")

        print("\n--- VALIDATION RESULTS ---")
        print(f"Total Loss:   {val_loss:.4f}")
        print(f"Weighted CE:  {val_ce:.4f}")
        print(f"Dice Loss:    {val_dice:.4f}")
        print(f"Pixel Acc:    {val_acc:.4f}")
        print(f"Mean IoU:     {val_miou:.4f}")

        print(f"\nLearning Rate: {current_lr:.7f}")

        if DEVICE.type == "cuda":
            memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"Peak GPU Memory: {memory:.2f} GB")
            torch.cuda.reset_peak_memory_stats()

        checkpoint = {
            "experiment": "Experiment 05",
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "class_weights": class_weights.detach().cpu(),
            "class_counts": class_counts,
            "weighting_method": "Square Root Median Frequency Balancing",
            "max_class_weight": MAX_CLASS_WEIGHT,
            "loss": "0.5 * Weighted Cross Entropy + 0.5 * Dice Loss",
            "val_miou": val_miou,
            "val_loss": val_loss
        }

        torch.save(checkpoint, LAST_CHECKPOINT)

        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(checkpoint, BEST_CHECKPOINT)
            print("\nNew BEST model saved!")

        print(f"\nBest Validation mIoU: {best_miou:.4f}")

    print("\n================================")
    print("EXPERIMENT 05 TRAINING FINISHED")
    print("Best mIoU:", round(best_miou, 4))
    print("================================")
