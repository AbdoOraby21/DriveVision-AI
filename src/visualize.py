
import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from dataset import CamVidDataset
from model import create_model


# ================= CONFIG =================

ROOT = "dataset/raw/camvid"
CLASS_MAPPING = "dataset/class_mapping.json"
CHECKPOINT = "checkpoints/best_model.pth"

NUM_CLASSES = 31
IGNORE_INDEX = 255
IMAGE_SIZE = (320, 240)

# Six test images distributed across the dataset
SAMPLE_INDICES = [0, 45, 90, 135, 180, 231]

OUTPUT_DIR = "outputs/visualizations"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================= CLASS MAPPING =================

with open(CLASS_MAPPING, "r", encoding="utf-8") as f:
    class_mapping = json.load(f)

id_to_name = {}
id_to_rgb = {}

for name, info in class_mapping.items():
    class_id = info["id"]

    if class_id == IGNORE_INDEX:
        continue

    id_to_name[class_id] = name
    id_to_rgb[class_id] = info["rgb"]


def colorize_mask(mask):
    """Convert class IDs into RGB colors."""
    height, width = mask.shape

    colored = np.zeros((height, width, 3), dtype=np.uint8)

    for class_id, rgb in id_to_rgb.items():
        colored[mask == class_id] = rgb

    return colored


def calculate_image_miou(prediction, target):
    """Calculate mIoU for one image, excluding ignored pixels."""

    valid = target != IGNORE_INDEX

    pred = prediction[valid]
    truth = target[valid]

    encoded = NUM_CLASSES * truth + pred

    confusion = torch.bincount(
        encoded,
        minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES).float()

    tp = torch.diag(confusion)
    union = confusion.sum(0) + confusion.sum(1) - tp

    valid_classes = union > 0
    class_iou = tp / union.clamp(min=1)

    return class_iou[valid_classes].mean().item() * 100


# ================= DATASET =================

test_dataset = CamVidDataset(
    root=ROOT,
    split="test",
    image_size=IMAGE_SIZE,
    class_mapping_path=CLASS_MAPPING
)

print(f"Test samples: {len(test_dataset)}")


# ================= MODEL =================

model = create_model(num_classes=NUM_CLASSES)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print(f"Loaded checkpoint: Epoch {checkpoint['epoch']}")
print(f"Validation mIoU: {checkpoint['val_miou'] * 100:.2f}%")


# ================= VISUALIZATION =================

indices = [
    idx for idx in SAMPLE_INDICES
    if 0 <= idx < len(test_dataset)
]

fig, axes = plt.subplots(
    len(indices),
    4,
    figsize=(18, 4.5 * len(indices)),
    squeeze=False
)

titles = [
    "Original Image",
    "Ground Truth",
    "Prediction",
    "Prediction Overlay"
]

for col, title in enumerate(titles):
    axes[0, col].set_title(title, fontsize=14, fontweight="bold")

with torch.inference_mode():

    for row, image_index in enumerate(indices):

        image, mask = test_dataset[image_index]

        input_tensor = image.unsqueeze(0).to(DEVICE)

        output = model(input_tensor)
        prediction = torch.argmax(output, dim=1)[0]

        # Convert tensors to NumPy
        original = image.permute(1, 2, 0).cpu().numpy()
        target = mask.cpu().numpy()
        pred = prediction.cpu().numpy()

        # Convert masks to RGB
        target_rgb = colorize_mask(target)
        pred_rgb = colorize_mask(pred)

        # Overlay prediction on original image
        overlay = (
            original * 0.55 +
            (pred_rgb.astype(np.float32) / 255.0) * 0.45
        )

        overlay = np.clip(overlay, 0, 1)

        # Per-image mIoU
        image_miou = calculate_image_miou(
            prediction.cpu(),
            mask.cpu()
        )

        # Display images
        axes[row, 0].imshow(original)
        axes[row, 1].imshow(target_rgb)
        axes[row, 2].imshow(pred_rgb)
        axes[row, 3].imshow(overlay)

        axes[row, 0].set_ylabel(
            f"Image {image_index}\nmIoU: {image_miou:.2f}%",
            fontsize=11
        )

        for col in range(4):
            axes[row, col].axis("off")

        print(
            f"Image {image_index:03d} | "
            f"mIoU: {image_miou:.2f}%"
        )

plt.tight_layout()

output_path = os.path.join(
    OUTPUT_DIR,
    "test_predictions.png"
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

print(f"\nVisualization saved: {output_path}")


# ================= CLASS LEGEND =================

patches = []

for class_id in sorted(id_to_name):
    rgb = np.array(id_to_rgb[class_id]) / 255.0

    patches.append(
        mpatches.Patch(
            color=rgb,
            label=f"{class_id}: {id_to_name[class_id]}"
        )
    )

legend_fig = plt.figure(figsize=(14, 9))

legend_fig.legend(
    handles=patches,
    loc="center",
    ncol=3,
    fontsize=10,
    frameon=False
)

plt.axis("off")

legend_path = os.path.join(
    OUTPUT_DIR,
    "class_legend.png"
)

legend_fig.savefig(
    legend_path,
    dpi=150,
    bbox_inches="tight"
)

print(f"Class legend saved: {legend_path}")

plt.show()
