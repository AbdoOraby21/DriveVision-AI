
import os
import json
import csv

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from dataset import CamVidDataset, IMAGENET_MEAN, IMAGENET_STD
from model import create_model


# ================= CONFIG =================

ROOT = "dataset/raw/camvid"
CLASS_MAPPING = "dataset/class_mapping.json"

NUM_CLASSES = 31
IGNORE_INDEX = 255
IMAGE_SIZE = (320, 240)

SAMPLE_INDICES = [0, 45, 90, 135, 180, 231]

CHECKPOINTS = {
    "Exp01": "checkpoints/best_model.pth",
    "Exp02": "checkpoints/exp02_best_model.pth",
    "Exp03": "checkpoints/exp03_best_model.pth",
}

OUTPUT_DIR = "outputs/comparison"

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

    height, width = mask.shape

    colored = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    for class_id, rgb in id_to_rgb.items():
        colored[mask == class_id] = rgb

    return colored


# ================= METRICS =================

def calculate_image_miou(prediction, target):

    valid = target != IGNORE_INDEX

    pred = prediction[valid].long()
    truth = target[valid].long()

    if truth.numel() == 0:
        return 0.0

    encoded = NUM_CLASSES * truth + pred

    confusion = torch.bincount(
        encoded,
        minlength=NUM_CLASSES * NUM_CLASSES
    ).reshape(NUM_CLASSES, NUM_CLASSES).float()

    tp = torch.diag(confusion)

    union = (
        confusion.sum(0)
        + confusion.sum(1)
        - tp
    )

    valid_classes = union > 0

    class_iou = tp / union.clamp(min=1)

    return (
        class_iou[valid_classes].mean().item() * 100
    )


# ================= CHECKPOINT LOADING =================

def load_model(checkpoint_path, experiment_name):

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = create_model(num_classes=NUM_CLASSES)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    # Support different checkpoint key formats
    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("model")
    )

    if state_dict is None:
        raise KeyError(
            f"No model weights found in {checkpoint_path}"
        )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    epoch = checkpoint.get("epoch", "Unknown")
    val_miou = checkpoint.get("val_miou")

    print(f"\n{experiment_name} loaded")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Epoch: {epoch}")

    if val_miou is not None:
        print(f"Validation mIoU: {val_miou * 100:.2f}%")

    return model


# ================= LOAD DATASET =================

test_dataset = CamVidDataset(
    root=ROOT,
    split="test",
    image_size=IMAGE_SIZE,
    class_mapping_path=CLASS_MAPPING
)

print(f"\nTest samples: {len(test_dataset)}")


# ================= LOAD ALL MODELS =================

models = {}

for name, path in CHECKPOINTS.items():

    models[name] = load_model(path, name)


# ================= IMAGE COMPARISON =================

indices = [
    idx for idx in SAMPLE_INDICES
    if 0 <= idx < len(test_dataset)
]

if not indices:
    raise ValueError("No valid sample indices found.")


titles = [
    "Original Image",
    "Ground Truth",
    "Exp01 Prediction",
    "Exp02 Prediction",
    "Exp03 Prediction",
    "Exp03 Overlay"
]

fig, axes = plt.subplots(
    len(indices),
    6,
    figsize=(24, 4.5 * len(indices)),
    squeeze=False
)

for col, title in enumerate(titles):
    axes[0, col].set_title(
        title,
        fontsize=13,
        fontweight="bold"
    )


imagenet_mean = torch.tensor(
    IMAGENET_MEAN,
    dtype=torch.float32
).view(3, 1, 1)

imagenet_std = torch.tensor(
    IMAGENET_STD,
    dtype=torch.float32
).view(3, 1, 1)


results = []

with torch.inference_mode():

    for row, image_index in enumerate(indices):

        image, mask = test_dataset[image_index]

        # Dataset returns ImageNet-normalized image.
        # Recover original RGB image in [0, 1].
        original_tensor = (
            image.cpu() * imagenet_std + imagenet_mean
        ).clamp(0, 1)

        original = (
            original_tensor
            .permute(1, 2, 0)
            .numpy()
        )

        target = mask.cpu().numpy()
        target_rgb = colorize_mask(target)

        # Exp01 was trained without ImageNet normalization.
        exp01_input = original_tensor.unsqueeze(0).to(DEVICE)

        # Exp02 and Exp03 were trained with ImageNet normalization.
        normalized_input = image.unsqueeze(0).to(DEVICE)

        inputs = {
            "Exp01": exp01_input,
            "Exp02": normalized_input,
            "Exp03": normalized_input,
        }

        predictions = {}
        image_scores = {}

        for name, model in models.items():

            output = model(inputs[name])

            prediction = torch.argmax(
                output,
                dim=1
            )[0].cpu()

            predictions[name] = prediction

            image_scores[name] = calculate_image_miou(
                prediction,
                mask.cpu()
            )

        # Convert predictions to RGB
        exp01_rgb = colorize_mask(
            predictions["Exp01"].numpy()
        )

        exp02_rgb = colorize_mask(
            predictions["Exp02"].numpy()
        )

        exp03_rgb = colorize_mask(
            predictions["Exp03"].numpy()
        )

        # Overlay Exp03 prediction on original image
        overlay = (
            original * 0.55
            + (exp03_rgb.astype(np.float32) / 255.0) * 0.45
        )

        overlay = np.clip(overlay, 0, 1)

        # Display
        axes[row, 0].imshow(original)
        axes[row, 1].imshow(target_rgb)
        axes[row, 2].imshow(exp01_rgb)
        axes[row, 3].imshow(exp02_rgb)
        axes[row, 4].imshow(exp03_rgb)
        axes[row, 5].imshow(overlay)

        axes[row, 0].set_ylabel(
            f"Image {image_index}",
            fontsize=11
        )

        for col in range(6):
            axes[row, col].axis("off")

        results.append({
            "image_index": image_index,
            "exp01_miou": image_scores["Exp01"],
            "exp02_miou": image_scores["Exp02"],
            "exp03_miou": image_scores["Exp03"],
        })

        print(
            f"\nImage {image_index:03d}"
            f" | Exp01: {image_scores['Exp01']:.2f}%"
            f" | Exp02: {image_scores['Exp02']:.2f}%"
            f" | Exp03: {image_scores['Exp03']:.2f}%"
        )


plt.tight_layout()

comparison_path = os.path.join(
    OUTPUT_DIR,
    "experiment_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=150,
    bbox_inches="tight"
)

print(f"\nComparison saved: {comparison_path}")


# ================= SAVE PER-IMAGE RESULTS =================

csv_path = os.path.join(
    OUTPUT_DIR,
    "per_image_comparison.csv"
)

with open(csv_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "image_index",
            "exp01_miou",
            "exp02_miou",
            "exp03_miou"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


print(f"Per-image results saved: {csv_path}")


# ================= CLASS LEGEND =================

patches = []

for class_id in sorted(id_to_name):

    rgb = np.array(
        id_to_rgb[class_id]
    ) / 255.0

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
