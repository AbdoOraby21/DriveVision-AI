
import os
import csv
import json

import torch
import numpy as np
import matplotlib.pyplot as plt

from dataset import CamVidDataset, IMAGENET_MEAN, IMAGENET_STD
from model import create_model


# ================= CONFIG =================

ROOT = "dataset/raw/camvid"
CLASS_MAPPING = "dataset/class_mapping.json"

NUM_CLASSES = 31
IGNORE_INDEX = 255
IMAGE_SIZE = (320, 240)

CHECKPOINTS = {
    "Exp01": "checkpoints/best_model.pth",
    "Exp02": "checkpoints/exp02_best_model.pth",
    "Exp03": "checkpoints/exp03_best_model.pth",
}

OUTPUT_DIR = "outputs/confusion_analysis"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================= CLASS NAMES =================

with open(CLASS_MAPPING, "r", encoding="utf-8") as f:
    mapping = json.load(f)

class_names = [""] * NUM_CLASSES

for name, info in mapping.items():
    class_id = info["id"]

    if class_id != IGNORE_INDEX:
        class_names[class_id] = name


# ================= DATASET =================

dataset = CamVidDataset(
    root=ROOT,
    split="test",
    image_size=IMAGE_SIZE,
    class_mapping_path=CLASS_MAPPING
)

print(f"Test images: {len(dataset)}")


mean = torch.tensor(
    IMAGENET_MEAN,
    dtype=torch.float32
).view(3, 1, 1)

std = torch.tensor(
    IMAGENET_STD,
    dtype=torch.float32
).view(3, 1, 1)


# ================= LOAD MODEL =================

def load_model(path):

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=False
    )

    model = create_model(num_classes=NUM_CLASSES)

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("model")
    )

    if state_dict is None:
        raise KeyError(f"No model weights found in {path}")

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# ================= CONFUSION MATRIX =================

def calculate_confusion_matrix(model, experiment):

    confusion = torch.zeros(
        NUM_CLASSES,
        NUM_CLASSES,
        dtype=torch.int64,
        device=DEVICE
    )

    with torch.inference_mode():

        for index in range(len(dataset)):

            image, mask = dataset[index]

            # Exp01 did not use ImageNet normalization
            if experiment == "Exp01":
                image = (image * std + mean).clamp(0, 1)

            image = image.unsqueeze(0).to(DEVICE)
            target = mask.to(DEVICE)

            prediction = torch.argmax(
                model(image),
                dim=1
            )[0]

            valid = target != IGNORE_INDEX

            truth = target[valid].long()
            pred = prediction[valid].long()

            encoded = NUM_CLASSES * truth + pred

            batch_confusion = torch.bincount(
                encoded,
                minlength=NUM_CLASSES * NUM_CLASSES
            ).reshape(NUM_CLASSES, NUM_CLASSES)

            confusion += batch_confusion

            if (index + 1) % 50 == 0:
                print(
                    f"{experiment}: "
                    f"{index + 1}/{len(dataset)}"
                )

    return confusion.cpu().numpy()


# ================= SAVE CSV =================

def save_confusion_csv(matrix, experiment):

    path = os.path.join(
        OUTPUT_DIR,
        f"{experiment.lower()}_confusion_matrix.csv"
    )

    with open(path, "w", newline="", encoding="utf-8-sig") as f:

        writer = csv.writer(f)

        writer.writerow(["Actual / Predicted"] + class_names)

        for index, row in enumerate(matrix):
            writer.writerow([class_names[index]] + row.tolist())

    print(f"Saved: {path}")


# ================= SAVE HEATMAP =================

def save_heatmap(matrix, experiment):

    # Row normalization: percentage of each actual class
    row_sums = matrix.sum(axis=1, keepdims=True)

    normalized = np.divide(
        matrix.astype(np.float64),
        row_sums,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums != 0
    ) * 100

    fig, ax = plt.subplots(figsize=(20, 17))

    image = ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=100
    )

    ax.set_title(
        f"{experiment} - Normalized Confusion Matrix",
        fontsize=16
    )

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))

    ax.set_xticklabels(
        class_names,
        rotation=90,
        fontsize=7
    )

    ax.set_yticklabels(
        class_names,
        fontsize=7
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Percentage (%)"
    )

    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        f"{experiment.lower()}_heatmap.png"
    )

    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {path}")


# ================= TOP CONFUSIONS =================

def get_top_confusions(matrix, limit=10):

    row_sums = matrix.sum(axis=1, keepdims=True)

    normalized = np.divide(
        matrix.astype(np.float64),
        row_sums,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums != 0
    ) * 100

    pairs = []

    for actual in range(NUM_CLASSES):

        for predicted in range(NUM_CLASSES):

            if actual == predicted:
                continue

            count = int(matrix[actual, predicted])

            if count == 0:
                continue

            pairs.append({
                "actual_id": actual,
                "actual_class": class_names[actual],
                "predicted_id": predicted,
                "predicted_class": class_names[predicted],
                "pixels": count,
                "actual_class_error_percent": round(
                    float(normalized[actual, predicted]), 4
                )
            })

    # Rank by percentage of actual class misclassified,
    # rather than raw pixels dominated by large classes.
    pairs.sort(
        key=lambda item: item["actual_class_error_percent"],
        reverse=True
    )

    return pairs[:limit]


# ================= RUN ALL =================

all_matrices = {}

for experiment, checkpoint_path in CHECKPOINTS.items():

    print("\n" + "=" * 50)
    print(f"Analyzing {experiment}")
    print("=" * 50)

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    model = load_model(checkpoint_path)

    matrix = calculate_confusion_matrix(
        model,
        experiment
    )

    all_matrices[experiment] = matrix

    save_confusion_csv(matrix, experiment)
    save_heatmap(matrix, experiment)

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ================= COMBINED TOP ERRORS =================

top_path = os.path.join(
    OUTPUT_DIR,
    "top_confusions.csv"
)

with open(
    top_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    fields = [
        "experiment",
        "actual_id",
        "actual_class",
        "predicted_id",
        "predicted_class",
        "pixels",
        "actual_class_error_percent"
    ]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for experiment, matrix in all_matrices.items():

        for item in get_top_confusions(matrix):

            writer.writerow({
                "experiment": experiment,
                **item
            })


# ================= IMPORTANT CLASS ANALYSIS =================

important_classes = [
    "RoadShoulder",
    "Road",
    "Sidewalk",
    "SignSymbol",
    "Bridge",
    "Child",
    "SUVPickupTruck",
    "TrafficLight",
]

details_path = os.path.join(
    OUTPUT_DIR,
    "important_class_errors.csv"
)

with open(
    details_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    fields = [
        "experiment",
        "actual_class",
        "predicted_class",
        "pixels",
        "error_percent"
    ]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for experiment, matrix in all_matrices.items():

        for class_name in important_classes:

            if class_name not in class_names:
                continue

            actual = class_names.index(class_name)

            total = matrix[actual].sum()

            if total == 0:
                continue

            for predicted in range(NUM_CLASSES):

                if predicted == actual:
                    continue

                count = int(matrix[actual, predicted])

                if count == 0:
                    continue

                writer.writerow({
                    "experiment": experiment,
                    "actual_class": class_name,
                    "predicted_class": class_names[predicted],
                    "pixels": count,
                    "error_percent": round(
                        count / total * 100, 4
                    )
                })


print("\n" + "=" * 50)
print("CONFUSION MATRIX ANALYSIS COMPLETED")
print("=" * 50)
print(f"Output directory: {OUTPUT_DIR}")
