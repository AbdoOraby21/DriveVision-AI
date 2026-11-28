
import os
import csv
import json

import torch
import numpy as np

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

OUTPUT_DIR = "outputs/comparison"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================= CLASS MAPPING =================

with open(CLASS_MAPPING, "r", encoding="utf-8") as f:
    class_mapping = json.load(f)

id_to_name = {}

for name, info in class_mapping.items():

    class_id = info["id"]

    if class_id == IGNORE_INDEX:
        continue

    id_to_name[class_id] = name


# ================= NORMALIZATION =================

mean = torch.tensor(
    IMAGENET_MEAN,
    dtype=torch.float32
).view(3, 1, 1)

std = torch.tensor(
    IMAGENET_STD,
    dtype=torch.float32
).view(3, 1, 1)


# ================= DATASET =================

test_dataset = CamVidDataset(
    root=ROOT,
    split="test",
    image_size=IMAGE_SIZE,
    class_mapping_path=CLASS_MAPPING
)

print(f"\nTest samples: {len(test_dataset)}")


# ================= MODEL LOADING =================

def load_model(checkpoint_path):

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model = create_model(num_classes=NUM_CLASSES)

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("model")
    )

    if state_dict is None:
        raise KeyError(
            f"Model weights not found in {checkpoint_path}"
        )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model, checkpoint


# ================= EVALUATION =================

def evaluate_experiment(name, checkpoint_path):

    print("\n" + "=" * 55)
    print(f"Evaluating {name}")
    print("=" * 55)

    model, checkpoint = load_model(checkpoint_path)

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Epoch: {checkpoint.get('epoch', 'Unknown')}")

    confusion = torch.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=torch.int64,
        device=DEVICE
    )

    with torch.inference_mode():

        for index in range(len(test_dataset)):

            image, mask = test_dataset[index]

            # Dataset returns normalized images.
            # Exp01 was trained without normalization.
            if name == "Exp01":

                input_image = (
                    image * std + mean
                ).clamp(0, 1)

            else:
                input_image = image

            input_tensor = input_image.unsqueeze(0).to(DEVICE)

            output = model(input_tensor)

            prediction = torch.argmax(
                output,
                dim=1
            )[0]

            target = mask.to(DEVICE)

            valid = target != IGNORE_INDEX

            pred = prediction[valid].long()
            truth = target[valid].long()

            encoded = (
                NUM_CLASSES * truth + pred
            )

            batch_confusion = torch.bincount(
                encoded,
                minlength=NUM_CLASSES * NUM_CLASSES
            ).reshape(NUM_CLASSES, NUM_CLASSES)

            confusion += batch_confusion

            if (index + 1) % 50 == 0:
                print(
                    f"Processed {index + 1}/"
                    f"{len(test_dataset)} images"
                )

    # ================= METRICS =================

    tp = torch.diag(confusion).float()

    union = (
        confusion.sum(dim=0).float()
        + confusion.sum(dim=1).float()
        - tp
    )

    class_iou = tp / union.clamp(min=1)

    present_classes = union > 0

    miou = (
        class_iou[present_classes].mean().item() * 100
    )

    total_pixels = confusion.sum().item()

    pixel_accuracy = (
        tp.sum().item() / total_pixels * 100
        if total_pixels > 0 else 0
    )

    print(f"\n{name} Results")
    print(f"Pixel Accuracy: {pixel_accuracy:.2f}%")
    print(f"Test mIoU: {miou:.2f}%")

    # ================= SAVE CLASS RESULTS =================

    results = []

    for class_id in range(NUM_CLASSES):

        if union[class_id].item() == 0:
            iou_value = None
        else:
            iou_value = class_iou[class_id].item() * 100

        results.append({
            "class_id": class_id,
            "class_name": id_to_name.get(
                class_id,
                f"Unknown_{class_id}"
            ),
            "iou": (
                round(iou_value, 4)
                if iou_value is not None else ""
            )
        })

    csv_path = os.path.join(
        OUTPUT_DIR,
        f"{name.lower()}_class_iou.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_id",
                "class_name",
                "iou"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"Saved: {csv_path}")

    return {
        "experiment": name,
        "pixel_accuracy": round(pixel_accuracy, 4),
        "miou": round(miou, 4),
        "class_results": results
    }


# ================= RUN ALL EXPERIMENTS =================

all_results = []

for name, checkpoint_path in CHECKPOINTS.items():

    result = evaluate_experiment(
        name,
        checkpoint_path
    )

    all_results.append(result)


# ================= COMBINED CLASS COMPARISON =================

combined_path = os.path.join(
    OUTPUT_DIR,
    "class_iou_comparison.csv"
)

with open(
    combined_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    fieldnames = [
        "class_id",
        "class_name",
        "Exp01",
        "Exp02",
        "Exp03"
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for class_id in range(NUM_CLASSES):

        row = {
            "class_id": class_id,
            "class_name": id_to_name.get(
                class_id,
                f"Unknown_{class_id}"
            )
        }

        for result in all_results:

            value = result["class_results"][class_id]["iou"]

            row[result["experiment"]] = value

        writer.writerow(row)


# ================= SUMMARY =================

summary_path = os.path.join(
    OUTPUT_DIR,
    "experiment_summary.csv"
)

with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "experiment",
            "pixel_accuracy",
            "miou"
        ]
    )

    writer.writeheader()

    for result in all_results:

        writer.writerow({
            "experiment": result["experiment"],
            "pixel_accuracy": result["pixel_accuracy"],
            "miou": result["miou"]
        })


print("\n" + "=" * 55)
print("FINAL COMPARISON")
print("=" * 55)

for result in all_results:

    print(
        f"{result['experiment']}: "
        f"mIoU={result['miou']:.2f}% | "
        f"Pixel Accuracy={result['pixel_accuracy']:.2f}%"
    )

print("\nAll evaluations completed successfully.")
print(f"Results directory: {OUTPUT_DIR}")
