
from pathlib import Path
import csv
import json

ROOT = Path("dataset/raw/camvid")
OUTPUT = Path("dataset")

classes = {}
class_id = 0

with open(ROOT / "class_dict.csv", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)

    for row in reader:
        name = row["name"].strip()

        rgb = [
            int(row["r"].strip()),
            int(row["g"].strip()),
            int(row["b"].strip())
        ]

        if name == "Void":
            classes[name] = {
                "id": 255,
                "rgb": rgb
            }
        else:
            classes[name] = {
                "id": class_id,
                "rgb": rgb
            }
            class_id += 1

output_path = OUTPUT / "class_mapping.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(classes, f, indent=4, ensure_ascii=False)

print("Class mapping created successfully!")
print("Trainable classes:", class_id)
print("Void ID: 255")
print("Saved to:", output_path)
