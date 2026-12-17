
import json
from pathlib import Path

# Original CamVid mapping
SOURCE_MAPPING = Path("dataset/class_mapping.json")

# New Experiment 05 mapping
OUTPUT_MAPPING = Path("dataset/class_mapping_exp05.json")

# Each new class can contain multiple original classes
CLASS_GROUPS = {
    "Animal": ["Animal"],
    "Structure": ["Archway", "Bridge"],
    "Bicyclist": ["Bicyclist"],
    "Building": ["Building"],
    "Vehicle": [
        "Car",
        "MotorcycleScooter",
        "SUVPickupTruck",
        "Truck_Bus"
    ],
    "CartLuggagePram": ["CartLuggagePram"],
    "Child": ["Child"],
    "Column_Pole": ["Column_Pole"],
    "Barrier": ["Fence", "Wall"],
    "LaneMarking": [
        "LaneMkgsDriv",
        "LaneMkgsNonDriv"
    ],
    "Misc_Text": ["Misc_Text"],
    "OtherMoving": ["OtherMoving"],
    "ParkingBlock": ["ParkingBlock"],
    "Pedestrian": ["Pedestrian"],
    "Road": ["Road"],
    "RoadShoulder": ["RoadShoulder"],
    "Sidewalk": ["Sidewalk"],
    "SignSymbol": ["SignSymbol"],
    "Sky": ["Sky"],
    "TrafficCone": ["TrafficCone"],
    "TrafficLight": ["TrafficLight"],
    "Vegetation": ["Tree", "VegetationMisc"]
}

with open(SOURCE_MAPPING, "r", encoding="utf-8") as f:
    original_mapping = json.load(f)

new_mapping = {}
class_id = 0

for new_class, original_classes in CLASS_GROUPS.items():

    for original_name in original_classes:

        if original_name not in original_mapping:
            raise ValueError(
                f"Missing original class: {original_name}"
            )

        original_info = original_mapping[original_name]

        new_mapping[original_name] = {
            "id": class_id,
            "rgb": original_info["rgb"]
        }

    class_id += 1

# Keep Void as ignored pixels
new_mapping["Void"] = {
    "id": 255,
    "rgb": original_mapping["Void"]["rgb"]
}

OUTPUT_MAPPING.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_MAPPING, "w", encoding="utf-8") as f:
    json.dump(new_mapping, f, indent=4, ensure_ascii=False)

print("=" * 50)
print("EXPERIMENT 05 MAPPING CREATED")
print("=" * 50)
print(f"Number of classes: {len(CLASS_GROUPS)}")
print(f"Mapping file: {OUTPUT_MAPPING}")

for index, (name, sources) in enumerate(CLASS_GROUPS.items()):
    print(f"{index:2d} | {name:<20} <- {', '.join(sources)}")

print("=" * 50)
