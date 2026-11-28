
from pathlib import Path
from PIL import Image

from inference import predict_image


ROOT_DIR = Path(__file__).resolve().parent.parent

# Use the first validation image
image_path = ROOT_DIR / "dataset" / "raw" / "camvid" / "val" / "0001TP_009030.png"

if not image_path.exists():
    raise FileNotFoundError(
        f"Test image not found: {image_path}\n"
        "Change image_path to an existing image inside dataset/val."
    )

image = Image.open(image_path)

for model_id in ["exp01", "exp02", "exp03"]:
    print(f"\nTesting {model_id}...")

    result = predict_image(image, model_id)

    print("Inference time:", result["inference_ms"], "ms")
    print("Image shape:", result["original"].shape)
    print("Mask shape:", result["mask"].shape)

    print("Top detected classes:")
    for item in result["class_stats"][:5]:
        print(
            f"  {item['class_name']}: "
            f"{item['percentage']}%"
        )

    output_dir = ROOT_DIR / "outputs" / "inference"
    output_dir.mkdir(parents=True, exist_ok=True)

    Image.fromarray(result["color_mask"]).save(
        output_dir / f"{model_id}_mask.png"
    )

    Image.fromarray(result["overlay"]).save(
        output_dir / f"{model_id}_overlay.png"
    )

print("\nInference tests completed.")
