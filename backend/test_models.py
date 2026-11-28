
from model_manager import model_manager, DEVICE

print("Device:", DEVICE)
print("CUDA available:", DEVICE.type == "cuda")

for model_id in ["exp01", "exp02", "exp03"]:
    print(f"\nLoading {model_id}...")

    model = model_manager.get_model(model_id)

    print("Model loaded successfully!")

print("\nAll models loaded successfully.")
print(model_manager.get_models_info())
