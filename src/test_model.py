
import torch
from model import create_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

model = create_model(num_classes=31)
model = model.to(device)
model.eval()

# Dummy input: Batch 4, RGB, 240x320
x = torch.randn(4, 3, 240, 320).to(device)

with torch.no_grad():
    output = model(x)

print("\n=== MODEL TEST ===")
print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Output dtype:", output.dtype)
print("GPU:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
print("Model parameters:", sum(p.numel() for p in model.parameters()))
print("GPU Memory:", round(torch.cuda.memory_allocated() / 1024**2, 2), "MB" if device.type == "cuda" else "N/A")
