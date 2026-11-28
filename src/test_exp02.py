
import torch

from dataset import CamVidDataset
from torch.utils.data import DataLoader

ROOT = "dataset/raw/camvid"

train_dataset = CamVidDataset(
    root=ROOT,
    split="train"
)

val_dataset = CamVidDataset(
    root=ROOT,
    split="val"
)

test_dataset = CamVidDataset(
    root=ROOT,
    split="test"
)

loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

images, masks = next(iter(loader))

print("\n=== EXPERIMENT 02 DATASET TEST ===")

print("Train samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Test samples:", len(test_dataset))

print("Image shape:", images.shape)
print("Mask shape:", masks.shape)

print("Image dtype:", images.dtype)
print("Mask dtype:", masks.dtype)

print("Image min:", images.min().item())
print("Image max:", images.max().item())

print("Mask min:", masks.min().item())
print("Mask max:", masks.max().item())

print("Unique mask classes:", torch.unique(masks))

print("Dataset test completed!")
