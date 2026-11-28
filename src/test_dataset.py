
import torch

from dataset import CamVidDataset

ROOT = "dataset/raw/camvid"

train_dataset = CamVidDataset(
    root=ROOT,
    split="train"
)

image, mask = train_dataset[0]

print("\n=== DATASET TEST ===")

print("Dataset size:", len(train_dataset))
print("Image shape:", image.shape)
print("Mask shape:", mask.shape)

print("Image dtype:", image.dtype)
print("Mask dtype:", mask.dtype)

print("Image min:", image.min().item())
print("Image max:", image.max().item())

print("Unique mask IDs:", torch.unique(mask).tolist())

print("Image tensor:", image.shape)
print("Mask tensor:", mask.shape)
