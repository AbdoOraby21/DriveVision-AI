
import torch
from torch.utils.data import DataLoader

from dataset import CamVidDataset

ROOT = "dataset/raw/camvid"

train_dataset = CamVidDataset(
    root=ROOT,
    split="train"
)

val_dataset = CamVidDataset(
    root=ROOT,
    split="val"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

images, masks = next(iter(train_loader))

print("\n=== DATALOADER TEST ===")
print("Train batches:", len(train_loader))
print("Validation batches:", len(val_loader))

print("Batch images:", images.shape)
print("Batch masks:", masks.shape)

print("Image dtype:", images.dtype)
print("Mask dtype:", masks.dtype)

print("GPU available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
