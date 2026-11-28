
from pathlib import Path
import zipfile

ROOT = Path("dataset/raw/camvid")

print("=== ALL DATASET FOLDERS ===")

for folder in sorted(ROOT.rglob("*")):
    if folder.is_dir():
        count = len(list(folder.glob("*.png")))
        print(f"{folder}: {count} PNG files")

print("\n=== ALL PNG FILES ===")

for folder in sorted(ROOT.rglob("*")):
    if folder.is_dir():
        files = list(folder.glob("*.png"))
        if files:
            print(folder.name, ":", len(files))

print("\n=== ZIP FILES ===")

for archive in Path("dataset/raw").glob("*.zip"):
    print("\nArchive:", archive)
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        print("Total files:", len(names))

        for name in names:
            if any(x in name.lower() for x in
                   ["train_labels", "val_labels", "val/"]):
                print(name)
