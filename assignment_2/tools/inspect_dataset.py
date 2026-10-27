
from pathlib import Path
from collections import Counter
from PIL import Image

# ROOT = Path("D:\IIT Bombay\Academics\Semester 3\gnr650_projects\Datasets\dataset")  # Change to your dataset root
ROOT=Path("/janaki/common/rishiraj/dataset")
unlabelled = ROOT / "unlabelled_data"
labelled = ROOT / "labelled_data"

extensions = {".png", ".jpg", ".jpeg", ".webp"}

def inspect_images(paths, limit=500):
    paths = list(paths)
    sizes = Counter()
    modes = Counter()
    errors = 0

    for path in paths[:limit]:
        try:
            with Image.open(path) as img:
                sizes[img.size] += 1
                modes[img.mode] += 1
        except Exception:
            errors += 1

    print(f"Images found: {len(paths)}")
    print(f"Inspected: {min(len(paths), limit)}")
    print(f"Most common dimensions: {sizes.most_common(5)}")
    print(f"Image modes: {modes}")
    print(f"Read errors: {errors}")

if unlabelled.exists():
    print("\n=== UNLABELLED DATA ===")
    inspect_images(
        p for p in unlabelled.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )

if labelled.exists():
    print("\n=== LABELLED DATA ===")
    counts = {}
    for folder in sorted(labelled.iterdir()):
        if folder.is_dir():
            counts[folder.name] = sum(
                1 for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() in extensions
            )

    print(f"Number of class folders: {len(counts)}")
    print(f"Total labelled images: {sum(counts.values())}")
    print("Images per class:")
    for name, count in counts.items():
        print(f"  {name}: {count}")
    print("\nLabelled image dimensions:")
    inspect_images(
        p for p in labelled.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    )
