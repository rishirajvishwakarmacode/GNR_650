
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import random
import math

# --------------------------------------------------
# Configuration
# --------------------------------------------------
ROOT = Path(
    r"D:\\IIT Bombay\\Academics\\Semester 3\\gnr650_projects"
    r"\\Datasets\\dataset\\labelled_data"
)

OUTPUT = Path("labelled_class_contact_sheet.jpg")

SAMPLES_PER_CLASS = 8
SEED = 42

COLS = 8
THUMB_W = 140
THUMB_H = 105
LABEL_H = 38
CELL_W = THUMB_W + 8
CELL_H = THUMB_H + LABEL_H + 8

random.seed(SEED)

# --------------------------------------------------
# Discover class folders and sample images
# --------------------------------------------------
extensions = {".png", ".jpg", ".jpeg", ".webp"}

if not ROOT.is_dir():
    raise FileNotFoundError(f"Dataset directory not found: {ROOT}")

class_folders = sorted(
    p for p in ROOT.iterdir() if p.is_dir()
)

if not class_folders:
    raise RuntimeError("No class folders found.")

samples = []

for class_folder in class_folders:
    images = [
        p for p in class_folder.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

    selected = random.sample(
        images, min(SAMPLES_PER_CLASS, len(images))
    )

    for path in selected:
        samples.append((class_folder.name, path))

    print(
        f"{class_folder.name}: "
        f"{len(selected)} selected / {len(images)} available"
    )

# --------------------------------------------------
# Create contact sheet
# --------------------------------------------------
rows = math.ceil(len(samples) / COLS)

sheet = Image.new(
    "RGB",
    (COLS * CELL_W, rows * CELL_H),
    "white"
)

draw = ImageDraw.Draw(sheet)

try:
    font = ImageFont.truetype("arial.ttf", 12)
except OSError:
    font = ImageFont.load_default()

errors = 0

for i, (class_name, path) in enumerate(samples):
    x = (i % COLS) * CELL_W
    y = (i // COLS) * CELL_H

    try:
        with Image.open(path) as image:
            image = image.convert("RGB")
            image.thumbnail((THUMB_W, THUMB_H))

            # Center the thumbnail in its cell.
            px = x + (THUMB_W - image.width) // 2
            py = y + (THUMB_H - image.height) // 2

            sheet.paste(image, (px, py))

        draw.text(
            (x + 2, y + THUMB_H + 3),
            class_name,
            fill="black",
            font=font
        )

        filename = path.name
        if len(filename) > 20:
            filename = filename[:17] + "..."

        draw.text(
            (x + 2, y + THUMB_H + 19),
            filename,
            fill="gray",
            font=font
        )

    except Exception as e:
        errors += 1
        draw.text(
            (x + 2, y + 5),
            f"ERROR: {path.name[:15]}",
            fill="red",
            font=font
        )

sheet.save(OUTPUT, quality=90)

print("\nContact sheet saved to:", OUTPUT.resolve())
print("Classes:", len(class_folders))
print("Images sampled:", len(samples))
print("Read errors:", errors)
