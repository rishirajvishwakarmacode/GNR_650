
from pathlib import Path
import random
from PIL import Image, ImageDraw
import math

ROOT = Path("D:\\IIT Bombay\\Academics\\Semester 3\\gnr650_projects\\Datasets\\dataset\\unlabelled_data")
OUTPUT = "unlabelled_sample.jpg"

random.seed(42)

files = [
    p for p in ROOT.iterdir()
    if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
]

sample = random.sample(files, min(200, len(files)))

cols = 10
cell_w, cell_h = 120, 110
thumb_w, thumb_h = 116, 82
rows = math.ceil(len(sample) / cols)

sheet = Image.new(
    "RGB",
    (cols * cell_w, rows * cell_h),
    "white"
)
draw = ImageDraw.Draw(sheet)

for i, path in enumerate(sample):
    x = (i % cols) * cell_w
    y = (i // cols) * cell_h

    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((thumb_w, thumb_h))
            sheet.paste(im, (x, y))
        draw.text((x, y + 84), f"{i}: {path.name[:14]}", fill="black")
    except Exception as e:
        draw.text((x, y), "READ ERROR", fill="red")

sheet.save(OUTPUT)
print(f"Saved {OUTPUT}; inspected {len(sample)} images.")
