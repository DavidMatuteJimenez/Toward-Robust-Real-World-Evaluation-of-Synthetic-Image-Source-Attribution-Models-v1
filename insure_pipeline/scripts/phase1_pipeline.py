from pathlib import Path
from PIL import Image

original = Path("data/original")
stage1 = Path("data/stage1_upload")
stage2 = Path("data/stage2_repost")

for image_path in original.iterdir():
    if image_path.suffix.lower() not in [".png", ".jpg", ".jpeg"]:
        continue

    # Stage 1: simulate first social media upload
    with Image.open(image_path) as source:
        img = source.convert("RGB")

    img.thumbnail((1080, 1080))
    first_output = stage1 / f"{image_path.stem}_stage1.jpg"
    img.save(first_output, "JPEG", quality=85)

    # Stage 2: simulate download and repost
    with Image.open(first_output) as repost:
        second_output = stage2 / f"{image_path.stem}_stage2.jpg"
        repost.save(second_output, "JPEG", quality=75)

    print(f"Processed: {image_path.name}")
    print(f"Stage 1: {first_output}")
    print(f"Stage 2: {second_output}")
