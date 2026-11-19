"""Controlled AugLy transformations with explicit parameter values."""
from pathlib import Path
from PIL import Image


def apply_transform(img, step):
    # Lazy import makes --dry-run work before AugLy is installed.
    import augly.image as aug

    operation = step["type"]
    if operation == "jpeg":
        # AugLy makes one in-memory JPEG encode/decode at this quality.
        return aug.encoding_quality(img, quality=int(step["quality"])).convert("RGB")
    if operation == "resize":
        # Use fixed interpolation across every sample.
        return aug.scale(img, factor=float(step["factor"]), interpolation=Image.LANCZOS).convert("RGB")
    if operation == "sharpen":
        return aug.sharpen(img, factor=float(step["factor"])).convert("RGB")
    if operation == "screenshot":
        if step["template"] != "mobile":
            raise ValueError("Only the mobile screenshot template is configured")
        from augly import utils
        template = Path(utils.SCREENSHOT_TEMPLATES_DIR) / "mobile.png"
        if not template.is_file():
            raise FileNotFoundError(f"AugLy mobile template not found: {template}")
        return aug.overlay_onto_screenshot(
            img, template_filepath=str(template), crop_src_to_fit=False,
            resize_src_to_match_template=True
        ).convert("RGB")
    raise ValueError(f"Unknown step type: {operation}")
