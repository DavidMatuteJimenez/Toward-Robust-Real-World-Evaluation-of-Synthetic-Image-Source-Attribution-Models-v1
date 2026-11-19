"""Simple aligned same-resolution check for JPEG-only conditions."""
import math
from PIL import ImageChops, ImageStat


def jpeg_psnr(original, modified):
    if original.size != modified.size:
        return ""
    difference = ImageChops.difference(original.convert("RGB"), modified.convert("RGB"))
    channel_rms = ImageStat.Stat(difference).rms
    mean_squared_error = sum(r * r for r in channel_rms) / len(channel_rms)
    if mean_squared_error == 0:
        return "inf"
    return f"{10 * math.log10(255 * 255 / mean_squared_error):.3f}"
