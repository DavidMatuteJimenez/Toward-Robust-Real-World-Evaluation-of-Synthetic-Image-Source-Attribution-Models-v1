"""Apply an ordered chain of image transforms."""
from .transforms import apply_transform


def apply_steps(image, steps):
    result = image
    for step in steps:
        result = apply_transform(result, step)
    return result
