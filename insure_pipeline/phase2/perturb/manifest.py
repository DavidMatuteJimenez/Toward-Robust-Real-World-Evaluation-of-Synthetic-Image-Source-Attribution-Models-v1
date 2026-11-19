"""Record experiment provenance, output metadata and package versions."""
import csv
import hashlib
import importlib.metadata
from pathlib import Path

FIELDS = [
    "generator", "dataset_split", "source_filename", "original_dataset_path", "input_copy_path",
    "source_sha256", "condition", "steps_json", "seed", "output_file", "output_sha256",
    "input_width", "input_height", "output_width", "output_height", "output_bytes", "jpeg_psnr_db",
    "augly_version", "pillow_version", "pyyaml_version", "output_format",
]


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def create_manifest(path: Path):
    handle = path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=FIELDS)
    writer.writeheader()
    return handle, writer
