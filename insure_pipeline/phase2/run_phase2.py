#!/usr/bin/env python3
"""Expanded perturbation test extending the existing genimage_test project."""
import argparse
import json
import random
import sys
from pathlib import Path

import yaml
from PIL import Image, __version__ as PIL_VERSION

from perturb.chains import apply_steps
from perturb.manifest import create_manifest, file_sha256, version
from perturb.quality import jpeg_psnr

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-name", default="pilot_10_conditions")
    parser.add_argument("--only", default=None, help="Run just one named condition")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_file = (ROOT / args.config).resolve()
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    input_dir = (ROOT / config["input_dir"]).resolve()
    output_dir = (ROOT / config["output_dir"] / args.run_name).resolve()
    conditions = config["conditions"]
    if args.only:
        conditions = [c for c in conditions if c["id"] == args.only]
        if not conditions:
            raise SystemExit(f"Unknown condition: {args.only}")

    sample_specs = config["samples"]
    missing = [filename for filename in sample_specs if not (input_dir / filename).is_file()]
    if missing:
        raise SystemExit(f"Missing GenImage sample(s) under {input_dir}: {missing}")

    print(f"Input: {input_dir}")
    print(f"Sources: {len(sample_specs)} (original GenImage; train/ai pilot samples)")
    print(f"Conditions: {len(conditions)}")
    print(f"Expected outputs: {len(sample_specs) * len(conditions)}")
    for condition in conditions:
        print(f"  {condition['id']}: {condition['steps']}")
    if args.dry_run:
        print("DRY RUN OK: no outputs created")
        return

    if output_dir.exists():
        raise SystemExit(f"Output already exists (will not overwrite): {output_dir}\nChoose another --run-name")
    try:
        import augly.image  # noqa: F401
    except ImportError as exc:
        raise SystemExit('Install dependencies in a venv: python -m pip install -r requirements.txt') from exc

    random.seed(int(config["seed"]))
    output_dir.mkdir(parents=True)
    # Save the settings used for this run.
    (output_dir / "config_used.yaml").write_bytes(config_file.read_bytes())
    manifest_handle, writer = create_manifest(output_dir / "manifest.csv")
    total = 0
    try:
        for filename, meta in sample_specs.items():
            source = input_dir / filename
            source_sha = file_sha256(source)
            with Image.open(source) as image:
                original = image.convert("RGB")
            for condition in conditions:
                cond_dir = output_dir / condition["id"]
                cond_dir.mkdir(exist_ok=True)
                # Save as PNG so the output does not add another JPEG encoding step.
                destination = cond_dir / f"{source.stem}__{condition['id']}.png"
                augmented = apply_steps(original.copy(), condition["steps"])
                augmented.save(destination, format="PNG")
                # Only compare same-sized JPEG-only conditions; other transformations are not aligned.
                only_jpeg = all(s["type"] == "jpeg" for s in condition["steps"])
                row = {
                    "generator": meta["generator"], "dataset_split": meta["dataset_split"],
                    "source_filename": filename, "original_dataset_path": meta["original_dataset_path"],
                    "input_copy_path": str(source), "source_sha256": source_sha,
                    "condition": condition["id"], "steps_json": json.dumps(condition["steps"], sort_keys=True),
                    "seed": int(config["seed"]), "output_file": str(destination.relative_to(output_dir)),
                    "output_sha256": file_sha256(destination), "input_width": original.width,
                    "input_height": original.height, "output_width": augmented.width,
                    "output_height": augmented.height, "output_bytes": destination.stat().st_size,
                    "jpeg_psnr_db": jpeg_psnr(original, augmented) if only_jpeg else "",
                    "augly_version": version("augly"), "pillow_version": PIL_VERSION,
                    "pyyaml_version": version("PyYAML"), "output_format": "PNG_lossless_after_transforms",
                }
                writer.writerow(row)
                total += 1
                print(f"[{total:02d}] {meta['generator']}: {condition['id']} -> {destination.name}")
    finally:
        manifest_handle.close()
    print(f"DONE: {total} transformed images")
    print(f"MANIFEST: {output_dir / 'manifest.csv'}")


if __name__ == "__main__":
    main()
