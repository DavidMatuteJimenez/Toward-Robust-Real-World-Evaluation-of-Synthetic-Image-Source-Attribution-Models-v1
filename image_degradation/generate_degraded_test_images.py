#!/usr/bin/env python3
"""Generate 10 controlled degraded versions of each held-out GenImage test image.

One standalone Python file; no Cyril pilot data or Universal Attribution model code.
Reads image identity and TRUE source from the saved split-1 predictions NPZ.
All five splits reuse these same 27,000 original test images.
Inputs are read-only. Output goes outside the GitHub repository by default.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from collections import Counter
from pathlib import Path

# DGX head/login nodes have strict resource limits; keep NumPy from creating many threads.
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from PIL import Image, ImageChops, ImageStat, __version__ as PIL_VERSION

DEFAULT_BASE = Path("/network/rit/dgx/dgx_facets_lab/David/GenImage_Robustness/Generator_Robustness")
PREDICTIONS_REL = Path("clean_results/split1/vit_base_patch16_clip_224.laion2b/split1_block8_predictions.npz")
ANNOTATION_PREFIX = "dataset/GenImage/"

# The exact 10 conditions planned in our INSuRE research notes / Cyril's Phase 2.
# Every condition starts from the CLEAN original; only a chain has sequential steps.
CONDITIONS = [
    {"id": "jpeg_q90", "steps": [{"type": "jpeg", "quality": 90}]},
    {"id": "jpeg_q70", "steps": [{"type": "jpeg", "quality": 70}]},
    {"id": "jpeg_q50", "steps": [{"type": "jpeg", "quality": 50}]},
    {"id": "resize_075", "steps": [{"type": "resize", "factor": 0.75}]},
    {"id": "resize_050", "steps": [{"type": "resize", "factor": 0.50}]},
    {"id": "resize_025", "steps": [{"type": "resize", "factor": 0.25}]},
    {"id": "sharpen_15", "steps": [{"type": "sharpen", "factor": 1.5}]},
    {"id": "sharpen_25", "steps": [{"type": "sharpen", "factor": 2.5}]},
    {"id": "screenshot_mobile", "steps": [{"type": "screenshot", "template": "mobile"}]},
    {"id": "chain_resize050_jpeg70_jpeg70", "steps": [
        {"type": "resize", "factor": 0.50},
        {"type": "jpeg", "quality": 70},
        {"type": "jpeg", "quality": 70},
    ]},
]
FIELDS = [
    "original_relative_path", "original_full_path", "true_source", "split1_group",
    "condition", "steps_json", "output_relative_path", "output_full_path",
    "original_sha256", "output_sha256", "original_width", "original_height",
    "output_width", "output_height", "output_bytes", "jpeg_psnr_db",
    "output_format", "augly_version", "pillow_version",
]


def hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_relative_path(path_str):
    raw = str(path_str).replace("\\", "/").removeprefix("./")
    if not raw.startswith(ANNOTATION_PREFIX):
        raise ValueError(f"Not a GenImage annotation path: {path_str}")
    rel = Path(raw[len(ANNOTATION_PREFIX):])
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) < 4:
        raise ValueError(f"Unsafe GenImage annotation path: {path_str}")
    return rel


def read_test_inventory(npz_path, originals_dir, expected_count):
    """True labels are important: real images may live under wukong/val/nature."""
    records = {}
    with np.load(npz_path, allow_pickle=True) as npz:
        for group in ("known", "unknown"):
            paths = npz[f"{group}_image_paths"]
            labels = npz[f"{group}_labels"].astype(int)
            names = npz[f"{group}_class_names"].astype(str)
            if len(paths) != len(labels):
                raise ValueError(f"Mismatched {group} labels and paths")
            for raw_path, index in zip(paths, labels):
                if index < 0 or index >= len(names):
                    raise ValueError(f"Bad {group} source label {index}")
                relative = dataset_relative_path(raw_path)
                true_source = str(names[index])
                key = relative.as_posix()
                if key in records:
                    raise ValueError(f"Duplicate test image in NPZ: {key}")
                if "nature" in relative.parts and true_source.lower() != "real":
                    raise ValueError(f"Nature-image label not real: {key} -> {true_source}")
                if "ai" in relative.parts and true_source.lower() == "real":
                    raise ValueError(f"AI-image label incorrectly real: {key}")
                records[key] = (relative, true_source, group)
    if len(records) != expected_count:
        raise ValueError(f"Expected {expected_count} images; found {len(records)} in {npz_path}")
    missing = [key for key in records if not (originals_dir / key).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} test images missing. Examples: {missing[:3]}")
    source_counts = Counter(record[1] for record in records.values())
    if expected_count == 27000:
        if len(source_counts) != 9 or set(source_counts.values()) != {3000}:
            raise ValueError(f"Expected 3,000 images from each of 9 sources: {source_counts}")
    return sorted(records.values(), key=lambda r: r[0].as_posix()), source_counts


def transform(img, step, aug):
    """Same AugLy operations/parameters as the original 10-condition pilot."""
    kind = step["type"]
    if kind == "jpeg":
        return aug.encoding_quality(img, quality=int(step["quality"])).convert("RGB")
    if kind == "resize":
        return aug.scale(img, factor=float(step["factor"]), interpolation=Image.LANCZOS).convert("RGB")
    if kind == "sharpen":
        return aug.sharpen(img, factor=float(step["factor"])).convert("RGB")
    if kind == "screenshot":
        from augly import utils
        if step["template"] != "mobile":
            raise ValueError("Only screenshot_mobile is configured")
        template = Path(utils.SCREENSHOT_TEMPLATES_DIR) / "mobile.png"
        if not template.is_file():
            raise FileNotFoundError(f"AugLy screenshot template missing: {template}")
        return aug.overlay_onto_screenshot(
            img, template_filepath=str(template), crop_src_to_fit=False,
            resize_src_to_match_template=True,
        ).convert("RGB")
    raise ValueError(f"Unsupported transformation: {kind}")


def apply_condition(original, condition, aug):
    result = original.copy()
    for step in condition["steps"]:
        result = transform(result, step, aug)
    return result


def jpeg_psnr(original, degraded):
    if original.size != degraded.size:
        return ""
    diff = ImageChops.difference(original, degraded)
    rms = ImageStat.Stat(diff).rms
    mse = sum(v * v for v in rms) / len(rms)
    if mse == 0:
        return "inf"
    return f"{10 * math.log10(255 * 255 / mse):.3f}"


def verify_run_settings(meta_path, current):
    if meta_path.exists():
        prior = json.loads(meta_path.read_text(encoding="utf-8"))
        if prior != current:
            raise RuntimeError(f"Settings changed for this run: {meta_path}. Use a new --run-name.")
        return
    temporary = meta_path.with_name(meta_path.name + ".partial")
    temporary.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, meta_path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=DEFAULT_BASE,
                   help="Generator_Robustness directory on DGX")
    p.add_argument("--predictions", type=Path, default=None,
                   help="Override Split 1 saved NPZ (used only for image IDs/true labels)")
    p.add_argument("--originals", type=Path, default=None,
                   help="Override the 27k clean test_images folder")
    p.add_argument("--output", type=Path, default=None,
                   help="Output root (default: BASE/degraded_test_images)")
    p.add_argument("--run-name", default="pilot_18", help="Separate pilot/full output runs")
    p.add_argument("--sample-per-source", type=int, default=0,
                   help="0: all images; 2: pilot with 18 total images")
    p.add_argument("--only", default=None, help="Run a single named condition")
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--expected-count", type=int, default=27000,
                   help="Only change for small test fixtures; production uses 27000")
    p.add_argument("--dry-run", action="store_true", help="Verify inputs and planned work; no writes")
    p.add_argument("--list-conditions", action="store_true")
    args = p.parse_args()

    if args.list_conditions:
        for c in CONDITIONS:
            print(f"{c['id']}: {json.dumps(c['steps'])}")
        return
    if not args.run_name or any(not (c.isascii() and (c.isalnum() or c in "_-")) for c in args.run_name):
        p.error("--run-name must use letters, digits, '_' and '-' only")
    if args.shards < 1 or not (0 <= args.shard < args.shards):
        p.error("--shard must be in [0, --shards-1]")
    if args.expected_count < 1 or args.sample_per_source < 0:
        p.error("--expected-count must be positive; --sample-per-source must be nonnegative")
    selected_conditions = CONDITIONS
    if args.only:
        selected_conditions = [c for c in CONDITIONS if c["id"] == args.only]
        if not selected_conditions:
            p.error(f"Invalid condition {args.only!r}")

    base = args.base.expanduser().resolve()
    originals = (args.originals or (base / "test_images")).expanduser().resolve()
    predictions = (args.predictions or (base / PREDICTIONS_REL)).expanduser().resolve()
    out_root = (args.output or (base / "degraded_test_images")).expanduser().resolve() / args.run_name
    if not originals.is_dir() or not predictions.is_file():
        raise FileNotFoundError(f"Missing original images {originals} or predictions {predictions}")
    # Do not allow writing over the original dataset or inside it.
    if out_root == originals or originals in out_root.parents or out_root in originals.parents:
        raise ValueError("Output directory overlaps original images")

    inventory, counts = read_test_inventory(predictions, originals, args.expected_count)
    if args.sample_per_source:
        sampled = []
        included = Counter()
        for rec in inventory:
            if included[rec[1]] < args.sample_per_source:
                sampled.append(rec)
                included[rec[1]] += 1
        if included != Counter({source: args.sample_per_source for source in counts}):
            raise ValueError(f"Could not sample requested images by source: {included}")
        inventory = sampled
    # Divide across independent SLURM array tasks. Each image is handled by just one task.
    batch = [rec for i, rec in enumerate(inventory) if i % args.shards == args.shard]
    print(f"Clean test images: {originals}", flush=True)
    print(f"True source counts: {dict(sorted(counts.items()))}", flush=True)
    print(f"Images for this task: {len(batch)} of {len(inventory)}", flush=True)
    print(f"Conditions: {', '.join(c['id'] for c in selected_conditions)}", flush=True)
    print(f"Planned outputs for task: {len(batch) * len(selected_conditions)}", flush=True)
    print(f"Output location: {out_root}", flush=True)
    if args.dry_run:
        print("DRY RUN OK. No images or files generated.", flush=True)
        return

    try:
        import augly.image as aug
    except ImportError as exc:
        raise SystemExit("AugLy not installed. Install image_degradation/requirements.txt first.") from exc

    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / f"manifest_shard_{args.shard:02d}_of_{args.shards:02d}.csv"
    settings_path = out_root / f"settings_shard_{args.shard:02d}_of_{args.shards:02d}.json"
    config_digest = hashlib.sha256(json.dumps(CONDITIONS, sort_keys=True).encode()).hexdigest()
    run_settings = {
        "conditions_sha256": config_digest, "selected_conditions": [c['id'] for c in selected_conditions],
        "base": str(base), "originals": str(originals), "predictions": str(predictions),
        "predictions_sha256": hash_file(predictions), "out_root": str(out_root),
        "sample_per_source": args.sample_per_source, "expected_count": args.expected_count,
        "shards": args.shards, "shard": args.shard,
    }
    verify_run_settings(settings_path, run_settings)
    try:
        augly_version = importlib.metadata.version("augly")
    except importlib.metadata.PackageNotFoundError:
        augly_version = "unknown"
    done = set()
    if manifest_path.exists():
        with manifest_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("original_relative_path") and row.get("condition"):
                    done.add((row["original_relative_path"], row["condition"]))
    is_new = not manifest_path.exists()
    created = skipped = 0
    with manifest_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
            fh.flush()
        for i, (rel, true_source, group) in enumerate(batch, 1):
            source_path = originals / rel
            original = None
            source_hash = None
            for condition in selected_conditions:
                cond_id = condition["id"]
                key = (rel.as_posix(), cond_id)
                # Preserve the complete generator-specific relative path to avoid collisions.
                relative_out = Path(cond_id) / rel.parent / (rel.name + "__" + cond_id + ".png")
                dst = out_root / relative_out
                if key in done and dst.is_file() and dst.stat().st_size:
                    skipped += 1
                    continue
                if original is None:
                    with Image.open(source_path) as file:
                        original = file.convert("RGB")
                    source_hash = hash_file(source_path)
                if source_hash is None:
                    source_hash = hash_file(source_path)
                try:
                    result = apply_condition(original, condition, aug)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    temporary = dst.with_name(dst.name + ".partial")
                    try:
                        result.save(temporary, format="PNG")
                        os.replace(temporary, dst)
                    finally:
                        temporary.unlink(missing_ok=True)
                    row = {
                        "original_relative_path": rel.as_posix(),
                        "original_full_path": str(source_path),
                        "true_source": true_source,
                        "split1_group": group,
                        "condition": cond_id,
                        "steps_json": json.dumps(condition["steps"], sort_keys=True),
                        "output_relative_path": relative_out.as_posix(),
                        "output_full_path": str(dst),
                        "original_sha256": source_hash,
                        "output_sha256": hash_file(dst),
                        "original_width": original.width, "original_height": original.height,
                        "output_width": result.width, "output_height": result.height,
                        "output_bytes": dst.stat().st_size,
                        "jpeg_psnr_db": jpeg_psnr(original, result) if len(condition["steps"]) == 1
                                         and condition["steps"][0]["type"] == "jpeg" else "",
                        "output_format": "PNG (after requested in-memory transformations)",
                        "augly_version": augly_version, "pillow_version": PIL_VERSION,
                    }
                    writer.writerow(row)
                    fh.flush()  # Last successful image is always resumable.
                    done.add(key)
                    created += 1
                except Exception as exc:
                    raise RuntimeError(f"Failed processing {rel} under {cond_id}") from exc
            if i % 100 == 0:
                print(f"[{i}/{len(batch)} originals] new={created}, resumed={skipped}", flush=True)
    print(f"DONE: created={created}, skipped={skipped}. Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
