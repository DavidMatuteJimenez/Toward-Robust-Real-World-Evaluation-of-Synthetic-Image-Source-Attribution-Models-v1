#!/usr/bin/env python3
"""Non-destructive Phase 3 crop / blur / noise pilot on original or watermarked GenImage images.

Built to extend, not overwrite, the known working phase2 GenImage dataset manifest.
AugLy transformations; no watermarking model required for the initial pilot.
"""
import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import yaml
from PIL import Image, ImageChops, ImageStat, __version__ as pillow_version

ROOT = Path(__file__).resolve().parent
FIELDS = [
    'generator', 'dataset_split', 'source_filename', 'original_dataset_path',
    'input_copy_path', 'input_kind', 'source_sha256', 'condition', 'operation',
    'parameter_json', 'seed', 'output_file', 'output_sha256', 'input_width',
    'input_height', 'output_width', 'output_height', 'crop_box_pixels',
    'requested_area_removed_percent', 'actual_area_removed_percent',
    'psnr_db_if_aligned', 'output_format', 'pillow_version'
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def psnr_if_aligned(original, augmented):
    if original.size != augmented.size:
        return ''  # Crops have different dimensions: a direct full-frame PSNR is invalid.
    diff = ImageChops.difference(original.convert('RGB'), augmented.convert('RGB'))
    values = ImageStat.Stat(diff).rms
    mse = sum(v * v for v in values) / len(values)
    return 'inf' if mse == 0 else f'{10 * math.log10(255 * 255 / mse):.3f}'


def seeded_int(seed, filename, condition):
    digest = hashlib.sha256(f'{seed}|{filename}|{condition}'.encode()).hexdigest()
    return int(digest[:8], 16)


def apply_condition(img, cond, seed):
    import augly.image as aug
    op = cond['type']
    crop_box = ''
    actual_removed = ''
    if op == 'crop':
        removal = float(cond['area_removed'])
        if not (0 < removal < 1):
            raise ValueError('area_removed must be a fraction strictly between 0 and 1')
        # Calculate the crop based on the image area.
        side = math.sqrt(1 - removal)
        margin = 1 - side
        placement = cond.get('placement', 'center')
        if placement == 'center':
            x1 = y1 = margin / 2
        elif placement == 'seeded_offset':
            rng = random.Random(seed)
            x1, y1 = rng.random() * margin, rng.random() * margin
        else:
            raise ValueError(f'Unsupported crop placement: {placement}')
        x2, y2 = x1 + side, y1 + side
        result = aug.crop(img, x1=x1, y1=y1, x2=x2, y2=y2).convert('RGB')
        # The pixel bounds are approximate because PIL/AugLy round coordinates.
        crop_box = json.dumps([round(x1 * img.width, 2), round(y1 * img.height, 2),
                               round(x2 * img.width, 2), round(y2 * img.height, 2)])
        actual_removed = 100 * (1 - (result.width * result.height) / (img.width * img.height))
        if abs(actual_removed / 100 - removal) > 0.03:
            raise RuntimeError(f'Crop dimensions deviate too much: requested {removal}, got {actual_removed/100}')
        return result, crop_box, actual_removed
    if op == 'blur':
        result = aug.blur(img, radius=float(cond['radius'])).convert('RGB')
    elif op == 'noise':
        result = aug.random_noise(img, mean=0.0, var=float(cond['variance']), seed=seed).convert('RGB')
    else:
        raise ValueError(f'Unknown operation: {op}')
    return result, crop_box, actual_removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/default.yaml')
    parser.add_argument('--run-name', default='pilot_crops_v1')
    parser.add_argument('--input-dir', default=None,
                        help='Optional alternate images with SAME filenames (e.g. TrustMark-encoded copies)')
    parser.add_argument('--only', default=None, help='Run one named condition')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()

    config_path = (ROOT / args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    source_config_path = (ROOT / config['phase2_source_config']).resolve()
    source_config = yaml.safe_load(source_config_path.read_text(encoding='utf-8'))
    source_dir = (source_config_path.parent.parent / source_config['input_dir']).resolve()
    input_dir = Path(args.input_dir).expanduser().resolve() if args.input_dir else source_dir
    output_dir = (ROOT / config['output_dir'] / args.run_name).resolve()
    samples = source_config['samples']
    conditions = config['conditions']
    if args.only:
        conditions = [cond for cond in conditions if cond['id'] == args.only]
        if not conditions:
            raise SystemExit(f'Condition not found: {args.only}')
    missing = [name for name in samples if not (input_dir / name).is_file()]
    if missing:
        raise SystemExit(f'Missing input(s) in {input_dir}: {missing}')
    print('Source dataset:', source_dir)
    print('Actual input:', input_dir)
    print('Input kind:', 'original' if input_dir == source_dir else 'alternate (verify watermark manifest)')
    print('Conditions:', ', '.join(c['id'] for c in conditions))
    print(f'Images: {len(samples)}; expected outputs: {len(samples)*len(conditions)}')
    print('Output:', output_dir)
    if args.dry_run:
        print('DRY RUN OK - nothing written')
        return
    if output_dir.exists():
        raise SystemExit(f'Output directory already exists (refusing overwrite): {output_dir}')

    # Import only for a run; dry-run can be performed before activating AugLy.
    import augly.image  # noqa: F401
    output_dir.mkdir(parents=True)
    (output_dir / 'phase3_config_used.yaml').write_bytes(config_path.read_bytes())
    (output_dir / 'phase2_source_config_used.yaml').write_bytes(source_config_path.read_bytes())
    with (output_dir / 'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        total = 0
        for filename, metadata in samples.items():
            source_path = input_dir / filename
            with Image.open(source_path) as loaded:
                original = loaded.convert('RGB')
            for cond in conditions:
                condition_id = cond['id']
                image_seed = seeded_int(config['seed'], filename, condition_id)
                augmented, crop_box, actual_removed = apply_condition(original.copy(), cond, image_seed)
                cond_dir = output_dir / condition_id
                cond_dir.mkdir(exist_ok=True)
                destination = cond_dir / f'{source_path.stem}__{condition_id}.png'
                augmented.save(destination, format='PNG')
                with Image.open(destination) as saved:
                    saved.verify()
                writer.writerow({
                    'generator': metadata['generator'],
                    'dataset_split': metadata['dataset_split'],
                    'source_filename': filename,
                    'original_dataset_path': metadata['original_dataset_path'],
                    'input_copy_path': str(source_path),
                    'input_kind': 'original' if input_dir == source_dir else 'alternate',
                    'source_sha256': sha256(source_path),
                    'condition': condition_id,
                    'operation': cond['type'],
                    'parameter_json': json.dumps(cond, sort_keys=True),
                    'seed': image_seed,
                    'output_file': str(destination.relative_to(output_dir)),
                    'output_sha256': sha256(destination),
                    'input_width': original.width, 'input_height': original.height,
                    'output_width': augmented.width, 'output_height': augmented.height,
                    'crop_box_pixels': crop_box,
                    'requested_area_removed_percent': round(100*float(cond['area_removed']), 2) if cond['type']=='crop' else '',
                    'actual_area_removed_percent': round(actual_removed, 3) if cond['type']=='crop' else '',
                    'psnr_db_if_aligned': psnr_if_aligned(original, augmented),
                    'output_format': 'PNG_lossless_after_transforms',
                    'pillow_version': pillow_version,
                })
                handle.flush()
                total += 1
                print(f'[{total:02d}] {metadata["generator"]}: {condition_id} -> {destination.name}', flush=True)
    print(f'DONE: {total} transformed images')
    print('MANIFEST:', output_dir / 'manifest.csv')


if __name__ == '__main__':
    main()
