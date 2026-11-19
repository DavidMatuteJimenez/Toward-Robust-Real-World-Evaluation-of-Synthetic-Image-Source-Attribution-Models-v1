#!/usr/bin/env python3
"""Optional TrustMark Q embed/recover benchmark; not required by initial Phase 3 run.

TrustMark is an external package. Its pretrained weights may be downloaded on first use.
Run only inside a suitable SLURM allocation and a separate verified environment.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent
WM_FIELDS = ['source_filename', 'generator', 'payload', 'model_variant', 'source_original_path',
             'watermarked_path', 'baseline_detected', 'baseline_exact', 'clean_control_detected']
TRIAL_FIELDS = ['source_filename', 'generator', 'condition', 'operation', 'requested_area_removed_percent',
                'actual_area_removed_percent', 'watermarked_input', 'output_file',
                'watermark_detected', 'exact_payload_recovered', 'decoded_payload', 'decoded_schema']


def sources():
    cfg = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
    path = (ROOT / cfg['phase2_source_config']).resolve()
    prior = yaml.safe_load(path.read_text())
    return (path.parent.parent / prior['input_dir']).resolve(), prior['samples']


def trustmark_model():
    try:
        from trustmark import TrustMark
    except ImportError as exc:
        raise SystemExit('TrustMark not installed. Install trustmark==0.9.2 in the separate Phase 3 environment.') from exc
    return TrustMark(verbose=False, model_type='Q')


def encode(args):
    original_dir, samples = sources()
    output_dir = (ROOT / '../data/phase3_watermarked' / args.run_name).resolve()
    print('Originals:', original_dir)
    print('TrustMark output:', output_dir)
    print(f'Images: {len(samples)}')
    if args.dry_run:
        print('DRY RUN OK - no encoding attempted')
        return
    if output_dir.exists():
        raise SystemExit(f'Output exists, refusing overwrite: {output_dir}')
    tm = trustmark_model()
    image_dir = output_dir / 'images'
    image_dir.mkdir(parents=True)
    with (output_dir / 'watermark_manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=WM_FIELDS)
        writer.writeheader()
        for filename, meta in samples.items():
            source = original_dir / filename
            if not source.is_file():
                raise SystemExit(f'Missing original: {source}')
            with Image.open(source) as f:
                original = f.convert('RGB')
            # 8 ASCII hex characters: fits default BCH_5 protected payload size.
            payload = hashlib.sha256(('insure-p3:' + filename).encode()).hexdigest()[:8]
            encoded = tm.encode(original, payload)
            encoded_path = image_dir / filename  # Preserve exact source names for Phase 3 input mapping.
            encoded.save(encoded_path, format='PNG')
            detected_payload, present, schema = tm.decode(encoded)
            _, control_present, _ = tm.decode(original)
            row = dict(source_filename=filename, generator=meta['generator'], payload=payload,
                       model_variant='Q', source_original_path=str(source),
                       watermarked_path=str(encoded_path), baseline_detected=int(bool(present)),
                       baseline_exact=int(bool(present and detected_payload == payload)),
                       clean_control_detected=int(bool(control_present)))
            writer.writerow(row)
            handle.flush()
            print(f'{meta["generator"]}: embedded Q payload, baseline recovery={bool(row["baseline_exact"])}')
    print('WATERMARK MANIFEST:', output_dir / 'watermark_manifest.csv')


def decode(args):
    watermark_dir = Path(args.watermark_dir).expanduser().resolve()
    transformed_dir = Path(args.transformed_dir).expanduser().resolve()
    with (watermark_dir / 'watermark_manifest.csv').open(newline='', encoding='utf-8') as f:
        payloads = {r['source_filename']: r for r in csv.DictReader(f)}
    with (transformed_dir / 'manifest.csv').open(newline='', encoding='utf-8') as f:
        transformed = list(csv.DictReader(f))
    if not transformed:
        raise SystemExit('No transformed images found')
    # Prevent accidental interpretation of clean images as a watermarked experiment.
    for row in transformed:
        source = Path(row['input_copy_path']).resolve()
        expected = Path(payloads[row['source_filename']]['watermarked_path']).resolve()
        if source != expected:
            raise SystemExit(f'Input mismatch; need to transform TrustMark images, not originals: {source} != {expected}')
    output_path = transformed_dir / 'watermark_trials.csv'
    if output_path.exists():
        raise SystemExit(f'Output already exists, refusing overwrite: {output_path}')
    print(f'Decoding {len(transformed)} watermarked transformations')
    if args.dry_run:
        print('DRY RUN OK - no decoder initialized')
        return
    tm = trustmark_model()
    with output_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        for index, row in enumerate(transformed, start=1):
            path = transformed_dir / row['output_file']
            with Image.open(path) as f:
                transformed_img = f.convert('RGB')
            recovered, present, schema = tm.decode(transformed_img)
            expected = payloads[row['source_filename']]['payload']
            correct = bool(present and recovered == expected)
            writer.writerow(dict(
                source_filename=row['source_filename'], generator=row['generator'],
                condition=row['condition'], operation=row['operation'],
                requested_area_removed_percent=row['requested_area_removed_percent'],
                actual_area_removed_percent=row['actual_area_removed_percent'],
                watermarked_input=row['input_copy_path'], output_file=str(path),
                watermark_detected=int(bool(present)), exact_payload_recovered=int(correct),
                decoded_payload=str(recovered) if present else '',
                decoded_schema=str(schema) if present else ''))
            handle.flush()
            print(f'[{index:02d}] {row["generator"]}: {row["condition"]}: exact={correct}', flush=True)
    print('TRIALS:', output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    emb = sub.add_parser('embed')
    emb.add_argument('--run-name', default='trustmark_q_v1')
    emb.add_argument('--dry-run', action='store_true')
    dec = sub.add_parser('decode')
    dec.add_argument('--watermark-dir', required=True)
    dec.add_argument('--transformed-dir', required=True)
    dec.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.command == 'embed':
        encode(args)
    else:
        decode(args)


if __name__ == '__main__':
    main()
