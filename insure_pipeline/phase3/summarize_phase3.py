#!/usr/bin/env python3
"""Create a basic factual summary of transformation outputs (not model performance)."""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir', type=Path)
    args = ap.parse_args()
    path = args.run_dir / 'manifest.csv'
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        groups[row['condition']].append(row)
    print(f'Read {len(rows)} transformed images from {path}')
    print('Condition                         N   Area removed (%)  PSNR (dB, aligned)')
    print('-' * 79)
    for cond, subset in sorted(groups.items()):
        area = [float(x['actual_area_removed_percent']) for x in subset if x['actual_area_removed_percent']]
        psnr = [float(x['psnr_db_if_aligned']) for x in subset if x['psnr_db_if_aligned'] and x['psnr_db_if_aligned'] != 'inf']
        area_str = f'{statistics.mean(area):.2f}' if area else 'N/A'
        psnr_str = f'{statistics.mean(psnr):.2f}' if psnr else 'N/A'
        print(f'{cond:33s} {len(subset):2d}  {area_str:>10s}        {psnr_str:>12s}')
    print('\nNOTE: Crop PSNR is intentionally N/A: cropped outputs are not pixel-aligned with the full image.')
    print('NOTE: These are image-quality diagnostics, not watermark recovery or model accuracy.')


if __name__ == '__main__':
    main()
