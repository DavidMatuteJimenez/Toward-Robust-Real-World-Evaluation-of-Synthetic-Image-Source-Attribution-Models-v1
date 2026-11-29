#!/usr/bin/env python3
"""Evaluate the 10 degradation conditions on all five existing Universal Attribution splits.

One CLIP forward pass extracts selected blocks 3,6,7,8. Reuses stored
split-specific logistic-regression estimators; never retrains or modifies images.

Inputs (defaults):
  BASE/degraded_test_images/full_10_conditions/manifest_shard_*_of_*.csv
  BASE/clean_results/splitN/BACKBONE/splitN_blockB_predictions.npz
  BASE/classifiers/splitN_blockB.joblib
Outputs (defaults):
  BASE/degraded_evaluation/full_10_conditions/{condition}_metrics.csv
  BASE/degraded_evaluation/full_10_conditions/metrics_all_splits.csv
  BASE/degraded_evaluation/full_10_conditions/metrics_mean_by_condition.csv
"""
import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(env, "1")

import numpy as np

BASE_DEFAULT = Path('/network/rit/dgx/dgx_facets_lab/David/GenImage_Robustness/Generator_Robustness')
BACKBONE = 'vit_base_patch16_clip_224.laion2b'
SPLIT_BLOCK = {1: 8, 2: 7, 3: 6, 4: 3, 5: 3}
CONDITIONS = (
    'jpeg_q90', 'jpeg_q70', 'jpeg_q50',
    'resize_075', 'resize_050', 'resize_025',
    'sharpen_15', 'sharpen_25', 'screenshot_mobile',
    'chain_resize050_jpeg70_jpeg70',
)
HEADER = [
    'condition', 'split', 'block', 'known_images', 'unknown_images',
    'known_accuracy_percent', 'unknown_auc_percent', 'oscr_percent',
]
PREFIX = 'dataset/GenImage/'


def as_relative(path):
    s = str(path).replace('\\', '/').removeprefix('./')
    if not s.startswith(PREFIX):
        raise ValueError(f'Unexpected clean NPZ image path: {path}')
    return s[len(PREFIX):]


def load_manifest(run_dir):
    files = sorted(run_dir.glob('manifest_shard_*_of_*.csv'))
    if not files:
        raise FileNotFoundError(f'No manifest shards in {run_dir}')
    data = {condition: {} for condition in CONDITIONS}
    counts = Counter()
    for f in files:
        with f.open(newline='', encoding='utf-8') as handle:
            for row in csv.DictReader(handle):
                cond = row['condition']
                if cond not in data:
                    raise ValueError(f'Unexpected condition {cond} in {f.name}')
                original = row['original_relative_path']
                transformed = row['output_full_path']
                if original in data[cond]:
                    raise ValueError(f'Duplicate original/condition: {original} {cond}')
                data[cond][original] = transformed
                counts[cond] += 1
    if any(counts[c] != 27000 for c in CONDITIONS):
        raise ValueError(f'Expected 27,000 per condition; got {dict(counts)}')
    originals = set(data[CONDITIONS[0]])
    if len(originals) != 27000 or any(set(data[c]) != originals for c in CONDITIONS):
        raise ValueError('Inconsistent original image set between conditions')
    print(f'Loaded {len(files)} manifest shards; {sum(counts.values()):,} generated image records', flush=True)
    return data, sorted(originals)


def load_split_info(base, originals):
    saved = {}
    inventory = set(originals)
    for split, block in SPLIT_BLOCK.items():
        npz = base / 'clean_results' / f'split{split}' / BACKBONE / f'split{split}_block{block}_predictions.npz'
        classifier_path = base / 'classifiers' / f'split{split}_block{block}.joblib'
        if not npz.is_file():
            raise FileNotFoundError(f'Clean split predictions not found: {npz}')
        if not classifier_path.is_file():
            raise FileNotFoundError(f'Pretrained classifier not found (no retraining): {classifier_path}')
        with np.load(npz, allow_pickle=False) as src:
            known = [as_relative(x) for x in src['known_image_paths'].astype(str)]
            unknown = [as_relative(x) for x in src['unknown_image_paths'].astype(str)]
            known_labels = src['known_labels'].astype(np.int64)
            known_names = src['known_class_names'].astype(str).tolist()
            unknown_names = src['unknown_class_names'].astype(str).tolist()
        if len(known) != 15000 or len(unknown) != 12000:
            raise ValueError(f'Unexpected split{split} count: {len(known)} known / {len(unknown)} unknown')
        if len(set(known + unknown)) != 27000 or set(known + unknown) != inventory:
            raise ValueError(f'Split{split} does not match the 27,000 degraded images')
        if len(known_names) != 5 or not np.isin(known_labels, np.arange(5)).all():
            raise ValueError(f'Unexpected split{split} known labels')
        saved[split] = {
            'block': block, 'classifier_path': classifier_path,
            'known': known, 'unknown': unknown, 'known_labels': known_labels,
            'known_names': known_names, 'unknown_names': unknown_names,
        }
    print('All five splits and five saved classifiers found; dataset membership matches.', flush=True)
    return saved


def fast_oscr(known_scores, unknown_scores, known_labels):
    """Equivalent to the project's compute_oscr without O(N^2) suffix summation."""
    correct = (known_scores.argmax(axis=1) == known_labels).astype(np.int64)
    kc = known_scores.max(axis=1)
    uc = unknown_scores.max(axis=1)
    num_k, num_u = len(kc), len(uc)
    conf = np.concatenate((kc, uc))
    good = np.concatenate((correct, np.zeros(num_u, np.int64)))
    unknown = np.concatenate((np.zeros(num_k, np.int64), np.ones(num_u, np.int64)))
    ix = np.argsort(conf)
    good, unknown = good[ix], unknown[ix]
    n = len(conf)
    suffix_good = np.concatenate((np.cumsum(good[::-1])[::-1], [0]))
    suffix_unknown = np.concatenate((np.cumsum(unknown[::-1])[::-1], [0]))
    ccr = np.zeros(n + 2, dtype=float)
    fpr = np.zeros(n + 2, dtype=float)
    ccr[:n-1] = suffix_good[1:n] / num_k
    fpr[:n-1] = suffix_unknown[:n-1] / num_u
    ccr[-1] = 1.0
    fpr[-1] = 1.0
    # Match original sorted(zip(FPR, CCR), reverse=True) exactly, including ties.
    order = np.lexsort((-ccr, -fpr))
    a, b = fpr[order], ccr[order]
    return float(np.sum((a[:-1] - a[1:]) * (b[:-1] + b[1:]) / 2.0)) * 100


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    with temp.open('w', newline='', encoding='utf-8') as out:
        w = csv.DictWriter(out, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    os.replace(temp, path)


def calculate_metrics(condition, preds, split_info, index):
    rows = []
    for split, info in split_info.items():
        scores = preds[split]
        known = scores[np.asarray([index[p] for p in info['known']], dtype=np.int64)]
        unknown = scores[np.asarray([index[p] for p in info['unknown']], dtype=np.int64)]
        labels = info['known_labels']
        acc = (known.argmax(axis=1) == labels).mean() * 100
        # Match the research code's metric_ood: equal-confidence ties
        # count as failures, unlike sklearn's tie-aware 0.5 credit.
        known_conf = known.max(axis=1)
        unknown_sorted = np.sort(unknown.max(axis=1))
        auc = (np.searchsorted(unknown_sorted, known_conf, side='left').sum()
               / (len(known) * len(unknown)) * 100.0)
        oscr = fast_oscr(known, unknown, labels)
        rows.append({
            'condition': condition, 'split': split, 'block': info['block'],
            'known_images': len(known), 'unknown_images': len(unknown),
            'known_accuracy_percent': round(float(acc), 4),
            'unknown_auc_percent': round(float(auc), 4),
            'oscr_percent': round(float(oscr), 4),
        })
    return rows


def to_numpy(value):
    """Handle sklearn NumPy and cuML/CuPy classifier outputs."""
    if hasattr(value, 'get'):
        return np.asarray(value.get())
    if hasattr(value, 'to_numpy'):
        return np.asarray(value.to_numpy())
    return np.asarray(value)


def load_classifiers(split_info):
    import joblib
    estimators = {}
    for split, info in split_info.items():
        payload = joblib.load(info['classifier_path'])
        if not isinstance(payload, dict) or 'estimator' not in payload:
            raise ValueError(f'Unexpected saved classifier format: {info["classifier_path"]}')
        if payload.get('split') != f'split{split}' or int(payload.get('block', -1)) != info['block']:
            raise ValueError(f'Wrong split/block in {info["classifier_path"]}')
        expected = [str(x) for x in info['known_names']]
        actual = [str(x) for x in payload.get('known_classes', [])]
        if expected != actual:
            raise ValueError(f'Classifier class names do not match clean predictions for split {split}')
        estimator = payload['estimator']
        if not np.array_equal(to_numpy(estimator.classes_), np.arange(5)):
            raise ValueError(f'Class order differs from NPZ for split {split}')
        estimators[split] = estimator
    return estimators


def evaluate(condition, manifest, originals, split_info, estimators, output_dir, opt, model, transform):
    from PIL import Image, ImageFile
    import torch
    from torch.utils.data import DataLoader, Dataset
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    index = {rel: idx for idx, rel in enumerate(originals)}

    class Images(Dataset):
        def __len__(self):
            return len(originals)
        def __getitem__(self, i):
            p = manifest[originals[i]]
            with Image.open(p) as img:
                pixels = transform(img.convert('RGB'))
            return pixels, i

    loader = DataLoader(Images(), batch_size=opt.batch_size, shuffle=False,
                        num_workers=opt.loader_workers, pin_memory=True)
    prediction = {s: np.empty((27000, 5), dtype=np.float64) for s in SPLIT_BLOCK}
    all_blocks = sorted(set(SPLIT_BLOCK.values()))
    seen = np.zeros(27000, dtype=bool)
    model.eval()
    for images, indices in loader:
        batch = images.to('cuda:0', non_blocking=True)
        with torch.inference_mode():
            _, intermediate = model.forward_intermediates(
                batch, return_prefix_tokens=True, indices=all_blocks
            )
        block_feats = {}
        for block, (_, cls) in zip(all_blocks, intermediate):
            block_feats[block] = cls.squeeze(1).detach().float().cpu().numpy().astype(np.float64)
        ix = indices.numpy()
        for split, info in split_info.items():
            prediction[split][ix] = to_numpy(estimators[split].predict_proba(block_feats[info['block']]))
        seen[ix] = True
    if not seen.all():
        raise RuntimeError(f'Missing scores for {(~seen).sum()} images in {condition}')
    result_rows = calculate_metrics(condition, prediction, split_info, index)
    write_csv(output_dir / f'{condition}_metrics.csv', result_rows)
    print(f'{condition} complete: ' + '; '.join(
        f'split{r["split"]} acc={r["known_accuracy_percent"]:.2f} '
        f'AUC={r["unknown_auc_percent"]:.2f} OSCR={r["oscr_percent"]:.2f}'
        for r in result_rows), flush=True)


def summarize(output_dir):
    rows = []
    for c in CONDITIONS:
        f = output_dir / f'{c}_metrics.csv'
        if not f.exists():
            continue
        with f.open(newline='', encoding='utf-8') as h:
            rows.extend(csv.DictReader(h))
    if not rows:
        return
    if len(rows) == 5 * len(CONDITIONS):
        write_csv(output_dir / 'metrics_all_splits.csv', rows)
        avg = []
        for cond in CONDITIONS:
            group = [r for r in rows if r['condition'] == cond]
            avg.append({
                'condition': cond, 'split': 'mean', 'block': '',
                'known_images': 15000, 'unknown_images': 12000,
                'known_accuracy_percent': round(float(np.mean([float(r['known_accuracy_percent']) for r in group])), 4),
                'unknown_auc_percent': round(float(np.mean([float(r['unknown_auc_percent']) for r in group])), 4),
                'oscr_percent': round(float(np.mean([float(r['oscr_percent']) for r in group])), 4),
            })
        write_csv(output_dir / 'metrics_mean_by_condition.csv', avg)
        print(f'ALL COMPLETE: {output_dir / "metrics_mean_by_condition.csv"}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, default=BASE_DEFAULT)
    p.add_argument('--run-name', default='full_10_conditions')
    p.add_argument('--worker-index', type=int, default=0)
    p.add_argument('--worker-count', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--loader-workers', type=int, default=4)
    p.add_argument('--preflight', action='store_true')
    a = p.parse_args()
    if not (0 <= a.worker_index < a.worker_count <= 10):
        p.error('Invalid worker-index/worker-count')
    manifest, originals = load_manifest(a.base / 'degraded_test_images' / a.run_name)
    split_info = load_split_info(a.base, originals)
    if a.preflight:
        print('PREFLIGHT OK; no GPU processing started.', flush=True)
        return

    import timm
    import torch
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU unavailable; submit through SLURM with GPUs')
    print('CUDA:', torch.cuda.get_device_name(0), flush=True)
    est = load_classifiers(split_info)
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0, global_pool='').cuda().eval()
    from configs.base import Config
    from utils.data.augmentations import get_transform
    transform = get_transform(Config())[1]
    output_dir = a.base / 'degraded_evaluation' / a.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    work = CONDITIONS[a.worker_index::a.worker_count]
    print(f'Worker {a.worker_index}/{a.worker_count} evaluating: {work}', flush=True)
    for cond in work:
        if (output_dir / f'{cond}_metrics.csv').is_file():
            print('Already evaluated; skipping', cond, flush=True)
            continue
        evaluate(cond, manifest[cond], originals, split_info, est, output_dir, a, model, transform)
    summarize(output_dir)


if __name__ == '__main__':
    main()
