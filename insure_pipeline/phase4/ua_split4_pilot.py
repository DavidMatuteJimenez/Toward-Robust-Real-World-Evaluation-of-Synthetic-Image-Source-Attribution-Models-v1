#!/usr/bin/env python3
"""Phase IV exploratory inference: original GenImage pilot vs Phase 2/3 transforms.

Uses the teammate's saved Split 4 logistic classifier and the exact model,
intermediate block and *test* image preprocessing from their repository.
Does not train a classifier, change annotations, or overwrite source outputs.

IMPORTANT: The three original pilot images came from GenImage TRAIN directories.
These rows are an integration check, not an independent test-set accuracy claim.
"""
import csv
import hashlib
import json
import os
import platform
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import timm
import torch
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
PHASE2 = PROJECT / 'data/phase2_perturbations/pilot_10_conditions_fixed'
PHASE3 = PROJECT / 'data/phase3_robustness/pilot_crops_v1'
OUTDIR = PROJECT / 'phase4'
BACKBONE = 'vit_base_patch16_clip_224.laion2b'


def digest(path):
    hasher = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_manifest(folder):
    manifest = folder / 'manifest.csv'
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    with manifest.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def make_records():
    p2 = read_manifest(PHASE2)
    p3 = read_manifest(PHASE3)
    if len(p2) != 30 or len(p3) != 24:
        raise ValueError(f'Unexpected manifest sizes: Phase2={len(p2)}, Phase3={len(p3)}')

    originals = {}
    for row in p2:
        name = row['source_filename']
        label = row['generator']
        if name in originals and originals[name] != label:
            raise ValueError(f'Conflicting source labels: {name}')
        originals[name] = label
    if len(originals) != 3:
        raise ValueError(f'Expected 3 original source images; got {len(originals)}')

    records = []
    for name, label in sorted(originals.items()):
        records.append(dict(source_filename=name, generator=label,
                            stage='original', condition='clean',
                            file=PROJECT / 'data/original' / name))
    for stage, folder, rows in [('phase2', PHASE2, p2), ('phase3', PHASE3, p3)]:
        for row in rows:
            if originals.get(row['source_filename']) != row['generator']:
                raise ValueError(f'Generator/source mismatch in {stage}: {row}')
            records.append(dict(source_filename=row['source_filename'],
                                generator=row['generator'], stage=stage,
                                condition=row['condition'],
                                file=folder / row['output_file']))

    for row in records:
        if not row['file'].is_file():
            raise FileNotFoundError(row['file'])
    assert len(records) == 57
    return records


def required_path(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f'Set {name} to the appropriate existing path before running.')
    return Path(value).expanduser().resolve()


def main():
    UA = required_path('UA_REPO')
    CLASSIFIER = required_path('UA_CLASSIFIER')
    if not UA.is_dir():
        raise FileNotFoundError(UA)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    records = make_records()
    if not CLASSIFIER.is_file():
        raise FileNotFoundError(CLASSIFIER)
    sys.path.insert(0, str(UA))
    from configs.base import Config
    from utils.data.augmentations import get_transform

    bundle = joblib.load(CLASSIFIER)  # Load the saved classifier.
    if bundle['split'] != 'split4' or int(bundle['block']) != 3:
        raise ValueError('Classifier is not Split 4, block 3')
    labels = list(bundle['known_classes'])
    est = bundle['estimator']
    if int(est.n_features_in_) != 768:
        raise ValueError(f'Wrong feature dimension: {est.n_features_in_}')
    est_classes = np.asarray(est.classes_)
    if len(est_classes) != len(labels):
        raise ValueError('Estimator class count differs from known classes')
    names = [labels[int(k)] for k in est_classes]
    if not all(name in names for name in ('ADM', 'BigGAN', 'glide')):
        raise ValueError(f'Missing expected known generators: {names}')

    device = torch.device('cuda:0')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in the UniversalAttribution job environment')
    print('Loading original pretrained CLIP ViT-B/16 backbone...', flush=True)
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0, global_pool='')
    model = model.to(device).eval()
    _, preprocess = get_transform(Config())  # Apply the model's test preprocessing.

    features = []
    with torch.inference_mode():
        for i, row in enumerate(records, start=1):
            with Image.open(row['file']) as im:
                tensor = preprocess(im.convert('RGB')).unsqueeze(0).to(device)
            _, intermediate = model.forward_intermediates(
                tensor, return_prefix_tokens=True, indices=[3]
            )
            cls = intermediate[0][1].squeeze(1).detach().float().cpu().numpy()
            if cls.shape != (1, 768):
                raise ValueError(f'Unexpected block 3 CLS shape: {cls.shape}')
            features.append(cls[0])
            print(f'[{i:02d}/{len(records)}] {row["stage"]}: '
                  f'{row["generator"]} / {row["condition"]}', flush=True)

    probabilities = est.predict_proba(np.asarray(features, dtype=np.float32))
    if hasattr(probabilities, 'get'):  # cuML/CuPy estimator variant.
        probabilities = probabilities.get()
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(records), len(names)):
        raise ValueError(f'Unexpected probability matrix: {probabilities.shape}')

    output_rows = []
    for row, p in zip(records, probabilities):
        true_label = 'glide' if row['generator'].upper() == 'GLIDE' else row['generator']
        pred = names[int(np.argmax(p))]
        result = {
            'source_filename': row['source_filename'],
            'true_generator': true_label,
            'stage': row['stage'],
            'condition': row['condition'],
            'image_path': str(row['file']),
            'predicted_generator': pred,
            'correct': int(pred == true_label),
            'predicted_confidence': round(float(np.max(p)), 6),
            'true_class_probability': round(float(p[names.index(true_label)]), 6),
        }
        for label, value in zip(names, p):
            result[f'prob_{label}'] = round(float(value), 6)
        output_rows.append(result)

    pred_file = OUTDIR / 'ua_split4_pilot_predictions.csv'
    with pred_file.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    groups = defaultdict(list)
    for r in output_rows:
        groups[(r['stage'], r['condition'])].append(r)
    summary_rows = []
    for (stage, cond), subset in sorted(groups.items()):
        summary_rows.append({
            'stage': stage, 'condition': cond, 'n': len(subset),
            'correct_count': sum(r['correct'] for r in subset),
            'accuracy_percent': round(100 * sum(r['correct'] for r in subset) / len(subset), 2),
            'mean_true_class_probability': round(
                sum(r['true_class_probability'] for r in subset) / len(subset), 6),
        })
    summary_file = OUTDIR / 'ua_split4_pilot_summary.csv'
    with summary_file.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    meta = {
        'note': 'Exploratory integration pilot. Source images came from GenImage TRAIN; not held-out model accuracy.',
        'classifier': str(CLASSIFIER), 'classifier_sha256': digest(CLASSIFIER),
        'known_classes': names, 'backbone': BACKBONE, 'block': 3,
        'preprocessing': 'UniversalAttribution configs.base.Config / get_transform() TEST transform',
        'phase2_manifest_sha256': digest(PHASE2 / 'manifest.csv'),
        'phase3_manifest_sha256': digest(PHASE3 / 'manifest.csv'),
        'torch': torch.__version__, 'timm': timm.__version__,
        'python': platform.python_version(),
        'total_images': len(records),
    }
    (OUTDIR / 'ua_split4_pilot_metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'DONE: {len(records)} predictions', flush=True)
    print('PREDICTIONS:', pred_file, flush=True)
    print('SUMMARY:', summary_file, flush=True)
    print('NOTE: These pilot samples came from TRAIN directories, not held-out test data.', flush=True)


if __name__ == '__main__':
    main()
