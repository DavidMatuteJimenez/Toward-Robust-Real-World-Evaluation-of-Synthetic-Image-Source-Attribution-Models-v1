import csv
from types import SimpleNamespace
import numpy as np
import timm
import torch
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
import evaluate_degraded_images as ev

base = ev.BASE_DEFAULT

_, originals = ev.load_manifest(
    base / 'degraded_test_images' / 'full_10_conditions'
)
splits = ev.load_split_info(base, originals)
classifiers = ev.load_classifiers(splits)

model = timm.create_model(
    ev.BACKBONE, pretrained=True,
    num_classes=0, global_pool=''
).cuda().eval()

from configs.base import Config
from utils.data.augmentations import get_transform
transform = get_transform(Config())[1]

clean_images = {
    p: str(base / 'test_images' / p) for p in originals
}

out_dir = base / 'degraded_evaluation' / 'clean_control'

ev.evaluate(
    'clean', clean_images, originals, splits,
    classifiers, out_dir,
    SimpleNamespace(batch_size=64, loader_workers=4),
    model, transform
)

with (out_dir / 'clean_metrics.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))

print('\nCLEAN CONTROL — FIVE-SPLIT AVERAGES')
for col in [
    'known_accuracy_percent',
    'unknown_auc_percent',
    'oscr_percent'
]:
    avg = np.mean([float(r[col]) for r in rows])
    print(f'{col}: {avg:.2f}%')

print('Results saved to:', out_dir)
