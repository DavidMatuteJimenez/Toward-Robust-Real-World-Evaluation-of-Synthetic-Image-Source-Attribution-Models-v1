import json
import re
from pathlib import Path
from statistics import mean, stdev

ROOT = Path("output/per-block-C")
BACKBONE = "vit_base_patch16_clip_224.laion2b"

def get_log(split, block):
    if split == 1:
        if block == 2:
            return Path("block2_131053.err")
        return Path(f"perblock4_130801_{block // 3}.err")

    if block <= 1:
        job = 131131 if block == 0 else 131137
        task = (block * 4) + (split - 2)
        return Path(f"remaining_{job}_{task}.err")

    task = (split - 2) if block <= 6 else (split + 2)
    return Path(f"finish_131350_{task}.err")

def get_test_results(split, block):
    log_path = get_log(split, block)
    text = log_path.read_text()
    pattern = rf"Block {block} results: \{{'AUC': np\.float64\(([\d.eE+-]+)\), 'OSCR': ([\d.eE+-]+), 'accuracy': ([\d.eE+-]+)"
    matches = re.findall(pattern, text)

    if not matches:
        raise ValueError(f"Missing test results: Split {split}, Block {block}, {log_path}")

    auc, oscr, accuracy = map(float, matches[-1])
    return accuracy, auc, oscr

results = []

for split in range(1, 6):
    candidates = []

    for block in range(12):
        if split == 1:
            if block == 2:
                directory = Path("output/block2-only")
            else:
                directory = ROOT / f"task{block // 3}"
        else:
            directory = ROOT / f"split{split}" / f"block{block}"

        files = list(directory.rglob(f"GenImage_split{split}.json"))

        if len(files) != 1:
            raise ValueError(f"Expected one JSON for Split {split}, Block {block}: {files}")

        with open(files[0]) as f:
            data = json.loads(f.readline())

        if len(data) != 45:
            raise ValueError(f"Expected 45 C values, found {len(data)}: {files[0]}")

        best_c, best_stats = max(
            data.items(),
            key=lambda item: item[1]["AUC"]
        )

        candidates.append((best_stats["AUC"], block, float(best_c)))

    # Choose block using VALIDATION AUC.
    val_auc, best_block, best_c = max(candidates)

    # Report existing final evaluation results.
    accuracy, test_auc, oscr = get_test_results(split, best_block)

    results.append((split, best_block, best_c, val_auc, accuracy, test_auc, oscr))

print("\nRUN 3 — VALIDATION-SELECTED RESULTS\n")
print(f"{'Split':<7}{'Block':<7}{'C':<13}{'Val AUC':<11}{'Accuracy':<11}{'Test AUC':<11}{'OSCR':<11}")
print("-" * 71)

for split, block, c, val_auc, accuracy, test_auc, oscr in results:
    print(f"{split:<7}{block:<7}{c:<13.5g}{val_auc:<11.2f}{accuracy:<11.2f}{test_auc:<11.2f}{oscr:<11.2f}")

print("-" * 71)
print(f"{'MEAN':<31}"
      f"{mean(r[4] for r in results):<11.2f}"
      f"{mean(r[5] for r in results):<11.2f}"
      f"{mean(r[6] for r in results):<11.2f}")

print(f"{'STD DEV':<31}"
      f"{stdev(r[4] for r in results):<11.2f}"
      f"{stdev(r[5] for r in results):<11.2f}"
      f"{stdev(r[6] for r in results):<11.2f}")
