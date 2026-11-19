#!/bin/bash
#SBATCH --job-name=inspect_split4
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=phase4/inspect_split4_%j.log

set -e

: "${UA_REPO:?Set UA_REPO to your UniversalAttribution checkout path}"
: "${UA_CLASSIFIER:?Set UA_CLASSIFIER to the saved Split 4 classifier path}"
source "$UA_REPO/env.sh"

python3 - <<'PY'
import joblib
import os

path = os.environ["UA_CLASSIFIER"]

model = joblib.load(path)

print("===== CLASSIFIER INFORMATION =====")
print("Saved keys:", list(model.keys()))
print("Split:", model["split"])
print("Block:", model["block"])
print("C:", model["C"])
print("Known classes:", model["known_classes"])

estimator = model["estimator"]

print("Estimator type:", type(estimator).__name__)
print("Class labels:", estimator.classes_)
print("Feature dimensions:", estimator.n_features_in_)

print("SPLIT 4 CLASSIFIER LOADED SUCCESSFULLY")
PY
