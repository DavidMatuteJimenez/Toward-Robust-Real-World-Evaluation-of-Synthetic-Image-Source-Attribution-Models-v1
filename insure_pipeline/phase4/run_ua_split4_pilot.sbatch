#!/bin/bash
#SBATCH --job-name=ua_pilot4
#SBATCH --partition=dgx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=phase4/ua_split4_%j.log

set -euo pipefail
: "${UA_REPO:?Set UA_REPO to your UniversalAttribution checkout path}"
: "${UA_CLASSIFIER:?Set UA_CLASSIFIER to the saved Split 4 classifier path}"
PROJECT_ROOT="${INSURE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "$UA_REPO/env.sh"
cd "$PROJECT_ROOT"
python3 -u phase4/ua_split4_pilot.py
