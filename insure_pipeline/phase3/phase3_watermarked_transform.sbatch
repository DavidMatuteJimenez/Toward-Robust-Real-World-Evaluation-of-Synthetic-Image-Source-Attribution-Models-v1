#!/bin/bash
#SBATCH --job-name=tm_transform
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=tm_transform_%j.log

set -e

PROJECT_ROOT="${INSURE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT/phase3"

source ../phase2/.venv/bin/activate

python run_phase3.py \
  --input-dir ../data/phase3_watermarked/trustmark_q_v1/images \
  --run-name trustmark_q_crops_v1

python summarize_phase3.py ../data/phase3_robustness/trustmark_q_crops_v1

echo "WATERMARKED TRANSFORMATIONS COMPLETED"
