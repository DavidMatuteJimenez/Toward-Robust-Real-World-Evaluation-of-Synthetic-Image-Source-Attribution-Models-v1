#!/bin/bash
#SBATCH --job-name=insure_tm_decode
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=tm_decode_%j.log
set -e
PROJECT_ROOT="${INSURE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT/phase3"
source .venv_tm/bin/activate
python trustmark_pilot.py decode \
  --watermark-dir ../data/phase3_watermarked/trustmark_q_v1 \
  --transformed-dir ../data/phase3_robustness/trustmark_q_crops_v1
python plot_waves_inspired.py ../data/phase3_robustness/trustmark_q_crops_v1/watermark_trials.csv
