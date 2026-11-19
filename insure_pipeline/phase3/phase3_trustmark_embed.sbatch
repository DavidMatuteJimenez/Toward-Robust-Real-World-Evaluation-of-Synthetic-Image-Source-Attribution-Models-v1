#!/bin/bash
#SBATCH --job-name=insure_tm_embed
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=tm_embed_%j.log
set -e
PROJECT_ROOT="${INSURE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT/phase3"
source .venv_tm/bin/activate
python trustmark_pilot.py embed --run-name trustmark_q_v1
