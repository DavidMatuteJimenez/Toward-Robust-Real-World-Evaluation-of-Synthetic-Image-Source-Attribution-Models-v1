#!/bin/bash
#SBATCH --job-name=genimage_p2retry
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=phase2_retry_%j.log

set -e

PROJECT_ROOT="${INSURE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT/phase2"
source .venv/bin/activate

python run_phase2.py --run-name pilot_10_conditions_fixed

echo "FULL PHASE 2 RUN COMPLETED"
