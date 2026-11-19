#!/bin/bash
#SBATCH --job-name=genimage_p2all
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=phase2_full_%j.log

set -e

PROJECT_ROOT="${INSURE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT/phase2"

source .venv/bin/activate

echo "Running all 10 Phase 2 conditions..."
python run_phase2.py --run-name pilot_10_conditions

echo "FULL PHASE 2 RUN COMPLETED"
