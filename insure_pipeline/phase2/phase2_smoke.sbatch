#!/bin/bash
#SBATCH --job-name=genimage_phase2
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=phase2_smoke_%j.log

set -e

PROJECT_ROOT="${INSURE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT/phase2"

source .venv/bin/activate

echo "Checking Python libraries..."
python -c 'import augly.image, PIL, yaml; print("Libraries loaded successfully")'

echo "Running GenImage JPEG 90 test..."
python run_phase2.py --only jpeg_q90 --run-name smoke_jpeg90

echo "TEST COMPLETED SUCCESSFULLY"
