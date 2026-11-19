#!/bin/bash
#SBATCH --job-name=trustmark_retry
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=trustmark_retry_%j.log

set -e

PROJECT_ROOT="${INSURE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT/phase3"

echo "Creating TrustMark environment without ensurepip..."
python3 -m venv --without-pip --clear .venv_tm

echo "Installing pip using the working Phase 2 environment..."
../phase2/.venv/bin/python -m pip --python .venv_tm install --upgrade pip

echo "Installing TrustMark..."
../phase2/.venv/bin/python -m pip --python .venv_tm install trustmark==0.9.2 PyYAML Pillow

echo "Checking TrustMark..."
source .venv_tm/bin/activate
python -c 'from trustmark import TrustMark; import yaml; print("TrustMark environment ready")'

echo "TRUSTMARK SETUP COMPLETED"
