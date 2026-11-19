#!/bin/bash
#SBATCH --job-name=trustmark_setup
#SBATCH --partition=dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=trustmark_setup_%j.log

set -e

PROJECT_ROOT="${INSURE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_ROOT/phase3"

python3 -m venv .venv_tm
source .venv_tm/bin/activate

python -m pip install --upgrade pip
python -m pip install trustmark==0.9.2 PyYAML Pillow

python -c 'from trustmark import TrustMark; import yaml; print("TrustMark environment ready")'

echo "TRUSTMARK SETUP COMPLETED"
