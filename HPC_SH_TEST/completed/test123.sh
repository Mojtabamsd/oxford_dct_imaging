#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=test123

set -e

cd /data/dtce-ilesla/wolf7935/k/oxford_dct_imaging

unset PYTHONPATH
unset PYTHONHOME

source .venv311/bin/activate

echo "Running on: $(hostname)"
echo "Python: $(which python)"
python --version

python scripts/train_features.py
