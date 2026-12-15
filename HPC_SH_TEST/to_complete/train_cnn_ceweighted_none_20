#!/bin/bash
#SBATCH --account=dtce-ilesla
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --job-name=noc_cnn_ceweighted_none_20
#SBATCH --output=noc_cnn_ceweighted_none_20-%j.out

set -e

module purge
unset PYTHONPATH
unset PYTHONHOME
unset PLANKTON_DATA_DIR

module load Python/3.11.5-GCCcore-13.2.0

cd /data/dtce-ilesla/wolf7935/k/oxford_dct_imaging

source .venv311/bin/activate

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "Job started: $(date)"
echo "Running on: $(hostname)"

python3 -u scripts/train_cnn.py \
    --loss "weighted_ce" \
    --sampler "none" \
    --epochs 20 \
    --out-dir "outputs/arc_cnn_ceweighted_none_20"

echo "Job completed: $(date)   
