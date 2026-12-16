#!/bin/bash
#SBATCH --account=dtce-ilesla
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --job-name=focal_lr0001
#SBATCH --output=focal_lr0001-%j.out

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
    --loss focal \
    --sampler none \
    --epochs 10 \
    --lr 0.0001 \
    --batch-size 256 \
    --seed 0 \
    --device cpu \
    --out-dir "outputs/arc_cnn_focal_lr0001_10"

echo "Job completed: $(date)"
