#!/bin/bash
#SBATCH --account=dtce-ilesla
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --job-name=focal_gpu_lr0001
#SBATCH --output=focal-gpu-%j.out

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

nvidia-smi

python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'"

python3 -u scripts/train_cnn.py \
    --loss focal \
    --sampler none \
    --epochs 10 \
    --lr 0.0001 \
    --batch-size 256 \
    --workers 4 \
    --seed 0 \
    --device cuda \
    --out-dir "outputs/htc_cnn_focal_lr0001_10_${SLURM_JOB_ID}"

echo "Job completed: $(date)"
