#!/bin/bash
#SBATCH --account=dtce-ilesla
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=focal_gpu_local
#SBATCH --output=focal-gpu-local-%j.out

set -e

module purge
unset PYTHONPATH
unset PYTHONHOME
unset PLANKTON_DATA_DIR

module load Python/3.11.5-GCCcore-13.2.0

cd /data/dtce-ilesla/wolf7935/k/oxford_dct_imaging

source .venv311/bin/activate

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4LOCAL_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/plankton.XXXXXX")
export PLANKTON_DATA_DIR="$LOCAL_ROOT"

readonly LOCAL_ROOT

trap 'if [[ -n "$LOCAL_ROOT" && -d "$LOCAL_ROOT" ]]; then
    rm -rf -- "$LOCAL_ROOT"
fi' EXIT

echo "Job started: $(date)"
echo "Running on: $(hostname)"

# Check GPU
nvidia-smi
python -c "import torch; assert torch.cuda.is_available()"

# Check local storage
df -h "${TMPDIR:-/tmp}"
findmnt -T "${TMPDIR:-/tmp}"

# Create private temporary dataset directory
export PLANKTON_DATA_DIR=$(mktemp -d "${TMPDIR:-/tmp}/plankton.XXXXXX")

trap 'rm -rf -- "$PLANKTON_DATA_DIR"' EXIT

mkdir -p "$PLANKTON_DATA_DIR/uvp6net/archives"

# Copy existing archives
echo "Copying archives: $(date)"

cp data/uvp6net_archives/*.tar \
    "$PLANKTON_DATA_DIR/uvp6net/archives/"

# Extract onto local storage
echo "Extraction started: $(date)"

python -u scripts/download_uvp6net.py \
    --data-dir "$PLANKTON_DATA_DIR/uvp6net" \
    --keep-archives

echo "Extraction completed: $(date)"
echo "Dataset location: $PLANKTON_DATA_DIR"

# Make NOC test data available
if [ -d "$PWD/data/noc_uvp6_test" ]; then
    ln -s "$PWD/data/noc_uvp6_test" \
        "$PLANKTON_DATA_DIR/noc_uvp6_test"
fi

# Train CNN
echo "Training started: $(date)"

python3 -u scripts/train_cnn.py \
    --loss focal \
    --sampler none \
    --epochs 1 \
    --lr 0.0001 \
    --batch-size 256 \
    --workers 4 \
    --seed 0 \
    --device cuda \
    --out-dir "outputs/htc_focal_local_benchmark_${SLURM_JOB_ID}"
echo "Training completed: $(date)"
