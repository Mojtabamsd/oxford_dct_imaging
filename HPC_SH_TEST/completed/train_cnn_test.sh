#!/bin/bash
#SBATCH --account=dtce-ilesla
#SBATCH --partition=medium
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --job-name=cnn_test
#SBATCH --output=cnn-test-%j.out

set -e

module purge
unset PYTHONPATH
unset PYTHONHOME
module load Python/3.11.5-GCCcore-13.2.0

cd /data/dtce-ilesla/wolf7935/k/oxford_dct_imaging

source .venv311/bin/activate

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "Job started: $(date)"
echo "Running on: $(hostname)"

# Create fast local storage
export PLANKTON_DATA_DIR=$(mktemp -d "${TMPDIR:-/tmp}/plankton.XXXXXX")

mkdir -p "$PLANKTON_DATA_DIR/uvp6net/archives"

# Copy saved archives
cp data/uvp6net_archives/*.tar \
    "$PLANKTON_DATA_DIR/uvp6net/archives/"

# Extract images
python -u scripts/download_uvp6net.py \
    --data-dir "$PLANKTON_DATA_DIR/uvp6net" \
    --keep-archives

echo "Extraction completed: $(date)"
echo "Dataset location: $PLANKTON_DATA_DIR"

# Link NOC test dataset if available
if [ -d "$PWD/data/noc_uvp6_test" ]; then
    ln -s "$PWD/data/noc_uvp6_test" \
        "$PLANKTON_DATA_DIR/noc_uvp6_test"
fi

# Train CNN
python -u scripts/train_cnn.py \
    --epochs 1 \
    --loss ce \
    --sampler none \
    --device cpu \
    --workers 4 \
    --out-dir "outputs/cnn_baseline_${SLURM_JOB_ID}"

echo "Training completed: $(date)"
