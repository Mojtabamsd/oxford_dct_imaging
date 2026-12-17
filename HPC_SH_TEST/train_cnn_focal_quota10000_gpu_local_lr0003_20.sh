#!/bin/bash
#SBATCH --account=dtce-ilesla
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --job-name=focal_quota10000_lr0003_20
#SBATCH --output=focal-quota10000-lr0003-20-%j.out

set -euo pipefail

# Set up Python environment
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

# Check GPU availability
nvidia-smi
python -c "import torch; assert torch.cuda.is_available()"

# Check available temporary storage
df -h "${TMPDIR:-/tmp}"
df -i "${TMPDIR:-/tmp}"
findmnt -T "${TMPDIR:-/tmp}"

AVAILABLE=$(df -Pk "${TMPDIR:-/tmp}" | awk 'NR==2 {print $4}')

if [ "$AVAILABLE" -lt 10485760 ]; then
    echo "ERROR: Insufficient temporary storage"
    exit 1
fi

# Create private local dataset directory
LOCAL_ROOT=$(mktemp -d "${TMPDIR:-/tmp}/plankton.XXXXXX")
readonly LOCAL_ROOT

export PLANKTON_DATA_DIR="$LOCAL_ROOT"

# Clean up temporary data when the job finishes
trap 'if [[ -n "$LOCAL_ROOT" && -d "$LOCAL_ROOT" ]]; then
    rm -rf -- "$LOCAL_ROOT"
fi' EXIT

mkdir -p "$LOCAL_ROOT/uvp6net/archives"

# Copy permanently saved dataset archives
echo "Copying archives: $(date)"

cp data/uvp6net_archives/UVP6Net_data.tar \
    data/uvp6net_archives/UVP6Net_imgs.tar \
    "$LOCAL_ROOT/uvp6net/archives/"

# Extract images onto fast local storage
echo "Extraction started: $(date)"

python -u scripts/download_uvp6net.py \
    --data-dir "$LOCAL_ROOT/uvp6net" \
    --keep-archives

echo "Extraction completed: $(date)"
echo "Dataset location: $PLANKTON_DATA_DIR"

# Verify dataset extraction
test -f "$LOCAL_ROOT/uvp6net/.imgs.extracted"
test -f "$LOCAL_ROOT/uvp6net/labels.csv"

# Make NOC test data accessible
if [ -d "$PWD/data/noc_uvp6_test" ]; then
    ln -s "$PWD/data/noc_uvp6_test" \
        "$LOCAL_ROOT/noc_uvp6_test"
fi

# Train CNN for 20 epochs
echo "Training started: $(date)"

python3 -u scripts/train_cnn.py \
    --loss focal \
    --sampler balanced-quota --samples-per-class 10000 \
    --epochs 20 \
    --lr 0.0003 \
    --batch-size 256 \
    --workers 4 \
    --seed 0 \
    --device cuda \
    --out-dir "outputs/htc_focal_quota10000_local_lr0003_20_${SLURM_JOB_ID}"

echo "Training completed: $(date)"
