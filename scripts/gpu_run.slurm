#!/bin/bash -l
#SBATCH --job-name=gpu-det
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Usage: sbatch scripts/gpu_run.slurm 512 1024 2048
# Runs every size with both GPU arithmetic modes. Sizes up to 512 also run the
# CPU reference on one core of the same node and compare every result.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
BIN=build-gpu/src/gpu_determinant
nvidia-smi --query-gpu=name,memory.total --format=csv || true
for n in "$@"; do
    for mode in tables logs; do
        echo "=== n=$n mode=$mode ==="
        if [ "$n" -le 512 ]; then
            "$BIN" "$n" "$mode" --cpu || echo "exit status $?"
        else
            "$BIN" "$n" "$mode" || echo "exit status $?"
        fi
    done
done
