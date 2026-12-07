#!/bin/bash -l
#SBATCH --job-name=gpu-build
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --no-requeue
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

# Builds the GPU program on the GPU worker (it has nvcc). Uses the library sources
# already downloaded into build-512, so the job needs no network access.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
DEPS="$PWD/build-512/_deps"
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DALGEBRA_ASSIGNMENT_SIZE=512 \
    -DFETCHCONTENT_SOURCE_DIR_ALGEBRA_FINITE_FIELDS="$DEPS/algebra_finite_fields-src" \
    -DFETCHCONTENT_SOURCE_DIR_ALGEBRA_MATRICES="$DEPS/algebra_matrices-src" \
    -DFETCHCONTENT_SOURCE_DIR_ALGEBRA_CORE="$DEPS/algebra_core-src" \
    -DFETCHCONTENT_SOURCE_DIR_ALGEBRA_GROUPS="$DEPS/algebra_groups-src" \
    -DFETCHCONTENT_SOURCE_DIR_ALGEBRA_RINGS="$DEPS/algebra_rings-src" \
    -DFETCHCONTENT_SOURCE_DIR_ALGEBRA_POLYNOMIALS="$DEPS/algebra_polynomials-src"
cmake --build build-gpu --target gpu_determinant --parallel "${SLURM_CPUS_ON_NODE:-2}"
ls -la build-gpu/src/gpu_determinant
