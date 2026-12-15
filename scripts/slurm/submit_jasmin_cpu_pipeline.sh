#!/bin/bash
set -euo pipefail

# Run from the repository root (or export WORK_DIR and PYTHON_BIN before invoking)
WORK_DIR="${WORK_DIR:-$PWD}"
SLURM_DIR="${WORK_DIR}/scripts/slurm"
mkdir -p "${WORK_DIR}/logs"
cd "${WORK_DIR}"

if [ -f "${WORK_DIR}/outputs/cache/cache_meta.json" ]; then
    echo "Cache already exists; skipping precompute."
    J2=$(sbatch --parsable "${SLURM_DIR}/02_train_5fold_cpu.slurm")
else
    J1=$(sbatch --parsable "${SLURM_DIR}/01_precompute.slurm")
    echo "Submitted 01_precompute: ${J1}"
    J2=$(sbatch --parsable --dependency=afterok:${J1} "${SLURM_DIR}/02_train_5fold_cpu.slurm")
fi
echo "Submitted 02_train_5fold_cpu (array 0-4): ${J2}"

J3=$(sbatch --parsable --dependency=afterok:${J2} "${SLURM_DIR}/03_simulate_sharded_cpu.slurm")
echo "Submitted 03_simulate_sharded_cpu (array 0-9): ${J3}"

J4=$(sbatch --parsable --dependency=afterok:${J3} "${SLURM_DIR}/04_post_calibrate.slurm")
echo "Submitted 04_post_calibrate: ${J4}"
