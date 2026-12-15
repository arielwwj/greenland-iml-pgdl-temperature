#!/bin/bash
#SBATCH --job-name=wp3_pre
#SBATCH --account=exfresh
#SBATCH --partition=standard
#SBATCH --qos=high
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/01_pre_%j.out
#SBATCH --error=logs/01_pre_%j.err

set -euo pipefail
WORK_DIR="${WORK_DIR:-$PWD}"
mkdir -p "${WORK_DIR}/logs"
cd "${WORK_DIR}"

PY="${PYTHON_BIN:-python}"

"${PY}" -u src/train_cv.py \
  --config config/default_n4_yearfold.json \
  --input-dir "${WORK_DIR}/inputs" \
  --out-dir "${WORK_DIR}/outputs" \
  --precompute --workers 16
