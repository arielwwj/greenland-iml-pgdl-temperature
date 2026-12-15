#!/bin/bash
#SBATCH --job-name=wp3_cal
#SBATCH --account=exfresh
#SBATCH --partition=standard
#SBATCH --qos=high
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/04_cal_%j.out
#SBATCH --error=logs/04_cal_%j.err

set -euo pipefail
WORK_DIR="${WORK_DIR:-$PWD}"
mkdir -p "${WORK_DIR}/logs"
cd "${WORK_DIR}"

PY="${PYTHON_BIN:-python}"

"${PY}" -u src/post_calibration.py \
  --config config/default_n4_yearfold.json \
  --out-dir "${WORK_DIR}/outputs"

"${PY}" -u src/validate_hobo_and_plot.py \
  --out-dir "${WORK_DIR}/outputs" \
  --skip-hobo
