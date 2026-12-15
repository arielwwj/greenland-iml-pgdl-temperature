#!/bin/bash
#SBATCH --job-name=wp3_sim
#SBATCH --account=exfresh
#SBATCH --partition=standard
#SBATCH --qos=high
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --output=logs/03_sim_%A_%a.out
#SBATCH --error=logs/03_sim_%A_%a.err

set -euo pipefail
WORK_DIR="${WORK_DIR:-$PWD}"
mkdir -p "${WORK_DIR}/logs"
cd "${WORK_DIR}"

PY="${PYTHON_BIN:-python}"

"${PY}" -u src/simulate_ensemble.py \
  --config config/default_n4_yearfold.json \
  --out-dir "${WORK_DIR}/outputs" \
  --shard-idx "${SLURM_ARRAY_TASK_ID}" \
  --num-shards 10 \
  --threads 8
