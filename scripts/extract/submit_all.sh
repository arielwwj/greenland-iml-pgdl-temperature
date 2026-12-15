#!/bin/bash
# Submit every variable except lswd. Each sbatch is independent:
# one failed submission does not stop the others, and array tasks do not
# depend on each other. lswd is handed to a job that waits 2 hours, then
# counts files and submits it on its own.
set -u

GRLS="${GRLS_DATA_DIR:-/path/to/forcing_archives}"
BASE="${GRLS}/3part"
RACMO="${GRLS}/RACMO2_ADD"
CODE_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "${BASE}/output_lswt575/logs"

fail=0

submit() {
    local slurm="$1"
    local folder="$2"
    local pattern="$3"
    local n
    shopt -s nullglob
    local files=("${folder}"/${pattern})
    shopt -u nullglob
    n=${#files[@]}
    if [ "$n" -eq 0 ]; then
        echo "没有匹配文件，跳过: ${folder}/${pattern}"
        return 0
    fi
    echo "提交 ${slurm}: ${n} 个文件 (${folder}/${pattern})"
    if sbatch --array="1-${n}" "${CODE_DIR}/${slurm}"; then
        return 0
    fi
    echo "提交失败: ${slurm}"
    fail=$((fail + 1))
    return 0
}

submit batch_10u.slurm "${GRLS}/10u" "*.nc"
submit batch_10u_add.slurm "${RACMO}" "u10m*.nc"
submit batch_10v.slurm "${GRLS}/10v" "*.nc"
submit batch_10v_add.slurm "${RACMO}" "v10m*.nc"
submit batch_evap.slurm "${GRLS}/evap" "*.nc"
submit batch_evap_add.slurm "${RACMO}" "evap*.nc"
submit batch_prec.slurm "${GRLS}/prec" "*.nc"
submit batch_prec_add.slurm "${RACMO}" "prec*.nc"
submit batch_psurf.slurm "${GRLS}/psurf" "*.nc"
submit batch_psurf_add.slurm "${RACMO}" "psurf*.nc"
submit batch_q2m.slurm "${GRLS}/q2m" "*.nc"
submit batch_q2m_add.slurm "${RACMO}" "q2m*.nc"
submit batch_runoff.slurm "${GRLS}/runoff" "*.nc"
submit batch_runoff_add.slurm "${RACMO}" "runoff*.nc"
submit batch_snowmelt.slurm "${GRLS}/snowmelt-daily-5.5" "*.nc"
submit batch_snowmelt_add.slurm "${RACMO}" "snowmelt*.nc"
submit batch_swsd.slurm "${GRLS}/swsd" "*.nc"
submit batch_swsd_add.slurm "${RACMO}" "swsd.*.nc"
submit batch_t2m.slurm "${GRLS}/t2m" "*.nc"
submit batch_t2m_add.slurm "${RACMO}" "t2m*.nc"
submit batch_icevelocity.slurm "${GRLS}/Ice_velocity" "ITS_LIVE_velocity_120m_RGI05A_0000_v02.nc"

echo "提交 lswd 延迟任务（2 小时后才统计文件并单独提交）"
if sbatch "${CODE_DIR}/batch_submit_lswd.slurm"; then
    echo "lswd 等待任务已提交"
else
    echo "lswd 等待任务提交失败。传输完成后可在登录节点执行: bash ${CODE_DIR}/submit_lswd.sh"
    fail=$((fail + 1))
fi

echo "提交失败数: ${fail}"
exit 0
