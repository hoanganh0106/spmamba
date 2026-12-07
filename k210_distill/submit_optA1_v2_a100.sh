#!/bin/bash
# Tạo thư mục chạy độc lập cho duy nhất Phương án A1 v2 (`k210-optA1-rsan-v2-<TAG>`) và nộp SLURM.
# Tuyệt đối KHÔNG đụng tới các job đang chạy (ví dụ 18094 A2, 18095 A3) và KHÔNG ghi đè thư mục cũ.
set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/cm/shared/apps/slurm/21.08.8/bin:${PATH:-}"
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm-hust/slurm.conf

SRC_RAW="${1:?Usage: bash submit_optA1_v2_a100.sh <optA_code_bundle.tar.gz> [date_tag]}"
if [ ! -f "$SRC_RAW" ]; then
    echo "ERROR: Archive not found: $SRC_RAW" >&2
    exit 1
fi
SRC_ARCHIVE="$(realpath "$SRC_RAW")"
TAG="${2:-$(date +%Y%m%d-%H%M)}"
RUNS_ROOT="/home/user05/my_project/runs"
mkdir -p "$RUNS_ROOT"

DIR_A1_V2="${RUNS_ROOT}/k210-optA1-rsan-v2-${TAG}"
if [ -e "$DIR_A1_V2" ]; then
    echo "ERROR: Run directory already exists (refusing to overwrite per AGENTS.md): $DIR_A1_V2" >&2
    exit 2
fi

echo "=== Current SLURM queue for user05 (existing jobs untouched) ==="
squeue -u user05 -o "%.10i %.9P %.20j %.8u %.8T %.10M %.6D %R" || true

mkdir -p "$DIR_A1_V2/logs" "$DIR_A1_V2/checkpoints"
tar -xzf "$SRC_ARCHIVE" -C "$DIR_A1_V2"

RAW_OUT=$(cd "$DIR_A1_V2" && sbatch --parsable "train_optA1_rsan_v2_a100.slurm")
JOB_ID="${RAW_OUT%%;*}"
if [[ ! "$JOB_ID" =~ ^[0-9]+$ ]]; then
    echo "ERROR: Unexpected sbatch output: '${RAW_OUT}'" >&2
    exit 1
fi
echo "[SUBMITTED A1 v2] Job ID: ${JOB_ID} -> ${DIR_A1_V2}"

echo "=== Updated SLURM queue for user05 ==="
squeue -u user05 -o "%.10i %.9P %.20j %.8u %.8T %.10M %.6D %R" || true
