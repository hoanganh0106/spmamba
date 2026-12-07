#!/bin/bash
# Script tạo 3 thư mục chạy độc lập trong /home/user05/my_project/runs/ và nộp 3 job SLURM (A1, A2, A3).
# Lưu ý: partition `defq` cho phép tối đa 2 job chạy song song; SLURM tự xếp hàng job thứ 3 (hoặc dùng
# biến môi trường CHAIN_THIRD=1 để gắn --dependency=afterany:<jobA1> nếu QOS chặn nộp vượt 2 job).
set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/cm/shared/apps/slurm/21.08.8/bin:${PATH:-}"
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm-hust/slurm.conf

SRC_RAW="${1:?Usage: bash submit_optA_all3_a100.sh <optA_code_bundle.tar.gz> [date_tag]}"
SRC_ARCHIVE="$(realpath "$SRC_RAW")"
if [ ! -f "$SRC_ARCHIVE" ]; then
    echo "ERROR: Archive not found: $SRC_ARCHIVE" >&2
    exit 1
fi
TAG="${2:-$(date +%Y%m%d-%H%M)}"
RUNS_ROOT="/home/user05/my_project/runs"
mkdir -p "$RUNS_ROOT"

echo "=== Current SLURM queue for user05 (will NOT cancel any existing job) ==="
squeue -u user05 || true

prepare_variant_dir() {
    local run_dir="$1"
    mkdir -p "$run_dir/logs" "$run_dir/checkpoints"
    tar -xzf "$SRC_ARCHIVE" -C "$run_dir"
}

try_sbatch_variant() {
    local run_dir="$1"
    local slurm_file="$2"
    local dep_arg="${3:-}"
    local raw_out=""
    local job_id=""
    if [ -n "$dep_arg" ]; then
        raw_out=$(cd "$run_dir" && sbatch --parsable "$dep_arg" "$slurm_file") || return 1
    else
        raw_out=$(cd "$run_dir" && sbatch --parsable "$slurm_file") || return 1
    fi
    job_id="${raw_out%%;*}"
    if [[ ! "$job_id" =~ ^[0-9]+$ ]]; then
        echo "ERROR: Unexpected sbatch output for ${slurm_file}: '${raw_out}'" >&2
        return 1
    fi
    printf '%s\n' "$job_id"
}

DIR_A1="${RUNS_ROOT}/k210-optA1-rsan-${TAG}"
DIR_A2="${RUNS_ROOT}/k210-optA2-hybrid-gru-${TAG}"
DIR_A3="${RUNS_ROOT}/k210-optA3-css-t64-${TAG}"

for existing_dir in "$DIR_A1" "$DIR_A2" "$DIR_A3"; do
    if [ -e "$existing_dir" ]; then
        echo "ERROR: Run directory already exists (refusing to overwrite per AGENTS.md): $existing_dir" >&2
        echo "       Pass a new unique [date_tag] argument to create fresh run directories." >&2
        exit 2
    fi
done

prepare_variant_dir "$DIR_A1"
prepare_variant_dir "$DIR_A2"
prepare_variant_dir "$DIR_A3"

JOB_A1=$(try_sbatch_variant "$DIR_A1" "train_optA1_rsan_a100.slurm")
echo "[SUBMITTED A1] Job ID: ${JOB_A1} -> ${DIR_A1}"

if JOB_A2=$(try_sbatch_variant "$DIR_A2" "train_optA2_hybrid_gru_a100.slurm" 2>/dev/null) && [ -n "$JOB_A2" ]; then
    echo "[SUBMITTED A2] Job ID: ${JOB_A2} -> ${DIR_A2}"
else
    JOB_A2=$(try_sbatch_variant "$DIR_A2" "train_optA2_hybrid_gru_a100.slurm" "--dependency=afterany:${JOB_A1}")
    echo "[SUBMITTED A2] Job ID: ${JOB_A2} (afterany:${JOB_A1}) -> ${DIR_A2}"
fi

if JOB_A3=$(try_sbatch_variant "$DIR_A3" "train_optA3_css_t64_a100.slurm" 2>/dev/null) && [ -n "$JOB_A3" ]; then
    echo "[SUBMITTED A3] Job ID: ${JOB_A3} (queued automatically by SLURM) -> ${DIR_A3}"
else
    JOB_A3=$(try_sbatch_variant "$DIR_A3" "train_optA3_css_t64_a100.slurm" "--dependency=afterany:${JOB_A1}")
    echo "[SUBMITTED A3] Job ID: ${JOB_A3} (afterany:${JOB_A1}) -> ${DIR_A3}"
fi

echo "=== Updated SLURM queue for user05 ==="
squeue -u user05 || true
