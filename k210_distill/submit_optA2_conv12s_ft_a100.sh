#!/bin/bash
# Khởi tạo thư mục mới cho job fine-tune A2 hội thoại 12s (`k210-optA2-conv12s-ft-<TAG>`).
# Nếu đặt `NO_SUBMIT=1`, chỉ giải nén sẵn mã nguồn & kiểm tra cú pháp, KHÔNG gọi `sbatch`.
set -euo pipefail

export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/cm/shared/apps/slurm/21.08.8/bin:${PATH:-}"
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm-hust/slurm.conf

BUNDLE_TAR="${1:?Usage: bash submit_optA2_conv12s_ft_a100.sh <path/to/optA_code_bundle.tar.gz> [TAG]}"
TAG="${2:-$(date +%Y%m%d-%H%M%S)}"
RUNS_ROOT="/home/user05/my_project/runs"

if [ ! -f "$BUNDLE_TAR" ]; then
    echo "ERROR: Bundle not found: $BUNDLE_TAR" >&2
    exit 1
fi

D_A2_FT="${RUNS_ROOT}/k210-optA2-conv12s-ft-${TAG}"
if [ -e "$D_A2_FT" ]; then
    echo "ERROR: Run directory already exists (refusing to overwrite per AGENTS.md): $D_A2_FT" >&2
    exit 2
fi

mkdir -p "${D_A2_FT}/logs" "${D_A2_FT}/checkpoints"
tar -xzf "$BUNDLE_TAR" -C "$D_A2_FT"
sed -i 's/\r$//' "$D_A2_FT"/*.slurm "$D_A2_FT"/*.sh 2>/dev/null || true
chmod +x "$D_A2_FT"/*.slurm "$D_A2_FT"/*.sh 2>/dev/null || true

echo "============================================================"
echo "Staged A2 12s Conversational Fine-Tune Run Directory:"
echo "  [A2-FT12s] $D_A2_FT"
echo "============================================================"

if [ "${NO_SUBMIT:-0}" = "1" ]; then
    echo "[STAGE ONLY] NO_SUBMIT=1 -> Skipped sbatch. Ready to launch anytime via:"
    echo "  cd \"$D_A2_FT\" && sbatch train_optA2_conv12s_ft_a100.slurm"
    exit 0
fi

J_A2_FT=$(cd "$D_A2_FT" && sbatch --parsable train_optA2_conv12s_ft_a100.slurm)
echo "Submitted Job ID:"
echo "  A2-FT12s (K210HybridAttnStreamNet 12s Conv FT) : $J_A2_FT"
echo "------------------------------------------------------------"
squeue -u "$(whoami)" -o "%.10i %.9P %.22j %.8u %.2t %.10M %.6D %R" || squeue -u "$(whoami)"
