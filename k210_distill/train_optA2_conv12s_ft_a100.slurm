#!/bin/bash
#SBATCH --job-name=k210-optA2-ft12s
#SBATCH --partition=defq
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/cm/shared/apps/slurm/21.08.8/bin:${PATH:-}"
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm-hust/slurm.conf
source /home/user05/miniconda3/etc/profile.d/conda.sh
conda activate spmamba
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
hostname
date -Is

SRC_H5="/home/user05/my_project/data/data_30h.h5"
LOCAL_H5="/tmp/user05_data_30h.h5"
LOCK_H5="/tmp/user05_data_30h.lock"
H5_USE="$LOCAL_H5"
trap 'rm -f "${LOCAL_H5}.tmp.$$"' EXIT
(
    flock -x 9
    SRC_SZ=$(stat -c%s "$SRC_H5")
    LOC_SZ=$(stat -c%s "$LOCAL_H5" 2>/dev/null || echo 0)
    if [ "$LOC_SZ" != "$SRC_SZ" ]; then
        FREE_B=$(df -PB1 /tmp | awk 'NR==2 {print $4}')
        NEED_B=$((SRC_SZ + 2147483648))
        if [ "${FREE_B:-0}" -ge "$NEED_B" ]; then
            echo "[NVMe Stage] Copying data_30h.h5 ($SRC_SZ bytes) to $LOCAL_H5 under flock..."
            cp "$SRC_H5" "${LOCAL_H5}.tmp.$$" && mv -f "${LOCAL_H5}.tmp.$$" "$LOCAL_H5"
            echo "[NVMe Stage] Done at $(date -Is)"
        else
            echo "[NVMe Stage] /tmp free=${FREE_B:-0} < ${NEED_B}; reading $SRC_H5 directly."
        fi
    else
        echo "[NVMe Stage] Reusing cached $LOCAL_H5 ($LOC_SZ bytes)"
    fi
) 9>"$LOCK_H5"
if [ "$(stat -c%s "$LOCAL_H5" 2>/dev/null || echo 0)" != "$(stat -c%s "$SRC_H5")" ]; then
    H5_USE="$SRC_H5"
fi

# Tự động chọn checkpoint có val_loss thấp nhất từ nhánh A2 gốc (hoặc dùng INIT_CKPT tường minh nếu truyền vào)
BASE_A2_DIR="${BASE_A2_CKPT_DIR:-/home/user05/my_project/runs/k210-optA2-hybrid-gru-20261206-01/checkpoints}"
if [ -z "${INIT_CKPT:-}" ]; then
    INIT_CKPT=$(python -B - "$BASE_A2_DIR" << 'PY'
import glob, os, sys, torch
ckpt_dir = sys.argv[1]
last_fp = os.path.join(ckpt_dir, "last.ckpt")
chosen = None
if os.path.isfile(last_fp):
    raw = torch.load(last_fp, map_location="cpu", weights_only=False)
    for k, cb in (raw.get("callbacks") or {}).items():
        if "ModelCheckpoint" in str(k) and isinstance(cb, dict):
            bp = cb.get("best_model_path") or ""
            if bp and os.path.isfile(bp):
                chosen = bp
                break
            bkm = cb.get("best_k_models") or {}
            valid = [(float(v.item() if hasattr(v, "item") else v), p) for p, v in bkm.items() if os.path.isfile(p)]
            if valid:
                valid.sort(key=lambda x: x[0])
                chosen = valid[0][1]
                break
if not chosen:
    cands = sorted(glob.glob(os.path.join(ckpt_dir, "*best.ckpt")), key=os.path.getmtime)
    if cands:
        chosen = cands[-1]
    elif os.path.isfile(last_fp):
        chosen = last_fp
if not chosen:
    raise SystemExit(f"No checkpoint found in {ckpt_dir}")
print(chosen)
PY
)
fi
echo "[Fine-Tune Init] Using A2 checkpoint: $INIT_CKPT"

python -c 'import sys,torch; print(sys.version); print(torch.__version__,torch.version.cuda); print(torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
nvidia-smi
python -u distill_train.py \
    --conf_dir configs/distill-k210-optA2-conv12s-ft-a100.yml \
    --h5_path "$H5_USE" \
    --init_ckpt "$INIT_CKPT" \
    --no_teacher \
    --checkpoint_dir "$SLURM_SUBMIT_DIR/checkpoints" \
    --resume
