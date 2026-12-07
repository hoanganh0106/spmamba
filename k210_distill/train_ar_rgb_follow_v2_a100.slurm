#!/bin/bash
#SBATCH --job-name=k210-ar-follow-v2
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
SRC_SZ=$(stat -c%s "$SRC_H5")
LOC_SZ=$(stat -c%s "$LOCAL_H5" 2>/dev/null || echo 0)
if [ "$LOC_SZ" != "$SRC_SZ" ]; then
    echo "[NVMe Stage] Copying data_30h.h5 ($SRC_SZ bytes) to $LOCAL_H5..."
    cp "$SRC_H5" "${LOCAL_H5}.tmp.$$" && mv -f "${LOCAL_H5}.tmp.$$" "$LOCAL_H5"
    echo "[NVMe Stage] Done at $(date -Is)"
else
    echo "[NVMe Stage] Reusing cached $LOCAL_H5 ($LOC_SZ bytes)"
fi

python -c 'import sys,torch; print(sys.version); print(torch.__version__,torch.version.cuda); print(torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
nvidia-smi
python -u distill_train.py \
    --conf_dir configs/distill-k210-u2net-ar-rgb-follow-v2-a100.yml \
    --h5_path "$LOCAL_H5" \
    --teacher_ckpt /home/user05/my_project/output/epoch=91-best.ckpt \
    --checkpoint_dir "$SLURM_SUBMIT_DIR/checkpoints" \
    --resume
