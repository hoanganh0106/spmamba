#!/bin/bash
#SBATCH --job-name=eval-k210-optA
#SBATCH --partition=defq
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Dùng: sbatch --export=ALL,CKPT=checkpoints/epoch=50-best.ckpt eval_optA_test.slurm
set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/cm/shared/apps/slurm/21.08.8/bin:${PATH:-}"
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm-hust/slurm.conf
source /home/user05/miniconda3/etc/profile.d/conda.sh
conda activate spmamba
cd "$SLURM_SUBMIT_DIR"

CKPT="${CKPT:?set CKPT}"
TAG=$(basename "$CKPT" .ckpt)
SRC_H5="/home/user05/my_project/data/data_30h.h5"
LOCAL_H5="/tmp/user05_data_30h.h5"
if [ "$(stat -c%s "$LOCAL_H5" 2>/dev/null || echo 0)" = "$(stat -c%s "$SRC_H5")" ]; then
    H5_USE="$LOCAL_H5"
else
    H5_USE="$SRC_H5"
fi

python -u eval_k210.py \
    --ckpt "$CKPT" \
    --conf_dir checkpoints/conf.yml \
    --h5_path "$H5_USE" \
    --split test \
    --save_csv "eval_test_metrics_${TAG}.csv"
