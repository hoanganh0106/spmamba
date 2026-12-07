#!/bin/bash
#SBATCH --job-name=eval-k210-prof
#SBATCH --partition=defq
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Dùng: sbatch --export=ALL,CKPT=checkpoints/epoch=5-best.ckpt eval_ar_rgb_profile_test.slurm
set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/cm/shared/apps/slurm/21.08.8/bin:${PATH:-}"
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm-hust/slurm.conf
source /home/user05/miniconda3/etc/profile.d/conda.sh
conda activate spmamba
cd "$SLURM_SUBMIT_DIR"
CKPT="${CKPT:?set CKPT}"
TAG=$(basename "$CKPT" .ckpt)
python -u eval_k210.py --ckpt "$CKPT" --conf_dir checkpoints/conf.yml \
    --h5_path /home/user05/my_project/data/data_30h.h5 --split test \
    --save_csv "eval_test_metrics_${TAG}.csv"
