#!/bin/bash
#SBATCH --job-name=eval-k210-ar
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
set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/cm/shared/apps/slurm/21.08.8/bin:${PATH:-}"
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm-hust/slurm.conf
source /home/user05/miniconda3/etc/profile.d/conda.sh
conda activate spmamba
cd /home/user05/my_project/runs/k210-ar-rgb-20261118-01
BEST_CKPT=$(ls -t checkpoints/*-best.ckpt 2>/dev/null | head -n 1 || echo checkpoints/last.ckpt)
python -u eval_k210.py     --ckpt "$BEST_CKPT"     --conf_dir checkpoints/conf.yml     --h5_path /home/user05/my_project/data/data_30h.h5     --split test     --save_csv eval_test_metrics.csv
python -u export_k210.py     --ckpt "$BEST_CKPT"     --time_frames 32     --out_onnx k210_u2stream_ar_rgb_t32.onnx     --h5_path /home/user05/my_project/data/data_30h.h5     --calib_dir calib_ar_rgb     --calib_samples 100
