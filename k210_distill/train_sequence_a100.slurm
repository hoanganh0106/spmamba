#!/bin/bash
#SBATCH --job-name=k210-sequence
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
python -c 'import sys,torch; print(sys.version); print(torch.__version__,torch.version.cuda); print(torch.cuda.get_device_name(0)); assert torch.cuda.is_available()'
nvidia-smi
python -u distill_train.py --conf_dir configs/distill-k210-u2net-sequence-a100.yml --h5_path /home/user05/my_project/data/data_30h.h5 --teacher_ckpt /home/user05/my_project/output/epoch=91-best.ckpt --checkpoint_dir "$SLURM_SUBMIT_DIR/checkpoints" --resume
