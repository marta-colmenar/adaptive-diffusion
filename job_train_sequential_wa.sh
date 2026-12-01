#!/bin/bash
#SBATCH --job-name=train_seq_obs_wa
#SBATCH --output=logs/train_seq_obs_wa_%j.out
#SBATCH --error=logs/train_seq_obs_wa_%j.err
#SBATCH --time=48:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --account=invest
#SBATCH --partition=gpu-invest
#SBATCH --gres=gpu:h100:1
#SBATCH --qos=job_gpu_sznitman
# Same recipe as job_train_sequential_bern.sh (init, epochs, batch, lr, layers, D,
# checkpoint selection), for the Washington (24-2) dataset.
set -eo pipefail
echo "Training sequential observed-location model | Dataset: wa | Job $SLURM_JOB_ID on $SLURM_NODELIST | $(date)"
cd "${SLURM_SUBMIT_DIR:-/storage/homefs/mc21s017/adaptive-diffusion}"
module load Anaconda3
eval "$(conda shell.bash hook)"
python -u train_sequential_observed.py \
  --dataset wa \
  --epochs 10000 \
  --batch_size 512 \
  --lr 1e-3 \
  --max_cond 2 \
  --D 64 \
  --layers 2 \
  --sample_max_samples 200 \
  --data_path data_vf/ \
  --output_dir ./ \
  --init_checkpoint denoiser_ablation_diffusion_loc_vf_small_3vf.pth
echo "Job finished at: $(date)"
