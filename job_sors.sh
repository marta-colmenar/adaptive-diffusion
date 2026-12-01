#!/bin/bash
#SBATCH --job-name=vf_sors
#SBATCH --output=logs/sors_%j.out
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --partition=epyc2
# ---------------------------------------------------------------------------
# SORS baseline (Kucur & Sznitman; CPU only): least-squares reconstruction from
# the current exam's measured values, with SORS's greedily learned order and
# with the growing pattern. Writes sors_pop / sors_growing next to the
# diffusion results, so analyze_policies.py picks them up.
#
#   sbatch job_sors.sh bern 3
# ---------------------------------------------------------------------------
set -euo pipefail
DATASET=${1:-bern}
N_VF=${2:-3}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
module load Anaconda3
eval "$(conda shell.bash hook)"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "[$(date)] SORS baseline ${DATASET} ${N_VF}vf on $(hostname)"
python -u sors_baseline.py --dataset "${DATASET}" --n_vf "${N_VF}"
echo "[$(date)] done"
