#!/bin/bash
#SBATCH --job-name=vf_pls
#SBATCH --output=logs/pls_%j.out
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --partition=epyc2
# ---------------------------------------------------------------------------
# PLS reconstruction baseline (CPU only): PLS with the fixed growing pattern and
# with a PLS population-optimised order learned on held-out training patients.
# Writes pls_fixed / pls_pop outputs next to the diffusion results, so
# analyze_policies.py picks them up.
#
#   sbatch job_pls.sh bern 3
#   # then re-run the analysis (all diffusion + PLS policies):
#   sbatch --dependency=afterok:<jobid> --partition=epyc2 --nodes=1 --mem=32G --time=02:00:00 \
#          --output=logs/policies_analysis_%j.out --wrap "module load Anaconda3; \
#          eval \"\$(conda shell.bash hook)\"; python -u analyze_policies.py --dataset bern --n_vf 3"
# ---------------------------------------------------------------------------
set -euo pipefail
DATASET=${1:-bern}
N_VF=${2:-3}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
module load Anaconda3
eval "$(conda shell.bash hook)"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "[$(date)] PLS baseline ${DATASET} ${N_VF}vf on $(hostname)"
python -u pls_baseline.py --dataset "${DATASET}" --n_vf "${N_VF}"
echo "[$(date)] done"
