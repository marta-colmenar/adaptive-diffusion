#!/bin/bash
#SBATCH --job-name=vf_policies
#SBATCH --output=logs/policies_%A_%a.out
#SBATCH --error=logs/policies_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --account=invest
#SBATCH --partition=gpu-invest
#SBATCH --qos=job_gpu_caim
#SBATCH --gres=gpu:rtx4090:1
#SBATCH --array=0-6%2
# ---------------------------------------------------------------------------
# Common GPU job for the acquisition-policy experiment (diffusion model).
# One array task per (policy, shard):  task id = policy_idx * N_SHARDS + shard
#
#   sbatch job_policies.sh bern 3                       # 7 policies, 1 shard each, max 2 GPUs at once
#   N_SHARDS=2 sbatch --array=0-13 job_policies.sh bern 3
#   sbatch --array=5 job_policies.sh bern 3             # only patient_variance
#   DEBUG=1 sbatch --array=0-6 --time=01:00:00 job_policies.sh bern 3   # 64 patients, quick check
#
# Population policies (pop_*) first compute their order on a train subset and
# cache it as results_policies/<ds>_<nvf>vf/pop_order_<criterion>.npz (other
# shards of the same policy wait for it). Then run analyze_policies.py, or use
# run_all_policies.sh which chains it automatically.
# ---------------------------------------------------------------------------
set -euo pipefail

DATASET=${1:-bern}
N_VF=${2:-3}
N_SHARDS=${N_SHARDS:-1}
NUM_MC=${NUM_MC:-100}
BATCH=${BATCH:-16}
POP_N=${POP_N:-2000}
POP_MC=${POP_MC:-50}

POLICIES=(random fixed pop_variance pop_entropy pop_rmse patient_variance patient_entropy)
TID=${SLURM_ARRAY_TASK_ID:-0}
POLICY=${POLICIES[$(( TID / N_SHARDS ))]}
SHARD=$(( TID % N_SHARDS ))

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
module load Anaconda3
eval "$(conda shell.bash hook)"

EXTRA=()
if [[ -n "${DEBUG:-}" ]]; then
    EXTRA+=(--max_test_samples 64 --pop_n 64 --latency_patients 2 --output_dir results_policies_debug)
fi

echo "[$(date)] ${DATASET} ${N_VF}vf  policy=${POLICY}  shard=${SHARD}/${N_SHARDS}  node=$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python -u sample_policies_mc.py \
    --dataset "${DATASET}" --n_vf "${N_VF}" \
    --policy "${POLICY}" \
    --shard "${SHARD}" --n_shards "${N_SHARDS}" \
    --num_mc "${NUM_MC}" --mc_chunk "${NUM_MC}" --batch_size "${BATCH}" \
    --pop_n "${POP_N}" --pop_mc "${POP_MC}" \
    "${EXTRA[@]}"

echo "[$(date)] done"
