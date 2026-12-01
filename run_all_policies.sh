#!/bin/bash
# Submit the full policy experiment: GPU sampling array + CPU analysis after it.
#
#   bash run_all_policies.sh bern 3            # full run
#   N_SHARDS=2 bash run_all_policies.sh bern 3 # split every policy over 2 GPUs
#   DEBUG=1 bash run_all_policies.sh bern 3    # 64 test patients, results_policies_debug/
#   MAX_PARALLEL=1 bash run_all_policies.sh bern 3   # at most 1 GPU at a time (default 2)
set -euo pipefail
cd "$(dirname "$0")"
DATASET=${1:-bern}
N_VF=${2:-3}
N_SHARDS=${N_SHARDS:-1}
N_TASKS=$(( 7 * N_SHARDS - 1 ))   # 7 diffusion policies (see POLICIES in job_policies.sh)
OUT=results_policies
TIME=24:00:00
if [[ -n "${DEBUG:-}" ]]; then OUT=results_policies_debug; TIME=01:00:00; fi
mkdir -p logs

MAX_PARALLEL=${MAX_PARALLEL:-2}   # concurrent GPUs; full run ~8.5 GPU-h total (~4.5 h wall at 2)
SAMPLE_JOB=$(N_SHARDS=${N_SHARDS} sbatch --parsable --array=0-${N_TASKS}%${MAX_PARALLEL} --time=${TIME} \
             --export=ALL job_policies.sh "${DATASET}" "${N_VF}")
echo "sampling array: ${SAMPLE_JOB} (tasks 0-${N_TASKS})"

PLS_JOB=$(sbatch --parsable job_sors.sh "${DATASET}" "${N_VF}")     # SORS baseline, CPU, ~1 min, runs in parallel
echo "SORS baseline:  ${PLS_JOB}"
if [[ -n "${DEBUG:-}" ]]; then echo "(DEBUG: SORS writes the full test set to results_policies/; analysis of the debug dir skips it)"; fi

ANALYSIS_JOB=$(sbatch --parsable --dependency=afterany:${SAMPLE_JOB}:${PLS_JOB} \
    --job-name=vf_policies_analysis --partition=epyc2 --nodes=1 --cpus-per-task=4 --mem=32G \
    --time=02:00:00 --output=logs/policies_analysis_%j.out \
    --wrap "module load Anaconda3; eval \"\$(conda shell.bash hook)\"; \
            python -u analyze_policies.py --dataset ${DATASET} --n_vf ${N_VF} --results_dir ${OUT}")
echo "analysis:       ${ANALYSIS_JOB} (runs after the array; uses whatever policies finished)"
echo "results:        $(pwd)/${OUT}/${DATASET}_${N_VF}vf/analysis/"
