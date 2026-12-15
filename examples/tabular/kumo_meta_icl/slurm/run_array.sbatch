#!/usr/bin/env bash
#SBATCH --job-name=kumo-meta-icl
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --array=0-9%2
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

NUM_SEEDS="${NUM_SEEDS:-5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs/kumo_meta_icl}"
STEPS="${STEPS:-600}"
EVAL_EPISODES="${EVAL_EPISODES:-128}"
TOKEN_AUDIT_EPISODES="${TOKEN_AUDIT_EPISODES:-16}"
BATCH_SIZE="${BATCH_SIZE:-4}"
AUXILIARY_DATASETS="${AUXILIARY_DATASETS:-6}"
AUXILIARY_ROWS="${AUXILIARY_ROWS:-48}"
TARGET_SUPPORT="${TARGET_SUPPORT:-6}"
TARGET_QUERY="${TARGET_QUERY:-64}"
BOOTSTRAP_REPLICATES="${BOOTSTRAP_REPLICATES:-1000}"
MODEL_SIZE="${MODEL_SIZE:-small}"

TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array.}"
TOTAL_TASKS=$((2 * NUM_SEEDS))
if (( TASK_ID >= TOTAL_TASKS )); then
    echo "Array task ${TASK_ID} is outside 0..$((TOTAL_TASKS - 1)); check NUM_SEEDS and --array." >&2
    exit 2
fi

if (( TASK_ID < NUM_SEEDS )); then
    REGIME="matched_only"
    SEED="${TASK_ID}"
else
    REGIME="mixed"
    SEED=$((TASK_ID - NUM_SEEDS))
fi

mkdir -p "${OUTPUT_ROOT}"
OUTPUT_PATH="${OUTPUT_ROOT}/${REGIME}_seed_${SEED}.pt"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

uv run python examples/tabular/kumo_meta_icl/run_synthetic.py \
    --device cuda \
    --seed "${SEED}" \
    --size "${MODEL_SIZE}" \
    --steps "${STEPS}" \
    --batch-size "${BATCH_SIZE}" \
    --auxiliary-datasets "${AUXILIARY_DATASETS}" \
    --auxiliary-rows "${AUXILIARY_ROWS}" \
    --target-support "${TARGET_SUPPORT}" \
    --target-query "${TARGET_QUERY}" \
    --eval-episodes "${EVAL_EPISODES}" \
    --token-audit-episodes "${TOKEN_AUDIT_EPISODES}" \
    --bootstrap-replicates "${BOOTSTRAP_REPLICATES}" \
    --regimes "${REGIME}" \
    --output "${OUTPUT_PATH}"