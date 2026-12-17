#!/usr/bin/env bash
#SBATCH --job-name=kumo-meta-rich
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --array=0-34%2
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=short,hopper-2
#SBATCH --account=mi2lab-normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Keep experiment settings here so submission does not depend on sbatch --export.
NUM_SEEDS=5
OUTPUT_ROOT="runs/kumo_meta_icl_rich_traits"
STEPS=600
EVAL_EPISODES=128
TOKEN_AUDIT_EPISODES=16
BATCH_SIZE=4
AUXILIARY_DATASETS=6
AUXILIARY_ROWS=64
AUXILIARY_SUPPORT_ROWS=32
TARGET_SUPPORT=24
TARGET_QUERY=64
MIN_TARGET_SUPPORT=4
MIN_TARGET_QUERY=32
MIN_AUXILIARY_ROWS=32
MIN_AUXILIARY_SUPPORT_ROWS=8
NUM_FEATURES=8
MIN_NUM_FEATURES=1
NOISE_STD_VALUES=(0.0 0.01 0.05 0.1)
INTERACTION_PROBABILITY=0.5
BOOTSTRAP_REPLICATES=1000
MODEL_SIZE=small
DECODER_VARIANTS=(legacy single support two_query dual target target_dual)

TASK_ID="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array.}"
NUM_VARIANTS="${#DECODER_VARIANTS[@]}"
TOTAL_TASKS=$((NUM_SEEDS * NUM_VARIANTS))
if (( TASK_ID >= TOTAL_TASKS )); then
    echo "Array task ${TASK_ID} is outside 0..$((TOTAL_TASKS - 1)); check --array." >&2
    exit 2
fi

SEED=$((TASK_ID / NUM_VARIANTS))
VARIANT_INDEX=$((TASK_ID % NUM_VARIANTS))
DECODER_VARIANT="${DECODER_VARIANTS[VARIANT_INDEX]}"

mkdir -p "${OUTPUT_ROOT}/${DECODER_VARIANT}"
OUTPUT_PATH="${OUTPUT_ROOT}/${DECODER_VARIANT}/seed_${SEED}.pt"
JSON_PATH="${OUTPUT_PATH%.pt}.json"
if [[ -e "${OUTPUT_PATH}" || -e "${JSON_PATH}" ]]; then
    echo "Refusing to overwrite existing result for ${DECODER_VARIANT}/seed_${SEED}:" >&2
    echo "  ${OUTPUT_PATH}" >&2
    echo "  ${JSON_PATH}" >&2
    exit 3
fi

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
    --auxiliary-support-rows "${AUXILIARY_SUPPORT_ROWS}" \
    --target-support "${TARGET_SUPPORT}" \
    --target-query "${TARGET_QUERY}" \
    --min-target-support "${MIN_TARGET_SUPPORT}" \
    --min-target-query "${MIN_TARGET_QUERY}" \
    --num-features "${NUM_FEATURES}" \
    --min-num-features "${MIN_NUM_FEATURES}" \
    --min-auxiliary-rows "${MIN_AUXILIARY_ROWS}" \
    --min-auxiliary-support-rows "${MIN_AUXILIARY_SUPPORT_ROWS}" \
    --noise-std-values "${NOISE_STD_VALUES[@]}" \
    --interaction-probability "${INTERACTION_PROBABILITY}" \
    --eval-episodes "${EVAL_EPISODES}" \
    --token-audit-episodes "${TOKEN_AUDIT_EPISODES}" \
    --bootstrap-replicates "${BOOTSTRAP_REPLICATES}" \
    --decoder-variants "${DECODER_VARIANT}" \
    --regimes matched_only mixed \
    --output "${OUTPUT_PATH}"
