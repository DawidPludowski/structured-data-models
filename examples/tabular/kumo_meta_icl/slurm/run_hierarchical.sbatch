#!/usr/bin/env bash
#SBATCH --job-name=kumo-meta-hier
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --array=0-4%2
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=short,hopper-2
#SBATCH --account=mi2lab-normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# One decoder (dual), one training regime (matched_only), five reproducible seeds.
OUTPUT_ROOT="runs/kumo_meta_icl_hierarchical"
SEED="${SLURM_ARRAY_TASK_ID:?This script must be submitted as a Slurm array.}"
DECODER_VARIANT="dual"

# Learnability calibration: easy, one-dimensional interpolation.
STEPS=600
BATCH_SIZE=4
AUXILIARY_DATASETS=6
AUXILIARY_ROWS=80
AUXILIARY_SUPPORT_ROWS=64
TARGET_SUPPORT=32
TARGET_QUERY=64
NUM_FEATURES=1
SUPPORT_RANGE=1.0
NOISE_STD_VALUES=(0.0)
INTERACTION_PROBABILITY=0.0

# Correlation between target and same-family auxiliary latent parameters.
RHO_VALUES=(0.0 0.5 0.9 1.0)

# Fixed validation tasks; patience-based stopping checks every 25 steps.
VALIDATION_EPISODES=64
EARLY_STOPPING_INTERVAL=25
EARLY_STOPPING_MIN_STEPS=150
EARLY_STOPPING_PATIENCE=6
EARLY_STOPPING_MIN_DELTA=0.0001

EVAL_EPISODES=32
TOKEN_AUDIT_EPISODES=8
BOOTSTRAP_REPLICATES=1000
MODEL_SIZE=small

mkdir -p "${OUTPUT_ROOT}/${DECODER_VARIANT}"
OUTPUT_PATH="${OUTPUT_ROOT}/${DECODER_VARIANT}/seed_${SEED}.pt"
JSON_PATH="${OUTPUT_PATH%.pt}.json"
if [[ -e "${OUTPUT_PATH}" || -e "${JSON_PATH}" ]]; then
    echo "Refusing to overwrite existing hierarchical result for seed ${SEED}:" >&2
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
    --min-target-support "${TARGET_SUPPORT}" \
    --target-query "${TARGET_QUERY}" \
    --min-target-query "${TARGET_QUERY}" \
    --num-features "${NUM_FEATURES}" \
    --min-num-features "${NUM_FEATURES}" \
    --min-auxiliary-rows "${AUXILIARY_ROWS}" \
    --min-auxiliary-support-rows "${AUXILIARY_SUPPORT_ROWS}" \
    --support-range "${SUPPORT_RANGE}" \
    --noise-std-values "${NOISE_STD_VALUES[@]}" \
    --interaction-probability "${INTERACTION_PROBABILITY}" \
    --rho-values "${RHO_VALUES[@]}" \
    --validation-episodes "${VALIDATION_EPISODES}" \
    --early-stopping-interval "${EARLY_STOPPING_INTERVAL}" \
    --early-stopping-min-steps "${EARLY_STOPPING_MIN_STEPS}" \
    --early-stopping-patience "${EARLY_STOPPING_PATIENCE}" \
    --early-stopping-min-delta "${EARLY_STOPPING_MIN_DELTA}" \
    --eval-episodes "${EVAL_EPISODES}" \
    --token-audit-episodes "${TOKEN_AUDIT_EPISODES}" \
    --bootstrap-replicates "${BOOTSTRAP_REPLICATES}" \
    --decoder-variants "${DECODER_VARIANT}" \
    --regimes matched_only \
    --output "${OUTPUT_PATH}"
