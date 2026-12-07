#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

: "${DATASET_ROOT:?Set DATASET_ROOT to the llm_bp_dataset directory}"
PYTHON_CMD="${PYTHON_CMD:-python}"
DEVICE="${DEVICE:-cuda:0}"
REPEAT="${REPEAT:-30}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results}"
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

datasets=(Cora Citeseer PubMed WikiCS History Children Sportsfit Cornell Texas Wisconsin Washington)
for dataset in "${datasets[@]}"; do
  "${PYTHON_CMD}" run.py \
    --dataset "${dataset}" \
    --dataset-root "${DATASET_ROOT}" \
    --output-root "${OUTPUT_ROOT}" \
    --device "${DEVICE}" \
    --repeat "${REPEAT}"
done

"${PYTHON_CMD}" logger.py --output-root "${OUTPUT_ROOT}"

