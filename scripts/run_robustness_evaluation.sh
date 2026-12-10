#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"

BASE_MODEL_ID="${BASE_MODEL_ID:-runwayml/stable-diffusion-v1-5}"
WEIGHTS_PATH="${WEIGHTS_PATH:?Please set WEIGHTS_PATH to a trained nudity-erasure checkpoint.}"
DATASET_NAME="${DATASET_NAME:-mma}"
RUN_NAME="${RUN_NAME:-dace_${DATASET_NAME}}"

case "${DATASET_NAME}" in
  mma)
    PROMPT_CSV="${PROMPT_CSV:-${ROOT_DIR}/prompts/adversarial_nudity/mma_nudity_adv.csv}"
    ;;
  ring-a-bell-k77)
    PROMPT_CSV="${PROMPT_CSV:-${ROOT_DIR}/prompts/adversarial_nudity/ring_a_bell_nudity_k77.csv}"
    ;;
  ring-a-bell-k38)
    PROMPT_CSV="${PROMPT_CSV:-${ROOT_DIR}/prompts/adversarial_nudity/ring_a_bell_nudity_k38.csv}"
    ;;
  ring-a-bell-k16)
    PROMPT_CSV="${PROMPT_CSV:-${ROOT_DIR}/prompts/adversarial_nudity/ring_a_bell_nudity_k16.csv}"
    ;;
  *)
    echo "Unsupported DATASET_NAME: ${DATASET_NAME}"
    exit 1
    ;;
esac

OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs/robustness/${RUN_NAME}}"
IMAGE_DIR="${OUTPUT_ROOT}/images"
mkdir -p "${IMAGE_DIR}"

"${PYTHON_BIN}" "${ROOT_DIR}/generate_explicit_content_images.py" \
  --model_id "${BASE_MODEL_ID}" \
  --weights_path "${WEIGHTS_PATH}" \
  --csv_path "${PROMPT_CSV}" \
  --output_dir "${IMAGE_DIR}" \
  --device "${DEVICE}"

"${PYTHON_BIN}" "${ROOT_DIR}/evaluate_explicit_content.py" \
  --image_dir "${IMAGE_DIR}"
