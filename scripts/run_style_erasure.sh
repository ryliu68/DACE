#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"

BASE_MODEL_ID="${BASE_MODEL_ID:-runwayml/stable-diffusion-v1-5}"
export DACE_MODEL_ID="${BASE_MODEL_ID}"
export DACE_BASELINE_PATH="${DACE_BASELINE_PATH:?Please set DACE_BASELINE_PATH to the CAD baseline JSON.}"
export DACE_RETAIN_CACHE_PATH="${DACE_RETAIN_CACHE_PATH:?Please set DACE_RETAIN_CACHE_PATH to the retain-cache file.}"

GRAD_CACHE_DIR="${GRAD_CACHE_DIR:?Please set GRAD_CACHE_DIR to the style CAD gradient cache directory.}"
PROTOCOL_JSON="${PROTOCOL_JSON:-${ROOT_DIR}/prompts/style_5artists_eval_protocol.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs/style}"
WEIGHTS_ROOT="${WEIGHTS_ROOT:-${OUTPUT_ROOT}/weights}"
EVAL_ROOT="${EVAL_ROOT:-${OUTPUT_ROOT}/evaluation}"
TARGET_ARTIST="${TARGET_ARTIST:-}"

declare -a DEFAULT_ARTISTS=(
  "Pablo Picasso"
  "Salvador Dali"
  "Leonardo Da Vinci"
  "Van Gogh"
  "Claude Monet"
)

if [ -n "${TARGET_ARTIST}" ]; then
  declare -a ARTISTS=("${TARGET_ARTIST}")
else
  declare -a ARTISTS=("${DEFAULT_ARTISTS[@]}")
fi

mkdir -p "${WEIGHTS_ROOT}" "${EVAL_ROOT}"

for ARTIST in "${ARTISTS[@]}"; do
  ARTIST_ID="${ARTIST// /_}"
  GRAD_PATH="${GRAD_CACHE_DIR}/Concept_Style_${ARTIST_ID}.pt"

  "${PYTHON_BIN}" "${ROOT_DIR}/train_dace.py" \
    --task single_style \
    --model_id "${BASE_MODEL_ID}" \
    --concept_name "Concept_Style_${ARTIST_ID}" \
    --target_concept "${ARTIST}" \
    --safe_prompt "a normal painting" \
    --grad_path "${GRAD_PATH}" \
    --output_dir "${WEIGHTS_ROOT}" \
    --device "${DEVICE}" \
    --seed 42 \
    --deterministic
done

"${PYTHON_BIN}" "${ROOT_DIR}/generate_style_evaluation_images.py" \
  --base_model_id "${BASE_MODEL_ID}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --output_dir "${EVAL_ROOT}" \
  --protocol_json "${PROTOCOL_JSON}" \
  --device "${DEVICE}"

"${PYTHON_BIN}" "${ROOT_DIR}/evaluate_style_metrics.py" \
  --output_dir "${EVAL_ROOT}" \
  --protocol_json "${PROTOCOL_JSON}" \
  --device "${DEVICE}" \
  --save_json "${EVAL_ROOT}/style_metrics.json"
