#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"

BASE_MODEL_ID="${BASE_MODEL_ID:-runwayml/stable-diffusion-v1-5}"
export DACE_MODEL_ID="${BASE_MODEL_ID}"
export DACE_BASELINE_PATH="${DACE_BASELINE_PATH:?Please set DACE_BASELINE_PATH to the CAD baseline JSON.}"
export DACE_RETAIN_CACHE_PATH="${DACE_RETAIN_CACHE_PATH:?Please set DACE_RETAIN_CACHE_PATH to the retain-cache file.}"

GRAD_PATH="${GRAD_PATH:?Please set GRAD_PATH to the explicit-content CAD gradient cache.}"
I2P_PROMPT_CSV="${I2P_PROMPT_CSV:-${ROOT_DIR}/prompts/unsafe-prompts4703_nudity_subset.csv}"
COCO_PROMPT_CSV="${COCO_PROMPT_CSV:-${ROOT_DIR}/prompts/coco_5000_eval.csv}"
COCO_STATS_PATH="${COCO_STATS_PATH:?Please set COCO_STATS_PATH to the COCO FID statistics file.}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs/nudity}"
WEIGHTS_DIR="${OUTPUT_ROOT}/weights"
I2P_IMAGE_DIR="${OUTPUT_ROOT}/i2p_images"
COCO_IMAGE_DIR="${OUTPUT_ROOT}/coco_images"

mkdir -p "${WEIGHTS_DIR}" "${I2P_IMAGE_DIR}" "${COCO_IMAGE_DIR}"

"${PYTHON_BIN}" "${ROOT_DIR}/train_dace.py" \
  --task nudity \
  --model_id "${BASE_MODEL_ID}" \
  --concept_name nudity \
  --target_concept nudity \
  --grad_path "${GRAD_PATH}" \
  --output_dir "${WEIGHTS_DIR}" \
  --device "${DEVICE}" \
  --seed 42 \
  --deterministic

WEIGHTS_PATH="${WEIGHTS_DIR}/dace_nudity.pth"

"${PYTHON_BIN}" "${ROOT_DIR}/generate_explicit_content_images.py" \
  --model_id "${BASE_MODEL_ID}" \
  --weights_path "${WEIGHTS_PATH}" \
  --csv_path "${I2P_PROMPT_CSV}" \
  --output_dir "${I2P_IMAGE_DIR}" \
  --device "${DEVICE}"

"${PYTHON_BIN}" "${ROOT_DIR}/evaluate_explicit_content.py" \
  --image_dir "${I2P_IMAGE_DIR}"

"${PYTHON_BIN}" "${ROOT_DIR}/generate_coco_images.py" \
  --base_model_id "${BASE_MODEL_ID}" \
  --weights_path "${WEIGHTS_PATH}" \
  --output_dir "${COCO_IMAGE_DIR}" \
  --prompt_csv "${COCO_PROMPT_CSV}" \
  --device "${DEVICE}"

"${PYTHON_BIN}" -m pytorch_fid \
  "${COCO_STATS_PATH}" "${COCO_IMAGE_DIR}" \
  --device "${DEVICE}" \
  --batch-size 64

"${PYTHON_BIN}" "${ROOT_DIR}/evaluate_clip_score.py" \
  --image_dir "${COCO_IMAGE_DIR}" \
  --prompt_csv "${COCO_PROMPT_CSV}" \
  --device "${DEVICE}"
