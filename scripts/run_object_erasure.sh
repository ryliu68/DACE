#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda:0}"

BASE_MODEL_ID="${BASE_MODEL_ID:-runwayml/stable-diffusion-v1-5}"
export DACE_MODEL_ID="${BASE_MODEL_ID}"
export DACE_BASELINE_PATH="${DACE_BASELINE_PATH:?Please set DACE_BASELINE_PATH to the CAD baseline JSON.}"
export DACE_RETAIN_CACHE_PATH="${DACE_RETAIN_CACHE_PATH:?Please set DACE_RETAIN_CACHE_PATH to the retain-cache file.}"

GRAD_CACHE_DIR="${GRAD_CACHE_DIR:?Please set GRAD_CACHE_DIR to the object CAD gradient cache directory.}"
OBJECT_CONFIG_JSON="${OBJECT_CONFIG_JSON:-${ROOT_DIR}/configs/object_safe_prompts.json}"
IMAGENETTE_PROMPT_CSV="${IMAGENETTE_PROMPT_CSV:-${ROOT_DIR}/prompts/imagenette.csv}"
COCO_PROMPT_CSV="${COCO_PROMPT_CSV:-${ROOT_DIR}/prompts/coco_5000_eval.csv}"
COCO_STATS_PATH="${COCO_STATS_PATH:?Please set COCO_STATS_PATH to the COCO FID statistics file.}"

OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR}/outputs/object}"
WEIGHTS_ROOT="${WEIGHTS_ROOT:-${OUTPUT_ROOT}/weights}"
EVAL_ROOT="${EVAL_ROOT:-${OUTPUT_ROOT}/evaluation}"
TARGET_CLASS="${TARGET_CLASS:-}"
RUN_TAG="${RUN_TAG:-safe-prompt-object}"
MAX_PROMPTS_PER_CLASS="${MAX_PROMPTS_PER_CLASS:-250}"

mkdir -p "${WEIGHTS_ROOT}" "${EVAL_ROOT}"

mapfile -t OBJECT_SPECS < <("${PYTHON_BIN}" - "${OBJECT_CONFIG_JSON}" "${TARGET_CLASS}" <<'PY'
import json
import sys

config_path = sys.argv[1]
target = sys.argv[2].strip().lower()
payload = json.load(open(config_path, "r", encoding="utf-8"))
for item in payload["objects"]:
    target_class = item["target_class"].strip().lower()
    if target and target != target_class:
        continue
    print(f"{item['concept_id']}|{item['target_class']}|{item['safe_prompt']}")
PY
)

SELECTED_TARGETS=()

for SPEC in "${OBJECT_SPECS[@]}"; do
  IFS='|' read -r CONCEPT_ID TARGET_CLASS_NAME SAFE_PROMPT <<< "${SPEC}"
  SELECTED_TARGETS+=("${TARGET_CLASS_NAME}")
  GRAD_PATH="${GRAD_CACHE_DIR}/Concept_Object_${CONCEPT_ID}.pt"

  "${PYTHON_BIN}" "${ROOT_DIR}/train_dace.py" \
    --task single_imagenette \
    --model_id "${BASE_MODEL_ID}" \
    --concept_name "Concept_Object_${CONCEPT_ID}" \
    --target_concept "${TARGET_CLASS_NAME}" \
    --safe_prompt "${SAFE_PROMPT}" \
    --grad_path "${GRAD_PATH}" \
    --output_dir "${WEIGHTS_ROOT}" \
    --device "${DEVICE}" \
    --seed 42 \
    --deterministic
done

TARGET_CLASS_ARG="$(IFS=,; echo "${SELECTED_TARGETS[*]}")"

"${PYTHON_BIN}" "${ROOT_DIR}/evaluate_object_erasure.py" \
  --model_id "${BASE_MODEL_ID}" \
  --weights_root "${WEIGHTS_ROOT}" \
  --imagenette_prompt_csv "${IMAGENETTE_PROMPT_CSV}" \
  --coco_prompt_csv "${COCO_PROMPT_CSV}" \
  --coco_stats_path "${COCO_STATS_PATH}" \
  --python_bin "${PYTHON_BIN}" \
  --device "${DEVICE}" \
  --target_class "${TARGET_CLASS_ARG}" \
  --max_prompts_per_class "${MAX_PROMPTS_PER_CLASS}" \
  --output_root "${EVAL_ROOT}" \
  --run_tag "${RUN_TAG}"
