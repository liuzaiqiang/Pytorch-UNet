#!/usr/bin/env bash
set -euo pipefail
CHECKPOINT="${CHECKPOINT:-}"
[[ -n "$CHECKPOINT" && -s "$CHECKPOINT" ]] || { echo "Set CHECKPOINT to existing nonempty .pth" >&2; exit 1; }
CHECKPOINT="$(realpath -- "$CHECKPOINT")"
mode="${EVAL_SPLIT:-test}"
[[ "$mode" == test || "$mode" == val ]] || { echo "EVAL_SPLIT must be test or val" >&2; exit 1; }
args=(--device "${DEVICE:-cuda}" --checkpoint "$CHECKPOINT" --test-batch-size "${TEST_BATCH_SIZE:-1}" --save-png "${SAVE_PNG:-1}"
      --threshold "${THRESHOLD:-0.5}" --save-reference "${SAVE_REFERENCE:-1}" --save-probability "${SAVE_PROBABILITY:-0}" --smoke "${SMOKE_TEST:-0}" --max-test-cases "${MAX_TEST_CASES:-1}")
[[ -z "${IMG_SIZE:-}" ]] || args+=(--img-size "$IMG_SIZE")
[[ -z "${BILINEAR:-}" ]] || args+=(--bilinear "$BILINEAR")
[[ -z "${DATA_ROOT:-}" ]] || args+=(--data-root "$DATA_ROOT")
[[ -z "${DATASET_ROOT:-}" ]] || args+=(--dataset-root "$DATASET_ROOT")
[[ -z "${VAL_PATH:-}" ]] || args+=(--val-path "$VAL_PATH")
[[ -z "${TEST_PATH:-}" ]] || args+=(--test-path "$TEST_PATH")
[[ -z "${OUTPUT_ROOT:-}" ]] || args+=(--output-root "$OUTPUT_ROOT")
UNET_DATASET=colondb exec bash "$(dirname -- "${BASH_SOURCE[0]}")/_launch.sh" "$mode" "${args[@]}" "$@"
