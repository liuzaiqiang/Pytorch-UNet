#!/usr/bin/env bash
set -euo pipefail
args=(--device "${DEVICE:-cuda}" --seed "${SEED:-2222}" --img-size "${IMG_SIZE:-352}" --batch-size "${BATCH_SIZE:-4}"
      --threshold "${THRESHOLD:-0.5}" --test-batch-size "${VAL_BATCH_SIZE:-${TEST_BATCH_SIZE:-1}}" --epochs "${MAX_EPOCHS:-200}"
      --lr "${BASE_LR:-0.0001}" --weight-decay "${WEIGHT_DECAY:-0.0001}"
      --clip "${GRADIENT_CLIPPING:-${CLIP:-0.5}}" --num-workers "${NUM_WORKERS:-0}"
      --bilinear "${BILINEAR:-0}" --amp "${USE_AMP:-${AMP:-0}}" --augmentation "${AUGMENTATION:-${USE_AUGMENTATION:-1}}"
      --multiscale "${MULTISCALE:-${USE_MULTI_SCALE_TRAINING:-1}}" --scheduler "${SCHEDULER:-constant}" --eta-min "${ETA_MIN:-0.000001}"
      --top-n-enabled "${TOP_N_ENABLED:-1}" --top-n "${TOP_N_SIZE:-5}" --top-n-threshold "${TOP_N_THRESHOLD:-75}"
      --save-last "${SAVE_LAST:-1}" --smoke "${SMOKE_TEST:-0}"
      --max-train-batches "${MAX_TRAIN_BATCHES:-2}" --max-test-cases "${MAX_TEST_CASES:-1}")
[[ -z "${DATA_ROOT:-}" ]] || args+=(--data-root "$DATA_ROOT")
[[ -z "${DATASET_ROOT:-}" ]] || args+=(--dataset-root "$DATASET_ROOT")
[[ -z "${TRAIN_PATH:-}" ]] || args+=(--train-path "$TRAIN_PATH")
[[ -z "${VAL_PATH:-}" ]] || args+=(--val-path "$VAL_PATH")
[[ -z "${TEST_PATH:-}" ]] || args+=(--test-path "$TEST_PATH")
[[ -z "${OUTPUT_ROOT:-}" ]] || args+=(--output-root "$OUTPUT_ROOT")
UNET_DATASET=colondb exec bash "$(dirname -- "${BASH_SOURCE[0]}")/_launch.sh" train "${args[@]}" "$@"
