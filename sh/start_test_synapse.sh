#!/usr/bin/env bash
set -euo pipefail
# 只指定权重、GPU及输出开关；模型参数从同目录config.json恢复。
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CHECKPOINT="${CHECKPOINT:-}"
# 1输出EMCAD同款染色图；0仍保留无损体数据及代表性错误图。
SAVE_PNG="${SAVE_PNG:-1}"
# 是否额外保存逐切片网络原始网格概率图。
SAVE_PROBABILITY="${SAVE_PROBABILITY:-0}"
SMOKE_TEST="${SMOKE_TEST:-0}"
MAX_TEST_CASES="${MAX_TEST_CASES:-1}"
[[ -n "$CHECKPOINT" && -s "$CHECKPOINT" ]] || { echo "Set CHECKPOINT to existing nonempty .pth" >&2; exit 1; }
CHECKPOINT="$(realpath -- "$CHECKPOINT")"
[[ -s "$(dirname -- "$CHECKPOINT")/config.json" ]] || { echo "Missing training config.json beside checkpoint" >&2; exit 1; }
args=(--checkpoint "$CHECKPOINT" --save-png "$SAVE_PNG" --save-probability "$SAVE_PROBABILITY" --smoke "$SMOKE_TEST" --max-test-cases "$MAX_TEST_CASES")
[[ -z "${DATA_ROOT:-}" ]] || args+=(--data-root "$DATA_ROOT")
[[ -z "${ROOT_PATH:-}" ]] || args+=(--train-path "$ROOT_PATH")
[[ -z "${VOLUME_PATH:-}" ]] || args+=(--volume-path "$VOLUME_PATH")
[[ -z "${LIST_DIR:-}" ]] || args+=(--list-dir "$LIST_DIR")
export CUDA_DEVICE
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/_launch.sh" test "${args[@]}" "$@"
