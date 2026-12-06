#!/usr/bin/env bash
set -euo pipefail
# 物理GPU编号；可通过命令行环境变量覆盖所有下列默认值。
CUDA_DEVICE="${CUDA_DEVICE:-0}"
# 随机种子控制初始化、增强和数据顺序。
SEED="${SEED:-2222}"
# Synapse适配的输入大小，不是原论文Carvana参数。
IMG_SIZE="${IMG_SIZE:-224}"
# 保守初始批量；显存需求须实测。
BATCH_SIZE="${BATCH_SIZE:-4}"
# 适配任务训练预算；原仓库Carvana默认5轮。
MAX_EPOCHS="${MAX_EPOCHS:-150}"
# 沿用milesial RMSprop初始学习率。
BASE_LR="${BASE_LR:-0.00001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.00000001}"
MOMENTUM="${MOMENTUM:-0.999}"
GRADIENT_CLIPPING="${GRADIENT_CLIPPING:-1.0}"
# 默认主进程读取，减少共享内存风险。
NUM_WORKERS="${NUM_WORKERS:-0}"
# 0转置卷积（上游默认），1双线性变体。
BILINEAR="${BILINEAR:-0}"
# 0 FP32，1 CUDA AMP。
USE_AMP="${USE_AMP:-0}"
# TopN开关、榜单容量、百分数门槛。
SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}"
SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-5}"
SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-75}"
# 是否额外保存最后一轮完整评价的权重。
SAVE_LAST="${SAVE_LAST:-1}"
# 冒烟模式隔离结果并限制训练步数、测试病例。
SMOKE_TEST="${SMOKE_TEST:-0}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-2}"
MAX_TEST_CASES="${MAX_TEST_CASES:-1}"
args=(--seed "$SEED" --img-size "$IMG_SIZE" --batch-size "$BATCH_SIZE" --epochs "$MAX_EPOCHS"
      --lr "$BASE_LR" --weight-decay "$WEIGHT_DECAY" --momentum "$MOMENTUM" --gradient-clipping "$GRADIENT_CLIPPING" --num-workers "$NUM_WORKERS" --bilinear "$BILINEAR" --amp "$USE_AMP"
      --top-n-enabled "$SYNAPSE_TOPK_ENABLED" --top-n "$SYNAPSE_TOPK_SIZE" --top-n-threshold "$SYNAPSE_TOPK_DICE_THRESHOLD"
      --save-last "$SAVE_LAST" --smoke "$SMOKE_TEST" --max-train-batches "$MAX_TRAIN_BATCHES" --max-test-cases "$MAX_TEST_CASES")
# 未指定时默认项目上四级data；不修改共享数据。
[[ -z "${DATA_ROOT:-}" ]] || args+=(--data-root "$DATA_ROOT")
[[ -z "${ROOT_PATH:-}" ]] || args+=(--train-path "$ROOT_PATH")
[[ -z "${VOLUME_PATH:-}" ]] || args+=(--volume-path "$VOLUME_PATH")
[[ -z "${LIST_DIR:-}" ]] || args+=(--list-dir "$LIST_DIR")
[[ -z "${OUTPUT_ROOT:-}" ]] || args+=(--output-root "$OUTPUT_ROOT")
export CUDA_DEVICE
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/_launch.sh" train "${args[@]}" "$@"
