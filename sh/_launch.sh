#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_env.sh"
activate_unet
cd "$PROJECT_DIR"
mode="$1"; shift
# 物理GPU编号在进程内映射为cuda:0。
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE:-0}"
export PYTHONUNBUFFERED=1
dataset="${UNET_DATASET:-synapse}"
case "$dataset" in
  synapse) module=medical.run ;;
  colondb) module=medical.colondb ;;
  *) echo "Unknown dataset $dataset" >&2; exit 1 ;;
esac
cmd=("$PYTHON_BIN" -u -X faulthandler -m "$module" "$mode" "$@")
mkdir -p logs
stamp="$(date +%Y%m%d_%H%M%S_%N)_$$"
log="$PROJECT_DIR/logs/${mode}_${dataset}_${stamp}.log"
status="$log.exit_code"
printf 'COMMAND:'; printf ' %q' "${cmd[@]}"; printf '\n'
echo "LOG=$log"
if [[ "${RUN_FOREGROUND:-0}" == 1 ]]; then
  bash sh/_supervisor.sh "$status" "${cmd[@]}" >"$log" 2>&1 &
  pid=$!
  printf '%s\n' "$pid" > "$log.pid"
  wait "$pid"
else
  nohup bash sh/_supervisor.sh "$status" "${cmd[@]}" >"$log" 2>&1 </dev/null &
  pid=$!
  printf '%s\n' "$pid" > "$log.pid"
  echo "PID=$pid EXIT_CODE_FILE=$status"
fi

