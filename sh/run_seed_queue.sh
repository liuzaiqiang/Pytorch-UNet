#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_env.sh"
cd "$PROJECT_DIR"
[[ "$#" -ge 2 && ( "$1" == synapse || "$1" == colondb || "$1" == ColonDB || "$1" == CVC-ColonDB ) ]] || { echo "Usage: $0 {synapse|colondb} SEED [SEED ...]" >&2; exit 1; }
dataset="$1"
case "$dataset" in ColonDB|CVC-ColonDB) dataset=colondb ;; esac
shift
for seed in "$@"; do [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed $seed" >&2; exit 1; }; done
if [[ "${UNET_QUEUE_WORKER:-0}" != 1 ]]; then
  mkdir -p logs
  log="$PROJECT_DIR/logs/queue_${dataset}_$(date +%Y%m%d_%H%M%S_%N)_$$.log"
  nohup bash sh/_supervisor.sh "$log.exit_code" env UNET_QUEUE_WORKER=1 bash sh/run_seed_queue.sh "$dataset" "$@" >"$log" 2>&1 </dev/null &
  pid=$!
  printf '%s\n' "$pid" > "$log.pid"
  echo "QUEUE_PID=$pid LOG=$log"
  exit 0
fi
# 串行等待真实退出，允许重复种子；失败时停止队列。
for seed in "$@"; do
  echo "QUEUE_START seed=$seed $(date -Is)"
  SEED="$seed" RUN_FOREGROUND=1 bash "sh/start_train_${dataset}.sh"
  echo "QUEUE_DONE seed=$seed $(date -Is)"
done

