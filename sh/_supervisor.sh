#!/usr/bin/env bash
# 保存真实子进程退出码，区别成功、错误和进程仍在运行。
set -uo pipefail
status="$1"
shift
"$@"
rc=$?
printf '%s\n' "$rc" > "$status.tmp"
mv -f -- "$status.tmp" "$status"
printf '[TASK_EXIT_CODE] %s\n' "$rc"
exit "$rc"
