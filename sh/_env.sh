#!/usr/bin/env bash
# 自动寻找真实项目路径和当前服务器的Conda，允许显式覆盖。
PROJECT_DIR="$(cd -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")/.." && pwd -P)"
CONDA_BASE="${CONDA_BASE:-}"
if [[ -z "$CONDA_BASE" ]]; then
  CONDA_BASE="$(conda info --base 2>/dev/null)" || { echo "Set CONDA_BASE to existing Conda root" >&2; return 1; }
fi
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-$CONDA_BASE/envs/unet}"
[[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]] || { echo "Invalid CONDA_BASE=$CONDA_BASE" >&2; return 1; }
set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
set -u
export CONDA_BASE CONDA_ENV_PREFIX
activate_unet() {
  [[ -x "$CONDA_ENV_PREFIX/bin/python" ]] || { echo "Missing environment: $CONDA_ENV_PREFIX; run install_unet.sh" >&2; return 1; }
  set +u
  conda activate "$CONDA_ENV_PREFIX"
  set -u
  PYTHON_BIN="$CONDA_ENV_PREFIX/bin/python"
  export PYTHON_BIN
  echo "CONDA_BASE=$CONDA_BASE CONDA_ENV_PREFIX=$CONDA_ENV_PREFIX PYTHON=$PYTHON_BIN"
}
