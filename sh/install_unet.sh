#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/_env.sh"
cd "$PROJECT_DIR"
if [[ "${UNET_INSTALL_WORKER:-0}" != 1 ]]; then
  mkdir -p logs
  log="$PROJECT_DIR/logs/install_unet_$(date +%Y%m%d_%H%M%S_%N)_$$.log"
  nohup bash sh/_supervisor.sh "$log.exit_code" env UNET_INSTALL_WORKER=1 bash sh/install_unet.sh >"$log" 2>&1 </dev/null &
  pid=$!
  printf '%s\n' "$pid" > "$log.pid"
  echo "INSTALL_PID=$pid LOG=$log"
  exit 0
fi
# 仅操作独立环境，CUDA11.8轮子适用于3090Ti，须满足驱动要求。
if [[ ! -x "$CONDA_ENV_PREFIX/bin/python" ]]; then
  conda create --yes --prefix "$CONDA_ENV_PREFIX" python=3.10 pip
fi
activate_unet
"$PYTHON_BIN" -m pip install --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu118}" torch==2.1.2 torchvision==0.16.2
"$PYTHON_BIN" -m pip install --index-url "${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}" -r requirements_medical.txt
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" - <<'PY'
import torch, numpy, scipy, h5py, matplotlib, PIL, thop, segmentation_mask_overlay
from unet import UNet
print("torch",torch.__version__,"cuda",torch.version.cuda,"available",torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable; inspect NVIDIA driver and device visibility")
m=UNet(1,9).cuda().eval()
with torch.no_grad():
    y=m(torch.zeros(1,1,224,224,device="cuda"))
assert y.shape==(1,9,224,224) and torch.isfinite(y).all()
print("GPU_FORWARD_PASS",torch.cuda.get_device_name(0))
PY
