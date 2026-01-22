# Orion hybrid
## install torchvision with customized torch
```bash
/home/$USER/PNP/.venv/bin/python -m pip uninstall torchvision -y #卸载现有的 torchvision
export PYTHONPATH=/home/$(whoami)/PNP/GPU-FHE:$PYTHONPATH   

pip install --no-deps --no-binary :all: --no-build-isolation \ "git+ssh://git@github.com/pytorch/vision.git@nightly#egg=torchvision"

```
triton-nightly error
```
pip uninstall -y triton pytorch-triton torchtriton
PYV=$(python - <<'PY'
import torch, json, sys
cuda = getattr(torch.version, "cuda", None)
hip  = getattr(torch.version, "hip",  None)
arch = "cpu"
if cuda: arch = "cu" + "".join(cuda.split(".")[:2])  # e.g. '12.1' -> 'cu121'
elif hip: arch = "rocm" + hip.split(".")[0]          # e.g. '6.0.2' -> 'rocm6'
print(json.dumps({"arch":arch, "torch": torch.__version__, "cuda": cuda, "hip": hip}))
PY
)

ARCH=$(python - <<PY
import json,sys; d=json.loads('''$PYV'''); print(d["arch"])
PY
)

# 2) 选择 PyTorch 官方轮子源
#    CPU: cpu
#    CUDA: cu118/cu121/cu124/cu126（自动匹配上面识别到的）
#    ROCm: rocm6 / rocm6.1 等
BASE=https://download.pytorch.org/whl
case "$ARCH" in
  cpu)   IDX="$BASE/cpu" ;;
  cu*)   IDX="$BASE/$ARCH" ;;
  rocm*) IDX="$BASE/$ARCH" ;;
  *)     IDX="$BASE" ;;
esac
echo ">>> Using index: $IDX"

# 3) 只安装与当前 torch 匹配的 pytorch-triton（关键！）
pip install --index-url "$IDX" --upgrade --force-reinstall pytorch-triton

# 4) 验证是否拥有 triton_key
python - <<'PY'
import importlib
import triton
from triton.compiler import compiler as C
print("triton path:", triton.__file__)
print("has triton_key:", hasattr(C, "triton_key"))
PY
```
## Run the examples with openfhe

```
cd examples/
python3 my_resnet.py
```