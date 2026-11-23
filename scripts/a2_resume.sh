#!/usr/bin/env bash
# VESSL Cloud: run after creating OR resuming a workspace (Pause clears local disk + installed packages).
# Keeps the repo/runs/weights on the persistent volume (/shared) and copies OCELOT to fast local disk (/tmp).
#   bash scripts/a2_resume.sh            (data source: /shared/ocelot, override with OCELOT_SRC=...)
# Works with the team env (Python 3.10 + torch 2.5.1) and with newer PyTorch images (e.g. torch 2.9 / CUDA 13):
# the image's own torch is kept; only missing packages are added (no numpy downgrade).
set -e
cd "$(dirname "$0")/.."

# 1) torch with CUDA: keep the image's torch if it sees a GPU, otherwise install the team version
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
fi

# 2) torchvision matching the installed torch (torch 2.X.Y <-> torchvision 0.(X+15).Y)
if ! python -c "import torchvision" 2>/dev/null; then
  read -r TV CU <<< "$(python -c "
import torch
mj, mn, pt = (torch.__version__.split('+')[0].split('.') + ['0'])[:3]
print(f'0.{int(mn) + 15}.{pt}', 'cu' + (torch.version.cuda or '').replace('.', ''))")"
  echo "installing torchvision==$TV ($CU) for torch $(python -c 'import torch; print(torch.__version__)')"
  pip install -q --no-deps "torchvision==$TV" --index-url "https://download.pytorch.org/whl/$CU" \
    || pip install -q --no-deps "torchvision==$TV"
fi

# 3) other packages
if python -c "import sys, torch; sys.exit(0 if sys.version_info[:2] == (3, 10) and torch.__version__.startswith('2.5.1') else 1)"; then
  grep -v -E "^(torch|torchvision)==" requirements.txt > /tmp/a2_req.txt     # team env: exact pins
  pip install -q -r /tmp/a2_req.txt
else
  pip install -q scipy scikit-image pandas pyyaml matplotlib pillow pytest   # newer image: what the code imports
fi

# 4) data (first time only on the persistent volume) -> local disk
SRC=${OCELOT_SRC:-/shared/ocelot}
if [ ! -d "$SRC/ocelot2023_v1.0.1" ]; then
  python scripts/download_data.py --out "$SRC"
fi
mkdir -p /tmp/ocelot
[ -d /tmp/ocelot/ocelot2023_v1.0.1 ] || cp -r "$SRC/ocelot2023_v1.0.1" /tmp/ocelot/
ln -sfn /tmp/ocelot data
[ -f weights/bt_rn50_ep200.torch ] || python scripts/download_weights.py --keys BT

python -c "import sys, torch, torchvision, numpy, skimage; print('python', sys.version.split()[0], '| torch', torch.__version__, '| torchvision', torchvision.__version__, '| numpy', numpy.__version__, '| skimage', skimage.__version__, '| GPUs', torch.cuda.device_count())"
echo "data -> $(readlink -f data)"; ls data/ocelot2023_v1.0.1/ocelot2023_v1.0.1
