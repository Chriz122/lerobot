#!/usr/bin/env bash
# One right-hand pick, lift, EGO-left transfer and release in the same rollout.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  bash "${BASH_SOURCE[0]}" "$@"
  return $?
fi
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
case "${1:-}" in
  --help|-h)
    printf '%s\n' 'place.sh [--check]  |  place.sh [rollout options]' \
      '預設會連線及歸位。從空爪開始，按提示抓取、抬升、向畫面左方移動 22 cm、下降 3.5 cm 鬆爪。' \
      '--check 僅檢查本機模型及設定，不連接手臂或相機。'
    exit 0 ;;
  --check)
    cd "$here/../.."
    bash -n "$here/rollout.sh"
    test -r "${OPENARM_URDF:?請先設定 OPENARM_URDF}"
    for path in "$HOME/models/act_openarm_v3/200000/pretrained_model/config.json" \
                "$HOME/models/act_openarm_v3/200000/pretrained_model/model.safetensors" \
                "$HOME/models/yoloe/yoloe-26s-seg.pt"; do
      [[ -s "$path" ]] || { echo "缺少檔案 $path" >&2; exit 1; }
    done
    set +u
    if [[ -n "${CONDA_EXE:-}" && -f "${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh" ]]; then
      source "${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh"
    else
      source "$(conda info --base)/etc/profile.d/conda.sh"
    fi
    conda activate "${CONDA_ENV:-lerobot}"
    python -c '
import os
from openarm_src.grasp.fixed_place import FixedPath
import numpy as np
from openarm_src.grasp.kinematics import ArmModel
from openarm_src.grasp.pinn import Stable13
model = ArmModel("right")
Stable13(int(os.getenv("PINN_SEED", "124")))
q = model.deg_to_q(np.array([-35., 0., 0., 100., 0., 0., 25.]))
FixedPath(model, q, q)
print("放置腳本離線檢查通過，未連接硬體。")'
    exit 0 ;;
esac
echo "固定行程：抬升後向 EGO 畫面左側（基座 +Y）220 mm，再下降 35 mm 鬆爪。提早確認接觸也會鬆爪。請先確認路徑及落點。"
exec bash "$here/rollout.sh" --strategy.place_once=true "$@"
