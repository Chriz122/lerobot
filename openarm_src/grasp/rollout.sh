#!/usr/bin/env bash
# 即使用 source 啟動，也只在子行程切換目錄、啟用環境和執行 rollout。
if [ "${BASH_SOURCE:-$0}" != "$0" ]; then
  bash "$BASH_SOURCE" "$@"
  return $?
fi
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

set -e
mode_arg="${1:-}"
pinn_seed="${PINN_SEED:-124}"
pinn_shadow="${PINN_SHADOW:-false}"
case "${mode_arg,,}" in
  pinn)
    if [[ "$pinn_seed" == 0 ]]; then pinn_seed=124; fi
    shift
    ;;
  ibvs)
    pinn_seed=0
    pinn_shadow=false
    shift
    ;;
  ''|-*) ;;  # 原有 rollout 選項直接傳給 Python。
  *)
    printf '未知模式 %s。用法：bash openarm_src/grasp/rollout.sh [pinn|ibvs] [rollout 選項]\n' "$mode_arg" >&2
    exit 2
    ;;
esac
cd "$(dirname "$0")/../.."
if [[ -n "${CONDA_EXE:-}" && -f "${CONDA_EXE%/bin/conda}/etc/profile.d/conda.sh" ]]; then
  conda_base="${CONDA_EXE%/bin/conda}"
else
  conda_base="$(conda info --base)"
fi
source "$conda_base/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-lerobot}"
set -u
# 讓 Python 直接收到 Ctrl+C，等歸位與斷線完成後回到原終端。
unset PYTHONINSPECT
# Keep torque feedback and the delivered gripper angle in the same units.
export OPENARM_GRIPPER_SCALE=1.0
exec python -m openarm_src.rollout_home \
  --strategy.home_after_place=true \
  --strategy.type=ibvs_assist --strategy.detector=yoloe \
  --strategy.pinn_seed="$pinn_seed" --strategy.pinn_shadow="$pinn_shadow" \
  --strategy.yoloe_model="$HOME/models/yoloe/yoloe-26s-seg.pt" \
  --strategy.arms=left,right --strategy.auto_dual_arm=true --strategy.observe_only="${OBSERVE_ONLY:-false}" \
  --strategy.freeze_other_arm=false --strategy.tray_place=true --strategy.preopen=true --strategy.contact_grip=true \
  --policy.path="$HOME/models/act_openarm_v3/200000/pretrained_model" \
  --robot.type=bi_openarm_follower --robot.id=bi_follower \
  --robot.left_arm_config.port=can1 --robot.left_arm_config.side=left \
  --robot.right_arm_config.port=can0 --robot.right_arm_config.side=right \
  --robot.cameras='{
    "ego":{"type":"intelrealsense","serial_number_or_name":"239222300027","width":640,"height":480,"fps":30},
    "wrist_left":{"type":"intelrealsense","serial_number_or_name":"353322271140","width":424,"height":240,"fps":30},
    "wrist_right":{"type":"intelrealsense","serial_number_or_name":"353322271542","width":424,"height":240,"fps":30}
  }' --task="Put the bottles on the tray." --fps=30 --duration=90 --device=cuda "$@"
