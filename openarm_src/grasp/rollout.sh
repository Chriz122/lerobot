#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
exec conda run --no-capture-output -n "${CONDA_ENV:-lerobot}" python -m openarm_src.rollout_home \
  --strategy.type=ibvs_assist --strategy.detector=yoloe \
  --strategy.yoloe_model="$HOME/models/yoloe/yoloe-26s-seg.pt" \
  --strategy.arms=left,right --strategy.observe_only="${OBSERVE_ONLY:-false}" \
  --strategy.freeze_other_arm=false \
  --policy.path="$HOME/models/act_openarm_v3/200000/pretrained_model" \
  --robot.type=bi_openarm_follower --robot.id=bi_follower \
  --robot.left_arm_config.port=can1 --robot.left_arm_config.side=left \
  --robot.right_arm_config.port=can0 --robot.right_arm_config.side=right \
  --robot.cameras='{
    "ego":{"type":"intelrealsense","serial_number_or_name":"239222300027","width":640,"height":480,"fps":30},
    "wrist_left":{"type":"intelrealsense","serial_number_or_name":"353322271140","width":424,"height":240,"fps":30},
    "wrist_right":{"type":"intelrealsense","serial_number_or_name":"353322271542","width":424,"height":240,"fps":30}
  }' --task="Put the bottles on the tray." --fps=30 --duration=45 --device=cuda "$@"
