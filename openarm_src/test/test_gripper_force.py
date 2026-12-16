"""Monitor OpenArm gripper motor position and torque over CAN.

python -m openarm_src.test.test_gripper_force --arm-port can0 --side right
Add --leader-port can3 to control the follower gripper from the leader.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time

# 確保專案根目錄在 sys.path 中 (相對於 openarm_src/test/ 向上兩層)
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openarm_src.utils.can_mgr import can_setup_and_check
from openarm_src.utils.config import GRIPPER
from openarm_src.utils.safety import final_safety_net, register_arm, safe_disable, unregister_arm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("gripper_test")


def create_leader_arm(leader_port: str, side: str = "right"):
    """連線 OpenArm 單臂 Leader。"""
    from lerobot.teleoperators.openarm_leader import OpenArmLeader, OpenArmLeaderConfig

    cfg = OpenArmLeaderConfig(
        port=leader_port,
        id=f"openarm_{side}_leader",
    )
    leader = OpenArmLeader(cfg)
    logger.info("[Robot] 正在連線至 Leader 主臂 (%s, port=%s)...", side, leader_port)
    leader.connect()
    register_arm(leader)
    logger.info("[Robot] Leader 主臂連線成功！")
    return leader


def create_follower_arm(arm_port: str, side: str = "right"):
    """連線 OpenArm 單臂 Follower。"""
    from lerobot.robots.openarm_follower import OpenArmFollower, OpenArmFollowerConfig

    cfg = OpenArmFollowerConfig(
        port=arm_port,
        side=side,
        id=f"openarm_{side}_follower",
    )
    arm = OpenArmFollower(cfg)
    logger.info("[Robot] 正在連線至機械手臂 (%s, port=%s)...", side, arm_port)
    arm.connect()
    register_arm(arm)
    logger.info("[Robot] 手臂連線成功！")
    return arm


def run_monitor_mode(arm, leader=None) -> None:
    """Display motor feedback until interrupted."""
    print("監看夾爪角度與馬達力矩，按 Ctrl+C 結束測試。")
    try:
        while True:
            parts = []

            # 1. 若有連接 Leader，將 Leader 夾爪動作即時下發給 Follower
            if leader is not None:
                try:
                    leader_act = leader.get_action()
                    g_cmd = leader_act.get("gripper.pos", 0.0)
                    arm.send_action({"gripper.pos": g_cmd})
                    parts.append(f"Leader目標: {g_cmd:5.1f}°")
                except Exception as e:
                    parts.append(f"[Leader控制錯誤: {e}]")

            # 2. 讀取 Follower 夾爪馬達的實際位置與回傳力矩
            try:
                # 使用 sync_read 獲取即時狀態
                states = arm.bus._last_known_states if leader is not None else arm.bus.sync_read_all_states([GRIPPER])
                g_state = states.get(GRIPPER, {})
                pos = g_state.get("position", 0.0)
                torque = g_state.get("torque", 0.0)
                parts.append(f"從臂夾爪: {pos:5.1f}° | 力矩: {torque:6.3f} Nm")
            except Exception as e:
                parts.append(f"[馬達讀取錯誤: {e}]")

            print("\r" + " | ".join(parts), end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n\n已結束監控模式。")


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenArm 夾爪馬達角度與力矩監控")
    parser.add_argument("--arm-port", default="can0", help="Follower 從臂 CAN 通訊埠 (如 can0, can1)")
    parser.add_argument("--leader-port", default=None, help="Leader 主臂 CAN 通訊埠 (如 can2, can3；若指定則啟用 Leader 遙控)")
    parser.add_argument("--side", default="right", choices=["left", "right"], help="測試左臂或右臂，預設 right")
    # Keep existing motor-only commands working.
    parser.add_argument("--mode", choices=["monitor"], help=argparse.SUPPRESS)
    parser.add_argument("--source", choices=["motor"], help=argparse.SUPPRESS)
    args = parser.parse_args()

    arm = None
    leader = None
    try:
        # 確保 CAN 介面已啟動 (自動執行 lerobot-setup-can 邏輯)
        try:
            can_setup_and_check()
        except Exception as e:
            logger.debug("can_setup_and_check: %s", e)

        # 連線 Follower
        arm = create_follower_arm(arm_port=args.arm_port, side=args.side)

        # 若有指定 --leader-port，連線 Leader
        if args.leader_port:
            leader = create_leader_arm(leader_port=args.leader_port, side=args.side)

        run_monitor_mode(arm, leader)
    except Exception as e:
        logger.error("[Main] 執行發生錯誤: %s", e, exc_info=True)
    finally:
        if leader:
            try:
                safe_disable(leader)
                leader.disconnect()
            except Exception:
                pass
            unregister_arm(leader)
        if arm:
            try:
                safe_disable(arm)
                arm.disconnect()
            except Exception:
                pass
            unregister_arm(arm)
        final_safety_net()


if __name__ == "__main__":
    main()

