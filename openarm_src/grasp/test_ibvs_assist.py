"""ibvs_assist 策略的小測試（不需要機器人 / 模型）：freeze_other_arm。

執行：PYTHONPATH=$HOME/lerobot pytest openarm_src/grasp/test_ibvs_assist.py
"""
from types import SimpleNamespace

from openarm_src.grasp.ibvs_assist import IbvsAssistStrategy


def _strategy(freeze: bool):
    st = IbvsAssistStrategy.__new__(IbvsAssistStrategy)
    st.config = SimpleNamespace(freeze_other_arm=freeze)
    st._servos = {"left": SimpleNamespace(active=False), "right": SimpleNamespace(active=False)}
    st._frozen = {}
    st._last_sent = {"left_joint_1.pos": 10.0, "left_gripper.pos": -40.0,
                     "right_joint_1.pos": -20.0, "right_gripper.pos": 0.0}
    st.softened = []
    st._soften_handback = st.softened.append
    return st


OBS = {"left_joint_1.pos": 9.0, "left_gripper.pos": -38.0, "right_joint_1.pos": -19.0, "right_gripper.pos": 1.0}


def test_other_arm_holds_last_command_then_resumes():
    st = _strategy(freeze=True)
    st._servos["right"].active = True                  # 右臂 IBVS 夾取中
    ov = {"right_joint_1.pos": -25.0}
    assert st._freeze_others(OBS, ov) is False
    assert ov["left_joint_1.pos"] == 10.0 and ov["left_gripper.pos"] == -40.0   # 左臂保持最後一次命令
    assert ov["right_joint_1.pos"] == -25.0                                      # 右臂照 IBVS
    st._last_sent["left_joint_1.pos"] = 99.0           # 停住期間 ACT 想動左臂：不影響保持的姿態
    ov = {}
    st._freeze_others(OBS, ov)
    assert ov["left_joint_1.pos"] == 10.0
    st._servos["right"].active = False                 # IBVS 結束：兩支交回 ACT
    ov = {}
    assert st._freeze_others(OBS, ov) is True          # 要清掉 ACT 動作佇列
    assert ov == {} and st._frozen == {} and st.softened == ["left"]


def test_no_freeze_by_default():
    st = _strategy(freeze=False)
    st._servos["right"].active = True
    ov = {}
    assert st._freeze_others(OBS, ov) is False and ov == {}


def test_frozen_arm_that_triggers_is_released_to_ibvs():
    st = _strategy(freeze=True)
    st._servos["right"].active = True
    st._freeze_others(OBS, {})
    st._servos["left"].active = True                   # 停住的左臂自己觸發 IBVS
    ov = {}
    st._freeze_others(OBS, ov)
    assert "left" not in st._frozen and "left_joint_1.pos" not in ov
