"""偵測後處理的單元測試（不需 GPU / 模型）：merge_duplicate_boxes、遮罩深度（YOLOE-seg）、遮罩跨行程傳送。

執行：PYTHONPATH=$HOME/lerobot pytest openarm_src/grasp/test_detector.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openarm_src.grasp.detector import (
    Box,
    Detection,
    _pack_mask,
    _unpack_mask,
    box_depth_m,
    make_detector,
    merge_duplicate_boxes,
)


def test_sam31_keeps_camera_queries_and_aligned_masks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = tmp_path / "sam3.1_multiplex.pt"
    weights.touch()
    prompts: list[list[str]] = []

    class Boxes:
        def __init__(self, coordinates: list[list[int]]) -> None:
            self.xyxy = torch.tensor(coordinates)
            self.conf = torch.full((len(coordinates),), 0.9)
            self.cls = torch.arange(len(coordinates))

        def __len__(self) -> int:
            return len(self.xyxy)

    class Predictor:
        def __init__(self, overrides: dict) -> None:
            assert overrides["model"] == str(weights)
            assert overrides["conf"] == 0.2
            assert overrides["imgsz"] == 644

        def __call__(self, *, source: np.ndarray, text: list[str]) -> list[SimpleNamespace]:
            prompts.append(text)
            assert source[0, 0].tolist() == [30, 20, 10]
            mask = torch.zeros((len(text), *source.shape[:2]), dtype=torch.bool)
            mask[0, 1:6, 1:5] = True
            boxes = [[1, 1, 5, 6]]
            if len(text) == 2:
                mask[1, 1:6, 7:11] = True
                boxes.append([7, 1, 11, 6])
            return [SimpleNamespace(boxes=Boxes(boxes), masks=SimpleNamespace(data=mask))]

    monkeypatch.setitem(sys.modules, "ultralytics.models.sam", SimpleNamespace(SAM3SemanticPredictor=Predictor))
    detector = make_detector("sam3.1", {"left": ["blue bottle", "bottle"], "right": "cola bottle"}, 0.2, str(weights))
    left = np.full((8, 12, 3), [10, 20, 30], dtype=np.uint8)
    right = np.full((10, 14, 3), [10, 20, 30], dtype=np.uint8)
    results = detector.detect({"left": left, "right": right})

    assert prompts == [["blue bottle", "bottle"], ["cola bottle"]]
    assert [box.label for box in results["left"]] == [0, 1]
    assert [box.label for box in results["right"]] == [0]
    left_mask = results["left"][1].mask
    right_mask = results["right"][0].mask
    assert left_mask is not None and left_mask.shape == (8, 12)
    assert left_mask[2, 8]
    assert right_mask is not None and right_mask.shape == (10, 14)


def test_overlapping_duplicates_keep_highest_score():
    out = merge_duplicate_boxes([Box(100, 20, 160, 230, 0.30), Box(102, 25, 162, 232, 0.45)])
    assert len(out) == 1 and out[0].score == 0.45


def test_partial_box_inside_full_bottle_keeps_full_box():
    """只框到標籤的小框分數較高：保留完整的瓶子框（分數取兩者較高者）。"""
    full = Box(100, 10, 160, 239, 0.30)
    label = Box(105, 100, 155, 160, 0.40)
    out = merge_duplicate_boxes([full, label])
    assert len(out) == 1
    assert (out[0].x0, out[0].y0, out[0].x1, out[0].y1) == (100, 10, 160, 239)
    assert out[0].score == 0.40


def test_low_score_big_box_does_not_swallow_bottle():
    """大框分數不到小框一半：多半是誤框，留小框。"""
    big = Box(50, 0, 250, 239, 0.12)
    bottle = Box(100, 20, 160, 230, 0.40)
    out = merge_duplicate_boxes([big, bottle])
    assert len(out) == 1 and (out[0].x0, out[0].x1) == (100, 160)


def test_specific_label_survives_merge():
    """同一支瓶子有一部分被認成指定的瓶子（label 0）：合併後的框也是 label 0。"""
    full = Box(100, 10, 160, 239, 0.35, label=1)
    logo = Box(110, 90, 150, 150, 0.30, label=0)
    out = merge_duplicate_boxes([full, logo])
    assert len(out) == 1 and out[0].label == 0 and out[0].x0 == 100


def test_two_side_by_side_bottles_not_merged_by_group_box():
    """框到並排兩支瓶子的大框被丟掉，兩支瓶子各自保留。"""
    a = Box(60, 20, 120, 230, 0.35)
    b = Box(200, 20, 260, 230, 0.30)
    group = Box(55, 15, 265, 235, 0.40)
    out = merge_duplicate_boxes([a, b, group])
    assert sorted((o.x0, o.x1) for o in out) == [(60, 120), (200, 260)]


def test_cap_and_label_of_same_bottle_do_not_drop_full_box():
    """瓶蓋框、標籤框上下排、互不重疊：仍是同一支瓶子，保留完整框。"""
    full = Box(100, 10, 160, 239, 0.30)
    cap = Box(115, 10, 145, 50, 0.20)
    label = Box(102, 110, 158, 170, 0.28)
    out = merge_duplicate_boxes([full, cap, label])
    assert len(out) == 1 and (out[0].y0, out[0].y1) == (10, 239)


def test_separate_bottles_untouched():
    a = Box(10, 20, 70, 230, 0.3)
    b = Box(300, 20, 360, 230, 0.2)
    assert len(merge_duplicate_boxes([a, b])) == 2


H, W = 240, 424


def _bottle_scene():
    """瓶子（深度 0.15 m）只佔框的左半，右半是後方桌面（0.40 m），框中央區域兩者各半。"""
    depth = np.full((H, W), 0.40, np.float32)
    mask = np.zeros((H, W), bool)
    mask[40:200, 150:212] = True
    depth[mask] = 0.15
    return depth, mask


def test_mask_depth_ignores_background():
    depth, mask = _bottle_scene()
    det = Detection("wrist_left", 1, 0.0, [], depth, (H, W))
    plain = Box(150, 40, 274, 200, 0.5)                    # OWLv2：框中央一半是背景
    seg = Box(150, 40, 274, 200, 0.5, mask=mask)           # YOLOE-seg：只取瓶子像素
    assert box_depth_m(det, seg) == np.float32(0.15)
    assert box_depth_m(det, plain) > 0.2                   # 背景混進來，中位數被拉遠


def test_mask_depth_falls_back_to_whole_mask():
    depth, mask = _bottle_scene()
    det = Detection("wrist_left", 1, 0.0, [], depth, (H, W))
    off = np.zeros((H, W), bool)
    off[40:200, 150:160] = True                            # 瓶子像素不在框中央
    depth[off] = 0.16
    box = Box(150, 40, 274, 200, 0.5, mask=off)
    assert box_depth_m(det, box) == np.float32(0.16)


def test_merge_keeps_mask_and_specific_label():
    _, mask = _bottle_scene()
    generic = Box(150, 40, 274, 200, 0.8, label=1, mask=mask)     # 一般 bottle，分數高，有遮罩
    specific = Box(152, 42, 272, 198, 0.3, label=0)               # 指定瓶子，同一支
    out = merge_duplicate_boxes([generic, specific])
    assert len(out) == 1
    assert out[0].label == 0 and out[0].score == 0.8
    assert out[0].mask is mask


def test_mask_roundtrip_through_pipe():
    _, mask = _bottle_scene()
    assert _unpack_mask(_pack_mask(None)) is None
    back = _unpack_mask(_pack_mask(mask))
    assert back.dtype == bool and np.array_equal(back, mask)


def test_sam_returns_one_wrist_at_a_time_and_refreshes_pending_frames() -> None:
    import threading

    from openarm_src.grasp.detector import AsyncDetector

    detector = AsyncDetector.__new__(AsyncDetector)
    detector.backend = "sam3.1"
    detector._lock = threading.Lock()
    detector._wake = threading.Event()
    detector._pending = {}
    detector._frame_ids = {}
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    detector.submit("left", image, None)
    detector.submit("right", image, None)
    detector._wake.clear()
    assert list(detector._take_batch()) == ["left"]
    assert detector._wake.is_set()
    detector.submit("left", image, None)
    detector.submit("right", image, None, captured_at=42.0)
    batch = detector._take_batch()
    assert list(batch) == ["right"]
    assert batch["right"].t == 42.0
    assert list(detector._take_batch()) == ["left"]
