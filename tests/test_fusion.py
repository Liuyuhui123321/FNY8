"""WBF 融合与 IoU 工具测试（不加载检测权重）。"""
import pytest

from src.inference.fusion import _iou_matrix, fuse_detections


def test_iou_matrix_known_values():
    a = [[0, 0, 10, 10]]
    b = [[0, 0, 10, 10], [5, 5, 15, 15], [10, 10, 20, 20]]
    iou = _iou_matrix(__import__('numpy').array(a, float), __import__('numpy').array(b, float))
    assert iou.shape == (1, 3)
    assert iou[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert iou[0, 1] == pytest.approx(25 / 175, abs=1e-6)
    assert iou[0, 2] == pytest.approx(0.0, abs=1e-6)


def test_fuse_merges_overlapping_same_class():
    from src.inference.predictor import Detection
    dets = [Detection('apple', 0.9, (10, 10, 100, 100), 0),
            Detection('apple', 0.7, (12, 12, 102, 102), 0),
            Detection('apple', 0.5, (300, 300, 400, 400), 0)]
    out = fuse_detections(dets, iou_thr=0.55)
    assert len(out) == 2
    merged = [d for d in out if d.xyxy[0] < 50][0]
    # 置信度加权平均：x1 = (0.9*10+0.7*12)/1.6 = 10.875
    assert merged.xyxy[0] == pytest.approx(10.875, abs=1e-3)
    assert merged.conf == pytest.approx(0.8, abs=1e-6)


def test_fuse_keeps_classes_separate():
    from src.inference.predictor import Detection
    dets = [Detection('apple', 0.9, (10, 10, 100, 100), 0),
            Detection('orange', 0.9, (10, 10, 100, 100), 3)]
    out = fuse_detections(dets)
    assert len(out) == 2
    assert {d.cls for d in out} == {'apple', 'orange'}


def test_fuse_empty_and_single():
    assert fuse_detections([]) == []
    from src.inference.predictor import Detection
    d = Detection('grape', 0.6, (1, 1, 50, 50), 2)
    assert len(fuse_detections([d])) == 1