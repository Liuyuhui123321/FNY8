"""尺度恢复测试：ArUco 检测精度、倾角/距离估计、深度尺度传递、手动回退。"""
import numpy as np
import pytest

from src.core import scale


def _canvas_with_marker(side_px, dict_id=0, marker_id=7, canvas=800):
    cv2 = pytest.importorskip('cv2')
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(dict_id),
                                      marker_id, side_px)
    img = np.full((canvas, canvas, 3), 255, np.uint8)
    o = (canvas - side_px) // 2
    img[o:o + side_px, o:o + side_px] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    return img


@pytest.mark.parametrize('side_px', [120, 200, 260])
def test_aruco_scale_recovery(side_px):
    img = _canvas_with_marker(side_px)
    out = scale.detect_aruco(img, marker_side_mm=60.0)
    assert out is not None and out['found']
    assert out['marker_id'] == 7
    expect = 60.0 / side_px
    assert abs(out['mm_per_px'] - expect) / expect < 0.02
    assert out['tilt_deg'] is not None and out['tilt_deg'] < 15
    assert out['distance_mm'] > 0


def test_no_marker_returns_none():
    img = np.full((480, 480, 3), 128, np.uint8)
    assert scale.detect_aruco(img) is None


def test_manual_scale_and_validation():
    s = scale.manual_scale(50.0, 100.0)
    assert s['mm_per_px'] == 0.5 and s['source'] == 'manual'
    with pytest.raises(ValueError):
        scale.manual_scale(50.0, 0.0)


def test_depth_corrected_scale_sign_and_clamp():
    disp = np.full((200, 200), 0.5, np.float32)
    disp[0:50, 0:50] = 1.0    # 标记更近
    disp[100:150, 100:150] = 0.25  # 果更远
    out = scale.depth_corrected_scale(0.5, disp, (0, 0, 50, 50), (100, 100, 150, 150))
    assert out['source'] == 'aruco+depth'
    assert out['depth_ratio'] == pytest.approx(2.0, abs=1e-3)
    assert out['mm_per_px'] == pytest.approx(1.0, abs=1e-3)
    # 极端比值被截断
    disp2 = np.full((100, 100), 1.0, np.float32)
    disp2[80:100, 80:100] = 0.01
    o2 = scale.depth_corrected_scale(0.5, disp2, (0, 0, 20, 20), (80, 80, 100, 100))
    assert o2['depth_ratio'] <= 2.0


def test_depth_scale_fallback_when_region_empty():
    disp = np.zeros((50, 50), np.float32)
    out = scale.depth_corrected_scale(0.5, disp, (0, 0, 10, 10), (10, 10, 20, 20))
    assert out['source'] == 'aruco+depth_fallback'
    assert out['mm_per_px'] == 0.5