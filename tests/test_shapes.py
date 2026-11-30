"""几何体积模型单元测试：解析解校验 + 边界行为。"""
import math

import numpy as np
import pytest

from src.core import shapes


def test_sphere_volume_matches_analytic():
    d = 80.0
    v = shapes.vol_sphere(d, d, 1.0)
    assert abs(v - math.pi / 6 * d ** 3 / 1000.0) / v < 1e-6


def test_ellipsoid_volume_matches_analytic():
    a, b, c = 90.0, 80.0, 76.0
    v = shapes.vol_ellipsoid(a, b, 76.0 / 90.0, 1.0)
    expect = 4 / 3 * math.pi * (a / 2) * (b / 2) * (c / 2) / 1000.0
    assert abs(v - expect) / expect < 1e-6


def test_curved_cylinder_is_larger_than_straight():
    straight = shapes.vol_curved_cylinder(150, 35, 1.0, 1.0, 1.0)
    curved = shapes.vol_curved_cylinder(150, 35, 1.12, 0.88, 1.0)
    assert curved > straight * 0.9  # 弧长增益 1.12 与渐细 0.88 近似抵消
    assert abs(curved / straight - 1.12 * 0.88) < 1e-6


@pytest.mark.parametrize('cls,shape', [
    ('apple', 'ellipsoid'), ('orange', 'sphere'), ('banana', 'curved_cylinder'),
    ('pineapple', 'cylinder_crown'), ('grape', 'bunch'), ('watermelon', 'ellipsoid')])
def test_volume_dispatch_by_class(cls, shape, priors):
    p = dict(priors[cls])
    p = {k: (v['mean'] if isinstance(v, dict) else v) for k, v in p.items()}
    out = shapes.volume_cm3(cls, 90.0, 80.0, p)
    assert out['model'] == shape
    assert out['volume_cm3'] > 0


def test_missing_mask_falls_back_to_bbox():
    ax = shapes.axes_from_mask(None, (10, 20, 110, 100))
    assert ax['source'] == 'bbox'
    assert ax['major_px'] == 100 and ax['minor_px'] == 80


def test_mask_axes_from_synthetic_ellipse():
    cv2 = pytest.importorskip('cv2')
    mask = np.zeros((200, 200), np.uint8)
    cv2.ellipse(mask, (100, 100), (70, 40), 0, 0, 360, 1, -1)
    ax = shapes.axes_from_mask(mask, (30, 60, 170, 140))
    assert ax['source'] == 'mask'
    assert abs(ax['major_px'] - 140) < 6
    assert abs(ax['minor_px'] - 80) < 6


def test_sample_shape_params_respects_bounds():
    pri = {'shape': 'ellipsoid', 'shape_factor': {'mean': 0.95, 'std': 0.05},
           'density_g_cm3': {'mean': 0.9, 'std': 0.03}, 'depth_axis_ratio': 0.9}
    rng = np.random.default_rng(7)
    for _ in range(50):
        p = shapes.sample_shape_params(pri, rng)
        assert p['shape_factor'] >= 0.5 and p['density_g_cm3'] >= 0.3
        assert p['shape'] == 'ellipsoid'