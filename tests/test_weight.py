"""重量估算 3.0 测试：解析解一致性、尺度单调性、区间合理性、回退兼容。"""
import math

import pytest

from src.core import shapes, weight


def _p(pri, cls):
    """展开先验为点值参数（测试用）。"""
    p = dict(pri[cls])
    return {k: (v['mean'] if isinstance(v, dict) else v) for k, v in p.items()}


def test_geometric_weight_analytic_sphere(priors, unc):
    """橙子按球体：给定轴长与尺度，重量应≈解析值（容差 5%，因 MC 噪声）。"""
    d_mm = 70.0
    mm_per_px = 0.5
    out = weight.mc_weight('orange', d_mm / mm_per_px, d_mm / mm_per_px, mm_per_px,
                           priors['orange'], unc, scale_source='aruco')
    v = math.pi / 6 * d_mm ** 3 / 1000.0
    expect = v * priors['orange']['density_g_cm3']['mean']
    assert abs(out['weight_g'] - expect) / expect < 0.05


def test_weight_scales_monotonically_with_scale(priors, unc):
    """尺度翻倍，重量约 8 倍（体积∝尺度^3）。"""
    a = weight.mc_weight('apple', 160, 140, 0.4, priors['apple'], unc)
    b = weight.mc_weight('apple', 160, 140, 0.8, priors['apple'], unc)
    assert b['weight_g'] / a['weight_g'] == pytest.approx(8.0, rel=0.06)


def test_ci_contains_point_estimate(priors, unc):
    out = weight.mc_weight('watermelon', 400, 330, 0.6, priors['watermelon'], unc)
    lo, hi = out['weight_ci95']
    assert lo < out['weight_g'] < hi
    assert out['edible_weight_g'] < out['weight_g']
    assert out['weight_std'] > 0


def test_edible_weight_uses_class_ratio(priors, unc):
    out = weight.mc_weight('banana', 300, 40, 0.7, priors['banana'], unc)
    ratio = out['edible_weight_g'] / out['weight_g']
    assert 0.5 < ratio < 0.65  # 香蕉可食部约 0.59


def test_depth_mode_widens_interval(priors, unc):
    same = weight.mc_weight('apple', 160, 140, 0.4, priors['apple'], unc, has_depth=False)
    dep = weight.mc_weight('apple', 160, 140, 0.4, priors['apple'], unc, has_depth=True)
    assert dep['scale_rel_sigma'] < same['scale_rel_sigma']
    assert dep['source'] == 'geometric_depth'


PLAUSIBLE = {'apple': (80, 500), 'banana': (80, 260), 'grape': (0.5, 900),
             'orange': (60, 500), 'pineapple': (600, 2600), 'watermelon': (1500, 12000)}


@pytest.mark.parametrize('cls', ['apple', 'banana', 'grape', 'orange', 'pineapple', 'watermelon'])
def test_all_classes_produce_plausible_weight(cls, priors, unc):
    """用各类真实主/副轴尺寸（而非主轴比例）验证重量落在大致合理的区间。"""
    p = _p(priors, cls)
    ref = p['reference_diameter_mm']
    thick = p.get('reference_thickness_mm') or ref * 0.85
    out = weight.mc_weight(cls, ref / 0.5, thick / 0.5, 0.5, priors[cls], unc)
    lo, hi = PLAUSIBLE[cls]
    assert lo < out['weight_g'] < hi


def test_prior_weight_from_priors_nonzero(priors):
    """无统计表时先验重量必须可推算，不能退化到 0 g。"""
    for cls in PLAUSIBLE:
        w = weight.prior_weight_from_priors(cls, priors[cls])
        assert w > 0, cls


def test_no_scale_falls_back_to_v2(priors, unc, nutri_table):
    axes = {'major_px': 200, 'minor_px': 180, 'source': 'bbox'}
    out = weight.estimate_weight_v3('apple', axes, None, priors['apple'], unc,
                                   mode='geometric', stats={}, img_w=640, img_h=480)
    assert out['weight_g'] > 0
    assert out['source'] in ('relative', 'prior')
    assert out['mm_per_px'] is None


def test_estimate_v3_uses_scale_when_available(priors, unc):
    axes = shapes.axes_from_mask(None, (100, 100, 260, 240))
    out = weight.estimate_weight_v3('apple', axes, {'mm_per_px': 0.5, 'source': 'aruco'},
                                   priors['apple'], unc, mode='geometric')
    assert out['source'] == 'geometric'
    assert out['volume_cm3'] > 0
    assert out['axes_source'] == 'bbox'