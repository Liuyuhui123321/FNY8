"""重量估算 3.0 编排器：形状体积 × 密度 × 可食部 + 蒙特卡洛不确定度。

模式：
  geometric        有参考物尺度（ArUco/手动）→ 形状感知体积法（论文主方法）
  geometric_depth  在 geometric 基础上用单目深度做尺度传递（果与标记异平面）
  relative / prior 无尺度时回退 2.0 行为（保持向后兼容）

输出单果重量均值 + 95% CI、可食重量、体积、等效直径、密度、误差来源分解，
供论文消融与区间覆盖率评估使用。
"""
from typing import Dict, Optional

import numpy as np

from . import shapes
from .geometry import estimate_weight as estimate_weight_v2
from .uncertainty import summarize_samples


def _draw(rng, spec, n, lo=None, hi=None):
    if isinstance(spec, dict):
        v = rng.normal(spec['mean'], spec.get('std', 0.0), n)
    else:
        v = np.full(n, float(spec))
    if lo is not None:
        v = np.clip(v, lo, hi)
    return v


def _volume_array(shape, major, minor, pr):
    f = pr['shape_factor']
    if shape == 'sphere':
        d = np.sqrt(np.maximum(major, 1e-6) * np.maximum(minor, 1e-6))
        return np.pi / 6 * d ** 3 * f / 1000.0
    if shape == 'curved_cylinder':
        return np.pi / 4 * minor ** 2 * (major * pr['curvature_factor']) * pr['taper_factor'] * f / 1000.0
    if shape == 'cylinder_crown':
        return np.pi / 4 * minor ** 2 * (major * pr['body_height_ratio']) * f / 1000.0
    if shape == 'bunch':
        single = np.maximum(major, minor) < pr['single_berry_threshold_mm']
        d = np.sqrt(np.maximum(major, 1e-6) * np.maximum(minor, 1e-6))
        v_single = np.pi / 6 * d ** 3 * f / 1000.0
        v_env = np.pi / 6 * major * minor * (minor * 0.8) / 1000.0 * pr['bunch_packing'] * f
        return np.where(single, v_single, v_env)
    a, b = major / 2.0, minor / 2.0
    c = major * pr['depth_axis_ratio'] / 2.0
    return 4.0 / 3.0 * np.pi * a * b * c * f / 1000.0


def mc_weight(cls: str, major_px: float, minor_px: float, mm_per_px: float,
              cls_prior: Dict, unc: Dict, scale_source: str = 'aruco',
              has_depth: bool = False) -> Dict:
    """向量化蒙特卡洛：返回重量/可食重量分布统计与点估计。"""
    n = int(unc.get('mc_samples', 2000))
    rng = np.random.default_rng(int(unc.get('mc_seed', 0)))

    scale_sig = unc.get('aruco_scale_rel_sigma', 0.02) if scale_source == 'aruco' \
        else unc.get('manual_scale_rel_sigma', 0.06)
    extra = unc.get('depth_transfer_rel_sigma', 0.08) if has_depth \
        else unc.get('same_plane_rel_sigma', 0.10)
    scale_rel = (scale_sig ** 2 + extra ** 2) ** 0.5
    axis_rel = unc.get('axis_rel_sigma', 0.03)

    scale = mm_per_px * (1 + rng.normal(0, scale_rel, n))
    major = np.maximum(major_px * scale * (1 + rng.normal(0, axis_rel, n)), 1e-3)
    minor = np.maximum(minor_px * scale * (1 + rng.normal(0, axis_rel, n)), 1e-3)

    pr = {'shape_factor': _draw(rng, cls_prior.get('shape_factor', 0.95), n, 0.5, 1.3),
          'density_g_cm3': _draw(rng, cls_prior.get('density_g_cm3', 1.0), n, 0.3, 1.6)}
    for k, lo in (('depth_axis_ratio', 0.5), ('curvature_factor', 0.8), ('taper_factor', 0.5),
                  ('body_height_ratio', 0.4), ('bunch_packing', 0.3),
                  ('berry_diameter_mm', 5.0), ('single_berry_threshold_mm', 10.0)):
        if k in cls_prior:
            pr[k] = _draw(rng, cls_prior[k], n, lo, None)
    shape = cls_prior.get('shape', 'ellipsoid')
    vol = _volume_array(shape, major, minor, pr)
    weight = vol * pr['density_g_cm3']
    edible_spec = cls_prior.get('edible_ratio', {'mean': 0.8, 'std': 0.05})
    edible = _draw(rng, edible_spec, n, 0.3, 1.0)
    edible_weight = weight * edible

    wstat = summarize_samples(weight)
    estat = summarize_samples(edible_weight)
    # 点估计（均值参数）
    p_mean = shapes.sample_shape_params(cls_prior, np.random.default_rng(0))
    major_mm = major_px * mm_per_px
    minor_mm = minor_px * mm_per_px
    pt = shapes.volume_cm3(cls, major_mm, minor_mm, p_mean)
    density_mean = cls_prior.get('density_g_cm3', {})
    density_mean = density_mean['mean'] if isinstance(density_mean, dict) else density_mean
    return {
        'weight_g': round(wstat['mean'], 1),
        'weight_std': round(wstat['std'], 1),
        'weight_ci95': [round(wstat['ci95_low'], 1), round(wstat['ci95_high'], 1)],
        'edible_weight_g': round(estat['mean'], 1),
        'edible_weight_ci95': [round(estat['ci95_low'], 1), round(estat['ci95_high'], 1)],
        'volume_cm3': round(pt['volume_cm3'], 1),
        'diameter_mm': round((major_mm * minor_mm) ** 0.5, 1),
        'density_g_cm3': round(float(density_mean), 3),
        'shape_model': pt['model'],
        'source': 'geometric_depth' if has_depth else 'geometric',
        'scale_source': scale_source,
        'scale_rel_sigma': round(scale_rel, 4),
        'mm_per_px': round(mm_per_px, 4),
    }


def prior_weight_from_priors(cls: str, cls_prior: Dict) -> float:
    """由物理先验推出该类的典型单果重量（g），用于无统计表时的回退基线。"""
    p = shapes.sample_shape_params(cls_prior, np.random.default_rng(0))
    ref = cls_prior.get('reference_diameter_mm', 80.0)
    ref = float(ref['mean'] if isinstance(ref, dict) else ref)
    thick = cls_prior.get('reference_thickness_mm')
    if thick is not None:
        minor = float(thick['mean'] if isinstance(thick, dict) else thick)
    elif p['shape'] in ('ellipsoid', 'bunch'):
        minor = ref * 0.85
    else:
        minor = ref * 0.6  # 圆柱类兜底：副轴取主轴的 0.6
    v = shapes.volume_cm3(cls, ref, minor, p)['volume_cm3']
    return float(v * p['density_g_cm3'])


def estimate_weight_v3(cls: str, axes_px: Dict, scale_info: Optional[Dict],
                       cls_prior: Dict, unc: Dict, mode: str = 'geometric',
                       stats: Optional[Dict] = None, img_w: int = 0, img_h: int = 0,
                       prior_weight_g: float = 0.0, has_depth: bool = False) -> Dict:
    """统一入口。有尺度走体积法；无尺度回退 2.0 relative/prior。"""
    if mode in ('geometric', 'geometric_depth') and scale_info and scale_info.get('mm_per_px'):
        out = mc_weight(cls, axes_px['major_px'], axes_px['minor_px'],
                        scale_info['mm_per_px'], cls_prior, unc,
                        scale_info.get('source', 'aruco'), has_depth)
        out['axes_source'] = axes_px.get('source', 'bbox')
        return out
    # 回退：2.0 相对/先验模式。统计表缺失或先验重量为 0 时由物理先验兜底，
    # 避免返回 0 g 这种会污染营养汇总的退化结果。
    if prior_weight_g <= 0:
        stat = (stats or {}).get(cls, {})
        prior_weight_g = float(stat.get('prior_weight_g') or 0.0)
    if prior_weight_g <= 0:
        prior_weight_g = prior_weight_from_priors(cls, cls_prior)
    bw = axes_px['minor_px']
    bh = axes_px['major_px']
    v2 = estimate_weight_v2(cls, bw, bh, img_w, img_h, stats or {}, prior_weight_g,
                            mode='relative' if mode != 'prior' else 'prior')
    w = v2['weight_g']
    margin = v2['range_g']
    edible_spec = cls_prior.get('edible_ratio', {'mean': 0.8, 'std': 0.05})
    em = edible_spec['mean'] if isinstance(edible_spec, dict) else edible_spec
    return {
        'weight_g': w, 'weight_std': round(margin / 1.96, 1),
        'weight_ci95': [round(max(w - margin, 0), 1), round(w + margin, 1)],
        'edible_weight_g': round(w * em, 1),
        'edible_weight_ci95': [round(max(w - margin, 0) * em, 1), round((w + margin) * em, 1)],
        'volume_cm3': None, 'diameter_mm': v2.get('diameter_mm'),
        'density_g_cm3': None, 'shape_model': None,
        'source': v2['source'], 'scale_source': None, 'axes_source': axes_px.get('source', 'bbox'),
        'mm_per_px': None,
    }