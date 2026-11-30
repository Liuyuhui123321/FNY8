"""类别形状感知的体积模型（重量估算 3.0 几何核心）。

从分割掩膜（优先）或检测框（回退）提取面内主轴/副轴，按类别几何先验重建三维体积：
  apple / watermelon —— 扁球/椭球，面外轴由 depth_axis_ratio 推断
  orange             —— 球体，等效直径取主轴副轴几何平均
  banana             —— 弯曲圆柱，弧长修正 + 两端渐细修正
  pineapple          —— 带冠圆柱，按 body_height_ratio 扣除冠芽
  grape              —— 果串堆积椭球（孔隙率修正）或单粒球体

所有轴长输入单位 mm，体积输出 cm^3。函数接收显式参数以便蒙特卡洛采样传入扰动值。
参考：AGRO-YOLO-V (IEEE 2026) 掩膜体积法；YOLOv12 柿子产量估计 (2026) 椭球近似。
"""
import math
from typing import Dict, Optional, Tuple

import numpy as np


def axes_from_mask(mask: np.ndarray, box_xyxy: Tuple[float, float, float, float]
                   ) -> Dict:
    """从二值掩膜提取等效椭圆轴长(px)、面积(px^2)与朝向。失败回退到检测框。"""
    import cv2

    x1, y1, x2, y2 = box_xyxy
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    fallback = {'major_px': max(bw, bh), 'minor_px': min(bw, bh),
                'area_px': math.pi / 4 * bw * bh, 'source': 'bbox', 'angle': 0.0}
    if mask is None:
        return fallback
    m = (mask > 0).astype(np.uint8)
    if m.sum() < 20:
        return fallback
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fallback
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < 20 or len(c) < 5:
        return fallback
    (cx, cy), (MA, ma), angle = cv2.fitEllipse(c)
    major, minor = max(MA, ma), min(MA, ma)
    if minor < 1.0:
        return fallback
    return {'major_px': float(major), 'minor_px': float(minor),
            'area_px': area, 'source': 'mask', 'angle': float(angle)}


def axes_from_bbox(box_xyxy, cls: str, priors: Dict) -> Dict:
    """无掩膜时的几何回退：内切椭圆，按类别填充率修正面积。"""
    x1, y1, x2, y2 = box_xyxy
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    fill = {'banana': 0.55, 'grape': 0.70, 'pineapple': 0.68}.get(cls, 0.85)
    return {'major_px': max(bw, bh), 'minor_px': min(bw, bh),
            'area_px': math.pi / 4 * bw * bh * fill, 'source': 'bbox', 'angle': 0.0}


# ---------- 体积模型（轴长 mm，输出 cm^3） ----------
def _mm3_to_cm3(v):
    return v / 1000.0


def vol_ellipsoid(major, minor, depth_ratio, factor):
    a, b = major / 2.0, minor / 2.0
    c = (major * depth_ratio) / 2.0
    return _mm3_to_cm3(4.0 / 3.0 * math.pi * a * b * c * factor)


def vol_sphere(major, minor, factor):
    d = math.sqrt(max(major, 1e-6) * max(minor, 1e-6))
    return _mm3_to_cm3(math.pi / 6.0 * d ** 3 * factor)


def vol_curved_cylinder(major, minor, curvature, taper, factor):
    length = major * curvature
    d = minor
    return _mm3_to_cm3(math.pi / 4.0 * d ** 2 * length * taper * factor)


def vol_cylinder_crown(major, minor, body_ratio, factor):
    height = major * body_ratio
    d = minor
    return _mm3_to_cm3(math.pi / 4.0 * d ** 2 * height * factor)


def vol_bunch(major, minor, berry_d, packing, factor, threshold):
    if max(major, minor) < threshold:
        return vol_sphere(major, minor, factor)
    depth = minor * 0.8
    v_env = _mm3_to_cm3(math.pi / 6.0 * major * minor * depth)
    return v_env * packing * factor


def volume_cm3(cls: str, major_mm: float, minor_mm: float, p: Dict) -> Dict:
    """按类别先验 p（含已采样的参数）计算体积。返回 {volume_cm3, model}。"""
    shape = p.get('shape', 'ellipsoid')
    factor = p.get('shape_factor', 0.95)
    if shape == 'sphere':
        v = vol_sphere(major_mm, minor_mm, factor)
    elif shape == 'curved_cylinder':
        v = vol_curved_cylinder(major_mm, minor_mm, p.get('curvature_factor', 1.12),
                                p.get('taper_factor', 0.88), factor)
    elif shape == 'cylinder_crown':
        v = vol_cylinder_crown(major_mm, minor_mm, p.get('body_height_ratio', 0.72), factor)
    elif shape == 'bunch':
        v = vol_bunch(major_mm, minor_mm, p.get('berry_diameter_mm', 18.0),
                      p.get('bunch_packing', 0.62), factor,
                      p.get('single_berry_threshold_mm', 30.0))
    else:
        v = vol_ellipsoid(major_mm, minor_mm, p.get('depth_axis_ratio', 0.95), factor)
    return {'volume_cm3': max(v, 1e-6), 'model': shape}


def sample_shape_params(cls_prior: Dict, rng: np.random.Generator) -> Dict:
    """从先验分布采样一组形状/密度参数（蒙特卡洛用）。"""
    def draw(key, default):
        spec = cls_prior.get(key, default)
        if isinstance(spec, dict):
            return float(rng.normal(spec['mean'], spec.get('std', 0.0)))
        return float(spec)

    p = {'shape': cls_prior.get('shape', 'ellipsoid'),
         'shape_factor': max(draw('shape_factor', 0.95), 0.5),
         'density_g_cm3': max(draw('density_g_cm3', 1.0), 0.3)}
    for k in ('depth_axis_ratio', 'curvature_factor', 'taper_factor',
              'body_height_ratio', 'bunch_packing', 'berry_diameter_mm',
              'single_berry_threshold_mm'):
        if k in cls_prior:
            p[k] = draw(k, cls_prior[k])
    return p