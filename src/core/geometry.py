"""由检测框推算单果尺寸与重量。

三种模式：
  absolute —— 图中有已知尺寸参考物，先把像素换算为毫米，再按等效直径估算重量
  relative —— 用该类别在训练集中的边界框中位面积作为“标准果”参照，按相对大小缩放先验重量
  prior    —— 无任何尺度信息，直接使用类别先验重量（与 1.0 行为一致）

重量模型采用立方缩放：重量与等效直径的三次方成正比，符合等密度近似球体的几何关系。
所有先验参数集中在 configs/class_stats.json，标注为初值，需用实测样本标定。
"""
import math
from typing import Dict, Optional


def equivalent_diameter_px(box_w: float, box_h: float) -> float:
    """几何平均作为等效直径，对椭圆投影比算术平均更稳。"""
    return math.sqrt(max(box_w, 1e-6) * max(box_h, 1e-6))


def normalized_area(box_w: float, box_h: float, img_w: float, img_h: float) -> float:
    return (box_w * box_h) / max(img_w * img_h, 1e-6)


def estimate_weight(cls: str, box_w: float, box_h: float,
                    img_w: float, img_h: float,
                    stats: Dict, prior_weight_g: float,
                    mode: str = 'relative',
                    pixel_scale_mm: Optional[float] = None,
                    margin: float = 0.20) -> Dict:
    """返回 {weight_g, range_g, source, diameter_mm, note}。"""
    stat = stats.get(cls, {})
    ref_d_mm = stat.get('reference_diameter_mm')
    median_area = stat.get('median_area_norm')

    if mode == 'absolute' and pixel_scale_mm and ref_d_mm:
        d_px = equivalent_diameter_px(box_w, box_h)
        d_mm = d_px * pixel_scale_mm
        ratio = d_mm / ref_d_mm
        weight = prior_weight_g * (ratio ** 3)
        return {
            'weight_g': round(weight, 1),
            'range_g': round(weight * margin, 1),
            'source': 'absolute',
            'diameter_mm': round(d_mm, 1),
            'note': '按参考物标定换算',
        }

    if mode == 'relative' and median_area:
        area = normalized_area(box_w, box_h, img_w, img_h)
        ratio = math.sqrt(area / median_area) if median_area > 0 else 1.0
        # 关键约束：立方关系对面积误差极敏感，近景大目标会被放大十几倍。
        # 相对模式只允许在类别先验重量附近做有限调整，超出即截断并标注为已截断。
        ratio_capped = min(max(ratio, 0.75), 1.35)
        weight = prior_weight_g * (ratio_capped ** 3)
        weight = min(max(weight, prior_weight_g * 0.5), prior_weight_g * 2.0)
        truncated = abs(ratio_capped - ratio) > 1e-6
        return {
            'weight_g': round(weight, 1),
            'range_g': round(weight * max(margin, 0.35), 1),
            'source': 'relative',
            'diameter_mm': None,
            'note': '按该类中位尺寸归一，缩放已限幅' if truncated else '按该类中位尺寸归一',
        }

    return {
        'weight_g': round(prior_weight_g, 1),
        'range_g': round(prior_weight_g * 0.35, 1),
        'source': 'prior',
        'diameter_mm': None,
        'note': '使用类别先验重量',
    }


def pixel_scale_from_reference(ref_width_mm: float, ref_pixel_width: float) -> float:
    """返回每像素对应的毫米数。"""
    if ref_pixel_width <= 0:
        raise ValueError('参考物像素宽度必须大于 0')
    return ref_width_mm / ref_pixel_width
