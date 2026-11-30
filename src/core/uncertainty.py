"""蒙特卡洛不确定度传播引擎。

把检测/分割轴长误差、尺度标定误差、形状系数与密度的自然变异、可食部比例变异
统一采样传播到重量与营养素，输出均值与 95% 置信区间。这是 3.0 相对 2.0 固定
误差百分比的关键升级：误差随目标尺寸、标定质量、类别先验自适应，且可评估覆盖率。
"""
from typing import Dict, List

import numpy as np


def summarize_samples(samples: np.ndarray) -> Dict:
    s = np.asarray(samples, dtype=float)
    return {
        'mean': float(np.mean(s)),
        'std': float(np.std(s)),
        'ci95_low': float(np.percentile(s, 2.5)),
        'ci95_high': float(np.percentile(s, 97.5)),
    }


def aggregate_independent(means: List[float], stds: List[float]) -> Dict:
    """独立目标求和：均值相加，方差相加（中心极限近似正态）。"""
    m = float(np.sum(means))
    var = float(np.sum(np.square(stds)))
    sd = var ** 0.5
    return {'mean': m, 'std': sd, 'ci95_low': m - 1.96 * sd, 'ci95_high': m + 1.96 * sd}


def linear_nutrient(weight_g: float, weight_std: float, edible_mean: float,
                    edible_std: float, per_100g: float) -> Dict:
    """营养素 = 重量 × 可食部 × 每100g含量 / 100，一阶误差传播。"""
    edible_g_mean = weight_g * edible_mean
    ratio = per_100g / 100.0
    mean = edible_g_mean * ratio
    # 相对方差合成（重量与可食部独立）
    rel_w = (weight_std / weight_g) if weight_g > 0 else 0.0
    rel_e = (edible_std / edible_mean) if edible_mean > 0 else 0.0
    rel = (rel_w ** 2 + rel_e ** 2) ** 0.5
    sd = mean * rel
    return {'mean': round(mean, 2), 'std': round(sd, 2),
            'ci95_low': round(mean - 1.96 * sd, 2), 'ci95_high': round(mean + 1.96 * sd, 2)}