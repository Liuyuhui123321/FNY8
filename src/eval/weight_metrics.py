"""重量估算评估指标（论文重量实验主指标）。

输入：真值重量与预测重量（含 95% CI）。输出：
  MAE / RMSE / MAPE / 偏差(bias) / R² —— 点估计精度
  区间覆盖率(coverage) —— 真值落在预测 95% CI 内的比例，理想≈0.95，衡量不确定度校准
  Bland-Altman 数据 —— 均值 vs 差值，用于一致性分析图
按类别与总体分别统计。MAPE 对真值>0 计算。
"""
from typing import Dict, List, Optional

import numpy as np


def _metrics(gt: np.ndarray, pred: np.ndarray) -> Dict:
    err = pred - gt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mask = gt > 1e-6
    mape = float(np.mean(np.abs(err[mask] / gt[mask])) * 100) if mask.any() else None
    bias = float(np.mean(err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((gt - gt.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 1e-9 else None
    return {'n': int(len(gt)), 'mae_g': round(mae, 2), 'rmse_g': round(rmse, 2),
            'mape_pct': round(mape, 2) if mape is not None else None,
            'bias_g': round(bias, 2), 'r2': round(r2, 4) if r2 is not None else None}


def evaluate_weights(records: List[Dict]) -> Dict:
    """records: [{class, gt_g, pred_g, ci_low, ci_high}, ...]"""
    if not records:
        return {'overall': None, 'per_class': {}}
    gt = np.array([r['gt_g'] for r in records], dtype=float)
    pred = np.array([r['pred_g'] for r in records], dtype=float)
    overall = _metrics(gt, pred)
    # 区间覆盖率
    covered = 0
    has_ci = 0
    for r in records:
        if r.get('ci_low') is not None and r.get('ci_high') is not None:
            has_ci += 1
            if r['ci_low'] <= r['gt_g'] <= r['ci_high']:
                covered += 1
    overall['coverage95'] = round(covered / has_ci, 4) if has_ci else None
    overall['ci_samples'] = has_ci
    # Bland-Altman
    mean_ax = (gt + pred) / 2
    diff = pred - gt
    overall['bland_altman'] = {
        'mean_diff': round(float(diff.mean()), 2),
        'loa_upper': round(float(diff.mean() + 1.96 * diff.std()), 2),
        'loa_lower': round(float(diff.mean() - 1.96 * diff.std()), 2),
        'points': [[round(float(m), 1), round(float(d), 1)] for m, d in zip(mean_ax, diff)],
    }
    per_class = {}
    classes = sorted({r['class'] for r in records})
    for cls in classes:
        sub = [r for r in records if r['class'] == cls]
        g = np.array([r['gt_g'] for r in sub], dtype=float)
        p = np.array([r['pred_g'] for r in sub], dtype=float)
        per_class[cls] = _metrics(g, p)
    return {'overall': overall, 'per_class': per_class}