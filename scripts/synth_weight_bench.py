"""合成重量基准：在无实称真值时量化几何估重链路的一致性误差。

思路（论文中标注为 synthetic self-consistency benchmark）：
  1. 从物理先验的分布中采样"真实"形状/密度参数与果实尺寸（模拟一个真实果群）；
  2. 用这些真参数按解析体积公式算出"真值重量"；
  3. 把尺寸交给 mc_weight（只用先验均值 + 蒙特卡洛）预测重量；
  4. 统计 MAPE / MAE / bias / 区间覆盖率。

它衡量的是"参数不确定性带来的估计偏差"，而不是检测误差——因此适合作为方法章的自检表，
实机精度仍需 data/weight_gt 的实称样本。区间覆盖率若接近 95%，说明误差建模标定合理。

用法：python scripts/synth_weight_bench.py --n 200
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import shapes, weight  # noqa: E402
from src.core.config import REPORT_DIR, physical_priors  # noqa: E402

CLASSES = ['apple', 'banana', 'grape', 'orange', 'pineapple', 'watermelon']


def _draw(rng, spec):
    if isinstance(spec, dict):
        return float(rng.normal(spec['mean'], spec.get('std', 0.0)))
    return float(spec)


def truth_weight(cls, axes_mm, priors, rng):
    p = {'shape': priors[cls].get('shape', 'ellipsoid')}
    for k in ('shape_factor', 'density_g_cm3', 'depth_axis_ratio', 'curvature_factor',
              'taper_factor', 'body_height_ratio', 'bunch_packing',
              'berry_diameter_mm', 'single_berry_threshold_mm'):
        if k in priors[cls]:
            p[k] = _draw(rng, priors[cls][k])
    v = shapes.volume_cm3(cls, axes_mm[0], axes_mm[1], p)['volume_cm3']
    return v * p['density_g_cm3']


def bench(n, seed, plane_sigma=None, force_ellipsoid=False):
    priors = physical_priors()
    unc = dict(priors.get('uncertainty', {}))
    if plane_sigma is not None:
        # 场景化：合成基准中标记与果严格共面，可把"同平面假设"的惩罚项置零
        unc['same_plane_rel_sigma'] = plane_sigma
    out = {}
    for cls in CLASSES:
        rng = np.random.default_rng(seed + hash(cls) % 1000)
        ref = priors[cls]['reference_diameter_mm']
        ref = ref['mean'] if isinstance(ref, dict) else float(ref)
        thick = priors[cls].get('reference_thickness_mm')
        thick = (thick['mean'] if isinstance(thick, dict) else float(thick)) if thick else ref * 0.85
        cv = priors[cls].get('diameter_cv', 0.12)
        errs, signed, cover, rows = [], [], 0, []
        for _ in range(n):
            major = ref * max(rng.normal(1.0, cv), 0.4)
            minor = thick * max(rng.normal(1.0, cv * 0.8), 0.4)
            gt = truth_weight(cls, (major, minor), priors, rng)
            mm_per_px = 0.4
            pred_prior = priors[cls]
            if force_ellipsoid:
                # 消融：把一切类别都当椭球（2.0 的做法），验证形状感知的必要性
                pred_prior = {k: v for k, v in priors[cls].items()
                              if k not in ('shape',)}
                pred_prior = dict(pred_prior, shape='ellipsoid',
                                  depth_axis_ratio={'mean': 0.85, 'std': 0.05})
            pred = weight.mc_weight(cls, major / mm_per_px, minor / mm_per_px, mm_per_px,
                                   pred_prior, unc, scale_source='aruco')
            p = pred['weight_g']
            errs.append(abs(p - gt) / max(gt, 1e-6) * 100)
            signed.append(p - gt)
            lo, hi = pred['weight_ci95']
            cover += int(lo <= gt <= hi)
            rows.append((major, minor, gt, p))
        e = np.array(errs)
        s = np.array(signed)
        out[cls] = {'n': n, 'mape_pct': round(float(e.mean()), 2),
                    'mape_median_pct': round(float(np.median(e)), 2),
                    'bias_g': round(float(s.mean()), 1),
                    'mae_g': round(float(np.abs(s).mean()), 1),
                    'coverage95': round(cover / n, 3),
                    'mean_gt_g': round(float(np.mean([r[2] for r in rows])), 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200, help='每类样本数')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--plane-sigma', type=float, default=None,
                    help='覆盖 same_plane_rel_sigma；设 0 表示理想共面场景')
    ap.add_argument('--ablate-shape', action='store_true',
                    help='消融：所有类别统一按椭球近似（对照形状感知模型）')
    args = ap.parse_args()
    res = bench(args.n, args.seed, args.plane_sigma, args.ablate_shape)
    if args.ablate_shape:
        scenario = 'ellipsoid_only'
    else:
        scenario = 'ideal_same_plane' if args.plane_sigma == 0.0 else 'realistic'
    res['_scenario'] = {'plane_sigma': args.plane_sigma, 'tag': scenario,
                        'ablate_shape': args.ablate_shape}
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / 'synth_weight_bench_{0}.json'.format(scenario)).write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')

    overall = np.mean([res[c]['mape_pct'] for c in CLASSES])
    cov = np.mean([res[c]['coverage95'] for c in CLASSES])
    md = ['# 合成重量基准（估计器一致性，{0}）'.format(scenario), '',
          '每类 {0} 个样本，尺寸从类别分布采样，真值由同一套几何模型的解析公式给出。'.format(args.n),
          '', '| 类别 | 样本 | MAPE(%) | 中位MAPE(%) | MAE(g) | 偏差(g) | 95%区间覆盖率 |',
          '|---|---|---|---|---|---|---|']
    for cls in CLASSES:
        v = res[cls]
        md.append('| {0} | {1} | {2} | {3} | {4} | {5} | {6} |'.format(
            cls, v['n'], v['mape_pct'], v['mape_median_pct'], v['mae_g'], v['bias_g'],
            v['coverage95']))
    md += ['', '**平均 MAPE {0:.2f}%，平均区间覆盖率 {1:.1%}**'.format(overall, cov), '',
           '说明：本表衡量参数不确定性导致的一致性误差，不含检测与实拍噪声；'
           '实机精度请以 docs/weight_gt_protocol.md 采集的实称样本为准。']
    (REPORT_DIR / 'synth_weight_bench_{0}.md'.format(scenario)).write_text(
        '\n'.join(md), encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()