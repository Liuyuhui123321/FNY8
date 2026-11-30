"""重量估算精度评估：对照实测真值（厨房秤称重）。

GT 文件：data/weight_gt/weight_gt.csv
  列：image,class,gt_g[,x1,y1,x2,y2][,note]
  - image 相对项目根或 samples/ 的图片名
  - 提供 bbox 时按 IoU 匹配对应实例；未提供且该类仅 1 个检出时自动匹配
流程：对每张 GT 图跑 analyze_v3（geometric + ArUco），收集预测重量与 95% CI，
计算 MAE/RMSE/MAPE/bias/R²/区间覆盖率/Bland-Altman，写 reports/weight_eval.*。

用法：python scripts/eval_weight.py --weights models/full_best.pt --mode geometric
采集真值见 docs/weight_gt_protocol.md 与 scripts/collect_weight_gt.py。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import REPORT_DIR, infer_config, physical_priors  # noqa: E402
from src.core.nutrition import load_table  # noqa: E402
from src.core.pipeline import analyze_v3  # noqa: E402
from src.eval.metrics import iou  # noqa: E402
from src.eval.weight_metrics import evaluate_weights  # noqa: E402
from src.inference.predictor import FruitPredictor  # noqa: E402
from src.inference.segmenter import FruitSegmenter  # noqa: E402


def resolve_image(name):
    p = Path(name)
    if p.is_absolute() and p.exists():
        return p
    for cand in (ROOT / name, ROOT / 'samples' / name, ROOT / 'data' / 'weight_gt' / name):
        if cand.exists():
            return cand
    return None


def match_detection(dets, cls, gt_bbox):
    cands = [d for d in dets if d['class'] == cls]
    if not cands:
        return None
    if gt_bbox:
        best = max(cands, key=lambda d: iou(d['xyxy'], gt_bbox))
        return best if iou(best['xyxy'], gt_bbox) > 0.3 else None
    if len(cands) == 1:
        return cands[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=None)
    ap.add_argument('--mode', default='geometric')
    ap.add_argument('--gt', default=str(ROOT / 'data' / 'weight_gt' / 'weight_gt.csv'))
    ap.add_argument('--segmenter', default='geometric', choices=['geometric', 'sam2', 'fastsam'])
    ap.add_argument('--marker-side-mm', type=float, default=60.0)
    args = ap.parse_args()

    gt_path = Path(args.gt)
    rows = []
    if gt_path.exists():
        with open(gt_path, encoding='utf-8-sig') as f:
            rows = [r for r in csv.DictReader(f) if (r.get('image') and r.get('gt_g'))]
    if not rows:
        print('未找到重量真值数据。请先按 docs/weight_gt_protocol.md 采集，')
        print('填写 data/weight_gt/weight_gt.csv（image,class,gt_g[,x1,y1,x2,y2]）。')
        return

    cfg = infer_config()
    if args.weights:
        cfg['model'] = str(ROOT / args.weights) if not Path(args.weights).is_absolute() else args.weights
    predictor = FruitPredictor(cfg)
    seg = FruitSegmenter(args.segmenter)
    table, priors = load_table(), physical_priors()

    records, skipped = [], 0
    cache = {}
    for r in rows:
        img = resolve_image(r['image'])
        if img is None:
            skipped += 1
            continue
        key = str(img)
        if key not in cache:
            cache[key] = analyze_v3(predictor, str(img), cfg, table=table, priors=priors,
                                    weight_mode=args.mode, marker_side_mm=args.marker_side_mm,
                                    segmenter=seg)
        res = cache[key]
        gt_bbox = None
        if all(r.get(k) for k in ('x1', 'y1', 'x2', 'y2')):
            gt_bbox = [float(r[k]) for k in ('x1', 'y1', 'x2', 'y2')]
        d = match_detection(res['detections'], r['class'], gt_bbox)
        if d is None:
            skipped += 1
            continue
        records.append({'class': r['class'], 'gt_g': float(r['gt_g']),
                        'pred_g': d['weight_g'],
                        'ci_low': d['weight_ci95'][0], 'ci_high': d['weight_ci95'][1],
                        'image': r['image']})

    out = evaluate_weights(records)
    out['skipped'] = skipped
    out['mode'] = args.mode
    out['weights'] = cfg['model']
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / 'weight_eval.json').write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                 encoding='utf-8')
    o = out.get('overall')
    if o:
        md = ['| 指标 | 数值 |', '|---|---|',
              '| 样本数 | {0} |'.format(o['n']),
              '| MAE (g) | {0} |'.format(o['mae_g']),
              '| RMSE (g) | {0} |'.format(o['rmse_g']),
              '| MAPE (%) | {0} |'.format(o['mape_pct']),
              '| 偏差 (g) | {0} |'.format(o['bias_g']),
              '| R² | {0} |'.format(o['r2']),
              '| 95%区间覆盖率 | {0} |'.format(o['coverage95'])]
        (REPORT_DIR / 'weight_eval.md').write_text('\n'.join(md), encoding='utf-8')
        print('\n'.join(md))
    print('匹配 {0} 条，跳过 {1} 条。saved: reports/weight_eval.json'.format(len(records), skipped))


if __name__ == '__main__':
    main()