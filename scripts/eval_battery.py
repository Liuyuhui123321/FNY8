"""评估电池：一键产出论文检测实验所需的全部对比数据。

内容：
  1. 标准 COCO 评估（test，conf=0.001 全 PR 曲线，mAP50/50-95）
  2. 验证集分类别阈值标定
  3. 推理策略对比（fast / tta / wbf_tta / slice）在工作点 conf=0.25 的 P/R/F1 + 延迟
     —— 明确标注为 operating-point 指标，与 mAP 口径分开
  4. 汇总 reports/eval_battery.json / .md

用法：python scripts/eval_battery.py --weights models/full_best.pt --limit 200
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import REPORT_DIR, data_config, infer_config  # noqa: E402
from src.eval.calibrate import calibrate  # noqa: E402
from src.eval.coco_eval import evaluate  # noqa: E402
from src.eval.data_utils import label_path, list_images, load_gt  # noqa: E402
from src.eval.metrics import DetEvaluator  # noqa: E402
from src.inference.predictor import FruitPredictor  # noqa: E402

STRATEGIES = ['fast', 'tta', 'wbf_tta', 'slice']


def strategy_compare(predictor, names, limit=None):
    images = list_images('test')
    if limit:
        images = images[:limit]
    results = []
    for mode in STRATEGIES:
        ev = DetEvaluator(names)
        total_ms = 0.0
        for img in images:
            r = predictor.predict(str(img), mode=mode, conf=0.25)
            w, h = r.image_size
            gt = load_gt(label_path(img, 'test'), names, w, h)
            ev.add_image(gt, [(d.cls, d.conf, d.xyxy) for d in r.boxes])
            total_ms += r.elapsed_ms
        s = ev.summary()
        results.append({'strategy': mode, 'map50_operating': s['map50'],
                        'precision': s['macro_precision'], 'recall': s['macro_recall'],
                        'f1': s['macro_f1'], 'avg_ms': round(total_ms / max(len(images), 1), 1)})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=None)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--skip-calib', action='store_true')
    ap.add_argument('--imgsz', type=int, default=640)
    args = ap.parse_args()
    cfg = infer_config()
    if args.weights:
        cfg['model'] = str(ROOT / args.weights) if not Path(args.weights).is_absolute() else args.weights
    predictor = FruitPredictor(cfg)
    names = data_config()['names']
    out = {'weights': cfg['model']}

    print('== COCO 评估 (test) ==', flush=True)
    coco = evaluate(cfg['model'], split='test', imgsz=args.imgsz,
                    name='battery_{0}_test'.format(Path(cfg['model']).stem))
    out['coco_test'] = {k: coco[k] for k in ('map50', 'map50_95', 'per_class')}

    if not args.skip_calib:
        print('== 阈值标定 (val) ==', flush=True)
        cal = calibrate(predictor, split='val', imgsz=args.imgsz, limit=args.limit)
        out['calibration'] = {'macro_f1': cal['macro_f1'], 'thresholds': cal['thresholds']}

    print('== 策略对比 (test, 工作点 conf=0.25) ==', flush=True)
    out['strategies'] = strategy_compare(predictor, names, args.limit)

    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / 'eval_battery.json').write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                  encoding='utf-8')
    md = ['# 评估电池结果', '', '## COCO (test)',
          'mAP50={0}  mAP50-95={1}'.format(coco['map50'], coco['map50_95']), '',
          '## 策略对比（工作点 conf=0.25，非 mAP 口径）', '',
          '| 策略 | P | R | F1 | 平均延迟(ms) |', '|---|---|---|---|---|']
    for s in out['strategies']:
        md.append('| {0} | {1} | {2} | {3} | {4} |'.format(
            s['strategy'], s['precision'], s['recall'], s['f1'], s['avg_ms']))
    (REPORT_DIR / 'eval_battery.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()