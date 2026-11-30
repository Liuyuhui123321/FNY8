"""推理策略对比实验：基线、TTA、切片、阈值扫描、分类别阈值。

在独立测试集（457 张）上逐图推理并累积统计，输出 reports/strategy_compare.json 与 markdown 表。
用法：
    python scripts/eval_strategies.py --experiments E0 E1 E2 E4
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from src.core.config import infer_config, data_config, REPORT_DIR  # noqa: E402
from src.eval.metrics import DetEvaluator  # noqa: E402
from src.inference.predictor import FruitPredictor  # noqa: E402

DATA = ROOT / 'data' / 'fruit_det'
IMG_DIR = DATA / 'images' / 'test'
LBL_DIR = DATA / 'labels' / 'test'


def load_gt(label_path: Path, names, img_w, img_h):
    boxes = []
    if not label_path.exists():
        return boxes
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            boxes.append((names[cid], (x1, y1, x2, y2)))
    return boxes


EXPERIMENTS = {
    'E0': dict(mode='fast', conf=None, note='基线：默认阈值，单尺度全图'),
    'E1': dict(mode='tta', conf=None, note='基线加测试时增强'),
    'E2': dict(mode='slice', conf=None, note='基线加切片推理 640/0.2'),
    'E3': dict(mode='slice', conf=None, note='切片推理 320/0.25（原图 640，真正切分）', slice_size=320, slice_overlap=0.25),
    'E4a': dict(mode='fast', conf=0.15, note='宽松阈值 0.15'),
    'E4b': dict(mode='fast', conf=0.40, note='严格阈值 0.40'),
    'E5': dict(mode='slice', conf=0.18, note='切片推理 320 加放宽阈值', slice_size=320, slice_overlap=0.25),
    'E6': dict(mode='tta', conf=None, imgsz=768, note='测试时增强 + 推理分辨率 768'),
    'E7': dict(mode='tta', conf=None, imgsz=896, note='测试时增强 + 推理分辨率 896'),
}


def run_one(name, spec, predictor, names, images, limit=None):
    ev = DetEvaluator(names)
    total_ms = 0.0
    if limit:
        images = images[:limit]
    for i, img_path in enumerate(images):
        lbl = LBL_DIR / (img_path.stem + '.txt')
        saved = {k: predictor.cfg.get(k) for k in ('slice_size', 'slice_overlap')}
        if 'slice_size' in spec:
            predictor.cfg['slice_size'] = spec['slice_size']
            predictor.cfg['slice_overlap'] = spec['slice_overlap']
        result = predictor.predict(str(img_path), mode=spec['mode'], conf=spec['conf'],
                                   imgsz=spec.get('imgsz'))
        for k, v in saved.items():
            predictor.cfg[k] = v
        w, h = result.image_size
        gt = load_gt(lbl, names, w, h)
        total_ms += result.elapsed_ms
        ev.add_image(gt, [(d.cls, d.conf, d.xyxy) for d in result.boxes])
        if (i + 1) % 100 == 0:
            print('  {0} {1}/{2}'.format(name, i + 1, len(images)), flush=True)
    s = ev.summary()
    s['experiment'] = name
    s['note'] = spec['note']
    s['avg_elapsed_ms'] = round(total_ms / max(len(images), 1), 1)
    s['images'] = len(images)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiments', nargs='+', default=['E0', 'E1', 'E2', 'E4a', 'E4b', 'E5'])
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out', default='strategy_compare')
    args = ap.parse_args()

    cfg = infer_config()
    names = list(data_config()['names'])
    predictor = FruitPredictor(cfg)
    images = sorted([p for p in IMG_DIR.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')])
    print('测试图片数:', len(images), flush=True)

    results = []
    t_start = time.time()
    for name in args.experiments:
        spec = EXPERIMENTS[name]
        print('\n===== {0} {1} ====='.format(name, spec['note']), flush=True)
        r = run_one(name, spec, predictor, names, images, args.limit)
        results.append(r)
        print('  mAP50={0}  P={1}  R={2}  F1={3}  平均耗时={4}ms'.format(
            r['map50'], r['macro_precision'], r['macro_recall'], r['macro_f1'], r['avg_elapsed_ms']), flush=True)

    REPORT_DIR.mkdir(exist_ok=True)
    out_json = REPORT_DIR / (args.out + '.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    md = ['| 实验 | 配置 | mAP50 | P | R | F1 | 平均耗时(ms) |', '|---|---|---|---|---|---|---|']
    for r in results:
        md.append('| {0} | {1} | {2} | {3} | {4} | {5} | {6} |'.format(
            r['experiment'], r['note'], r['map50'], r['macro_precision'],
            r['macro_recall'], r['macro_f1'], r['avg_elapsed_ms']))
    out_md = REPORT_DIR / (args.out + '.md')
    out_md.write_text('\n'.join(md), encoding='utf-8')
    print('\n总耗时 {0:.1f}s'.format(time.time() - t_start))
    print('saved:', out_json)
    print('\n'.join(md))


if __name__ == '__main__':
    main()
