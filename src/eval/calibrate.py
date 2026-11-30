"""分类别置信度阈值标定：在验证集上搜索各类 F1 最优工作点。

商业级做法：不同类别的最优置信度阈值不同（葡萄密集小目标宜低、西瓜大目标宜高），
统一阈值会牺牲少数类。本模块在 val 上以 0.05 低阈值收集全部预测，按 IoU 匹配判定
TP/FP，再对每类扫描阈值网格取 F1 最大者，写 configs/class_thresholds.json，
推理器自动加载。注意：标定只用 val，不碰 test，避免测试集泄漏。
"""
import json
from typing import Dict, List

from ..core.config import CONFIG_DIR, data_config
from .data_utils import label_path, list_images, load_gt
from .metrics import DetEvaluator


def calibrate(predictor, split: str = 'val', imgsz: int = 640,
              grid: List[float] = None, limit: int = None) -> Dict:
    names = data_config()['names']
    grid = grid or [round(0.05 + 0.025 * i, 3) for i in range(21)]  # 0.05~0.55
    ev = DetEvaluator(names)
    images = list_images(split)
    if limit:
        images = images[:limit]
    for img in images:
        r = predictor.predict(str(img), mode='fast', conf=0.05, imgsz=imgsz)
        w, h = r.image_size
        gt = load_gt(label_path(img, split), names, w, h)
        ev.add_image(gt, [(d.cls, d.conf, d.xyxy) for d in r.boxes])

    thresholds, per_class = {}, {}
    for cls in names:
        recs = ev.records.get(cls, [])
        gt = ev.gt_count.get(cls, 0)
        best_t, best_f1, best_pr = 0.25, -1.0, (0.0, 0.0)
        for t in grid:
            tp = sum(1 for c, is_tp in recs if c >= t and is_tp)
            fp = sum(1 for c, is_tp in recs if c >= t and not is_tp)
            fn = gt - tp
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            if f1 > best_f1:
                best_t, best_f1, best_pr = t, f1, (p, r)
        thresholds[cls] = best_t
        per_class[cls] = {'threshold': best_t, 'f1': round(best_f1, 4),
                          'precision': round(best_pr[0], 4), 'recall': round(best_pr[1], 4),
                          'gt': gt}
    macro_f1 = sum(v['f1'] for v in per_class.values()) / max(len(per_class), 1)
    out = {'thresholds': thresholds, 'macro_f1': round(macro_f1, 4),
           'per_class': per_class, 'split': split, 'grid': grid,
           'images': len(images)}
    CONFIG_DIR.mkdir(exist_ok=True)
    (CONFIG_DIR / 'class_thresholds.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    return out