"""检测结果评估：VOC 风格 IoU 匹配、分类别精确率/召回率/F1 与非插值 AP50。"""
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

IOU_THRESH = 0.5


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class DetEvaluator:
    """按图片累积预测与标注，最后统一计算指标。"""

    def __init__(self, class_names: List[str]):
        self.class_names = class_names
        self.gt_count = defaultdict(int)
        self.records = defaultdict(list)   # class -> [(conf, is_tp)]

    def add_image(self, gt_boxes: List[Tuple[str, Sequence[float]]],
                  pred_boxes: List[Tuple[str, float, Sequence[float]]]):
        matched = {name: [False] * sum(1 for g in gt_boxes if g[0] == name) for name in self.class_names}
        gt_index = {name: [g[1] for g in gt_boxes if g[0] == name] for name in self.class_names}
        for name, boxes in gt_index.items():
            self.gt_count[name] += len(boxes)

        preds_sorted = sorted(pred_boxes, key=lambda p: -p[1])
        for cls, conf, box in preds_sorted:
            if cls not in gt_index:
                continue
            boxes = gt_index[cls]
            if not boxes:
                self.records[cls].append((conf, False))
                continue
            ious = [iou(box, g) for g in boxes]
            best = int(max(range(len(ious)), key=lambda i: ious[i]))
            if ious[best] >= IOU_THRESH and not matched[cls][best]:
                matched[cls][best] = True
                self.records[cls].append((conf, True))
            else:
                self.records[cls].append((conf, False))

    def _ap50(self, cls: str) -> float:
        recs = self.records.get(cls, [])
        total_gt = self.gt_count.get(cls, 0)
        if not recs or total_gt == 0:
            return 0.0
        recs = sorted(recs, key=lambda r: -r[0])
        tp_cum = 0
        fp_cum = 0
        precisions = []
        recalls = []
        for conf, is_tp in recs:
            if is_tp:
                tp_cum += 1
            else:
                fp_cum += 1
            precisions.append(tp_cum / (tp_cum + fp_cum))
            recalls.append(tp_cum / total_gt)
        # 全点插值
        ap = 0.0
        prev_r = 0.0
        for i in range(len(recalls)):
            r = recalls[i]
            p = max(precisions[i:])
            ap += p * max(0.0, r - prev_r)
            prev_r = max(prev_r, r)
        return ap

    def summary(self) -> Dict:
        rows = []
        for cls in self.class_names:
            recs = self.records.get(cls, [])
            tp = sum(1 for r in recs if r[1])
            fp = len(recs) - tp
            fn = self.gt_count.get(cls, 0) - tp
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            rows.append({
                'class': cls,
                'gt': self.gt_count.get(cls, 0),
                'tp': tp,
                'fp': fp,
                'fn': fn,
                'precision': round(p, 4),
                'recall': round(r, 4),
                'f1': round(f1, 4),
                'ap50': round(self._ap50(cls), 4),
            })
        if rows:
            macro_p = sum(r['precision'] for r in rows) / len(rows)
            macro_r = sum(r['recall'] for r in rows) / len(rows)
            macro_f1 = sum(r['f1'] for r in rows) / len(rows)
            map50 = sum(r['ap50'] for r in rows) / len(rows)
        else:
            macro_p = macro_r = macro_f1 = map50 = 0.0
        return {
            'classes': rows,
            'macro_precision': round(macro_p, 4),
            'macro_recall': round(macro_r, 4),
            'macro_f1': round(macro_f1, 4),
            'map50': round(map50, 4),
            'total_gt': sum(self.gt_count.values()),
            'total_pred': sum(len(v) for v in self.records.values()),
        }
