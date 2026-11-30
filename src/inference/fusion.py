"""加权框融合（Weighted Boxes Fusion, WBF）。

相对简单 NMS 的优势：NMS 只保留最高分框、丢弃其余；WBF 对同一目标的多个重叠框
（来自 TTA 多增强 / 切片多视图）按置信度加权平均坐标，定位更稳、置信度更校准，
密集小目标场景下可减少漏检与定位抖动。纯 numpy 实现，无额外依赖。

参考：Solovyev et al., Weighted Boxes Fusion (2019)。
"""
from typing import List

import numpy as np


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N,4) × (M,4) 的 IoU 矩阵。显式加轴，避免 numpy 把 (N,) 与 (M,) 广播成 (M,)。"""
    a = np.atleast_2d(np.asarray(a, dtype=float))
    b = np.atleast_2d(np.asarray(b, dtype=float))
    ax1, ay1, ax2, ay2 = a[:, 0, None], a[:, 1, None], a[:, 2, None], a[:, 3, None]
    bx1, by1, bx2, by2 = b[None, :, 0], b[None, :, 1], b[None, :, 2], b[None, :, 3]
    x1 = np.maximum(ax1, bx1)
    y1 = np.maximum(ay1, by1)
    x2 = np.minimum(ax2, bx2)
    y2 = np.minimum(ay2, by2)
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter + 1e-9
    return inter / union


def fuse_detections(dets: List, iou_thr: float = 0.55) -> List:
    """对同类重叠框做 WBF 融合。dets 为 Detection 列表（可来自多趟推理）。

    融合框坐标 = 置信度加权平均；融合置信度 = 簇内均值（不超过 1）。
    """
    if not dets:
        return dets
    from .predictor import Detection

    out = []
    classes = sorted({d.cls_id for d in dets})
    for cid in classes:
        sub = [d for d in dets if d.cls_id == cid]
        boxes = np.array([d.xyxy for d in sub], dtype=float)
        scores = np.array([d.conf for d in sub], dtype=float)
        order = np.argsort(-scores)
        clusters = []  # each: {'idx': [...], 'box': arr, 'score': float}
        for i in order:
            b = boxes[i]
            placed = False
            for cl in clusters:
                iou = _iou_matrix(b[None, :], cl['box'][None, :])[0, 0]
                if iou >= iou_thr:
                    cl['idx'].append(i)
                    w = scores[cl['idx']]
                    cl['box'] = np.average(boxes[cl['idx']], axis=0, weights=w)
                    cl['score'] = float(np.mean(w))
                    placed = True
                    break
            if not placed:
                clusters.append({'idx': [i], 'box': b.copy(), 'score': float(scores[i])})
        for cl in clusters:
            out.append(Detection(cls=sub[0].cls, conf=min(cl['score'], 1.0),
                                 xyxy=tuple(float(v) for v in cl['box']), cls_id=cid))
    out.sort(key=lambda d: -d.conf)
    return out