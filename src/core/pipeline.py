"""端到端分析流水线。

analyze     —— 2.0 兼容流水线（检测→计数→相对尺寸估重→营养）。
analyze_v3  —— 3.0 流水线：检测→分割→尺度恢复(ArUco/深度)→形状体积估重→
               蒙特卡洛不确定度→可食部营养汇总。逐果估重再求和（不再用中位数×数量），
               保留个体尺寸差异，输出重量与营养的 95% 置信区间。
"""
from typing import Dict, Optional

import numpy as np

from . import shapes
from .config import physical_priors
from .geometry import estimate_weight, pixel_scale_from_reference
from .nutrition import load_table, nutrition_for_item, summarize
from .scale import depth_corrected_scale, detect_aruco, manual_scale
from .uncertainty import aggregate_independent
from .weight import estimate_weight_v3


def _to_bgr(image):
    if isinstance(image, np.ndarray):
        return image
    from PIL import Image
    return np.array(Image.open(str(image)).convert('RGB'))[:, :, ::-1]


def analyze(predictor, image, cfg: Dict, table=None, stats=None,
            weight_mode: Optional[str] = None,
            ref_width_mm: Optional[float] = None,
            ref_pixel_width: Optional[float] = None,
            predict_opts: Optional[Dict] = None) -> Dict:
    """2.0 兼容入口。predict_opts 透传推理参数（请求级隔离，避免全局竞态）。"""
    table = table or load_table()
    stats = stats or {}
    weight_mode = weight_mode or cfg.get('weight_mode', 'relative')
    scale = None
    if weight_mode == 'absolute' and ref_width_mm and ref_pixel_width:
        scale = pixel_scale_from_reference(float(ref_width_mm), float(ref_pixel_width))
    result = predictor.predict(image, **(predict_opts or {}))
    img_w, img_h = result.image_size
    per_class = {}
    for d in result.boxes:
        per_class.setdefault(d.cls, []).append(d)
    items = []
    for cls, dets in per_class.items():
        if cls not in table:
            continue
        weights, sources, diameters = [], set(), []
        for d in dets:
            bw = d.xyxy[2] - d.xyxy[0]
            bh = d.xyxy[3] - d.xyxy[1]
            est = estimate_weight(cls, bw, bh, img_w, img_h, stats,
                                  table[cls]['portion_g'], weight_mode, scale)
            weights.append(est['weight_g'])
            sources.add(est['source'])
            if est['diameter_mm']:
                diameters.append(est['diameter_mm'])
        weights.sort()
        unit_weight = weights[len(weights) // 2]
        unit_range = max(abs(weights[-1] - weights[0]) / 2 if len(weights) > 1 else 0.0,
                         unit_weight * 0.2)
        source = 'absolute' if 'absolute' in sources else ('relative' if 'relative' in sources else 'prior')
        item = nutrition_for_item(cls, len(dets), unit_weight, table, source, unit_range)
        if diameters:
            item['diameter_mm'] = round(sum(diameters) / len(diameters), 1)
        item['avg_conf'] = round(sum(d.conf for d in dets) / len(dets), 3)
        items.append(item)
    items.sort(key=lambda i: -i['count'])
    return {
        'detections': result.as_dict()['boxes'], 'counts': result.counts,
        'nutrition': items, 'totals': summarize(items),
        'elapsed_ms': round(result.elapsed_ms, 2), 'strategy': result.mode,
        'weight_mode': weight_mode, 'image_size': [img_w, img_h],
    }


def analyze_v3(predictor, image, cfg: Dict, table=None, priors=None, stats=None,
               weight_mode: str = 'geometric', ref_width_mm: Optional[float] = None,
               ref_pixel_width: Optional[float] = None, marker_side_mm: float = 60.0,
               segmenter=None, depth_model=None, predict_opts: Optional[Dict] = None) -> Dict:
    """3.0 主入口。image 可为 BGR ndarray 或路径。predict_opts 请求级推理参数。"""
    table = table or load_table()
    priors = priors or physical_priors()
    stats = stats or {}
    unc = priors.get('uncertainty', {})
    img = _to_bgr(image)

    result = predictor.predict(img, **(predict_opts or {}))
    img_w, img_h = result.image_size
    dets = result.boxes

    # ---- 尺度恢复 ----
    scale_info = None
    disp = None
    if weight_mode in ('geometric', 'geometric_depth'):
        scale_info = detect_aruco(img, marker_side_mm)
        if scale_info is None and ref_width_mm and ref_pixel_width:
            scale_info = manual_scale(float(ref_width_mm), float(ref_pixel_width))
        if weight_mode == 'geometric_depth' and depth_model is not None and scale_info:
            try:
                disp = depth_model.predict(img)
            except Exception:
                disp = None

    # ---- 分割 ----
    masks = [None] * len(dets)
    if segmenter is not None and dets:
        try:
            masks = segmenter.segment(img, dets)
        except Exception:
            masks = [None] * len(dets)

    # ---- 逐果估重 ----
    per_class = {}
    det_records = []
    for d, mask in zip(dets, masks):
        cls = d.cls
        if cls not in table:
            continue
        cls_prior = priors.get(cls, {})
        axes = shapes.axes_from_mask(mask, d.xyxy) if mask is not None \
            else shapes.axes_from_bbox(d.xyxy, cls, cls_prior)
        si, has_depth = scale_info, False
        if disp is not None and scale_info is not None:
            si = depth_corrected_scale(scale_info['mm_per_px'], disp,
                                       scale_info['bbox'], d.xyxy)
            si['source'] = scale_info.get('source', 'aruco')
            has_depth = True
        w = estimate_weight_v3(cls, axes, si, cls_prior, unc, weight_mode,
                               stats, img_w, img_h, table[cls]['portion_g'], has_depth)
        per_class.setdefault(cls, []).append(w)
        rec = {'class': cls, 'conf': round(d.conf, 4),
               'xyxy': [round(v, 1) for v in d.xyxy],
               'weight_g': w['weight_g'], 'weight_std': w.get('weight_std'),
               'weight_ci95': w['weight_ci95'],
               'edible_weight_g': w['edible_weight_g'], 'source': w['source'],
               'volume_cm3': w.get('volume_cm3'), 'shape_model': w.get('shape_model'),
               'diameter_mm': w.get('diameter_mm'), 'axes_source': w.get('axes_source'),
               'mm_per_px': w.get('mm_per_px')}
        det_records.append(rec)

    # ---- 类别聚合（逐果求和 + 独立方差合成） ----
    items = []
    for cls, ws in per_class.items():
        count = len(ws)
        agg = aggregate_independent([w['weight_g'] for w in ws], [w['weight_std'] for w in ws])
        unit_w = agg['mean'] / count
        unit_edible = sum(w['edible_weight_g'] for w in ws) / count
        unit_range = (agg['ci95_high'] - agg['ci95_low']) / 2 / count
        source = ws[0]['source']
        item = nutrition_for_item(cls, count, unit_w, table, source, unit_range,
                                  unit_edible_g=unit_edible,
                                  weight_std=agg['std'] / count,
                                  edible_std=0.05)
        item['total_weight_ci95'] = [round(agg['ci95_low'], 1), round(agg['ci95_high'], 1)]
        diam = [w['diameter_mm'] for w in ws if w.get('diameter_mm')]
        if diam:
            item['diameter_mm'] = round(sum(diam) / len(diam), 1)
        item['avg_conf'] = round(sum(d.conf for d in dets if d.cls == cls) / count, 3)
        items.append(item)
    items.sort(key=lambda i: -i['count'])

    counts = {}
    for r in det_records:
        counts[r['class']] = counts.get(r['class'], 0) + 1
    return {
        'detections': det_records, 'counts': counts,
        'nutrition': items, 'totals': summarize(items),
        'elapsed_ms': round(result.elapsed_ms, 2), 'strategy': result.mode,
        'weight_mode': weight_mode, 'image_size': [img_w, img_h],
        'scale_info': scale_info, 'has_depth': disp is not None,
        'segmented': segmenter is not None,
    }