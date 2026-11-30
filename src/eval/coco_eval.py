"""标准 COCO 协议检测评估（ultralytics 原生实现，论文主指标来源）。

与 src/eval/metrics.py 的分工：
  - 本模块：conf=0.001 全 PR 曲线，mAP50 / mAP50-95（COCO 主指标）、分类别 AP。
    这是论文表格中 "mAP" 的唯一合法口径。
  - metrics.py：固定工作阈值下的 P/R/F1（ operating-point 指标），用于部署档位对比。
    注意：在工作阈值处截断 PR 曲线再算 AP 会系统性低估 mAP，2.0 的 strategy_compare
    报告即存在此方法学问题，3.0 起两种口径分开报告、不再混用。

用法：
    python -m src.eval.coco_eval --weights models/best_v2.pt --split test
    python -m src.eval.coco_eval --weights runs/xxx/weights/best.pt --split val --imgsz 640
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import REPORT_DIR, data_config  # noqa: E402


def evaluate(weights: str, split: str = 'test', imgsz: int = 640, batch: int = 16,
             device=0, name: str = None, conf: float = 0.001, iou: float = 0.7,
             half: bool = False, plots: bool = True) -> dict:
    """在指定 split 上跑标准 val，返回并落盘结构化指标。"""
    from ultralytics import YOLO

    # 自定义模块（EMA 等）需在加载权重前完成注册
    import src.models_ext  # noqa: F401

    model = YOLO(str(weights))
    data = str(ROOT / 'configs' / 'data.yaml')
    run_name = name or 'coco_{0}_{1}'.format(Path(weights).stem, split)
    r = model.val(data=data, split=split, imgsz=imgsz, batch=batch, device=device,
                  conf=conf, iou=iou, max_det=300, half=half, plots=plots,
                  project=str(ROOT / 'runs' / 'eval'), name=run_name, exist_ok=True,
                  verbose=False)
    box = r.box
    names = data_config()['names']
    per_class = []
    for i, cls in enumerate(names):
        per_class.append({
            'class': cls,
            'ap50': round(float(box.ap50[i]), 4) if i < len(box.ap50) else None,
            'ap50_95': round(float(box.maps[i]), 4) if i < len(box.maps) else None,
            'precision': round(float(box.p[i]), 4) if i < len(box.p) else None,
            'recall': round(float(box.r[i]), 4) if i < len(box.r) else None,
        })
    out = {
        'weights': str(weights),
        'split': split,
        'imgsz': imgsz,
        'conf': conf,
        'nms_iou': iou,
        'map50': round(float(box.map50), 4),
        'map50_95': round(float(box.map), 4),
        'map75': round(float(box.map75), 4),
        'macro_precision_f1opt': round(float(box.mp), 4),
        'macro_recall_f1opt': round(float(box.mr), 4),
        'macro_f1_f1opt': round(float(box.mf1), 4) if hasattr(box, 'mf1') else None,
        'per_class': per_class,
        'speed_ms_per_img': {k: round(float(v), 2) for k, v in (r.speed or {}).items()},
        'run_dir': str(ROOT / 'runs' / 'eval' / run_name),
    }
    REPORT_DIR.mkdir(exist_ok=True)
    tag = '{0}_{1}'.format(Path(weights).stem, split)
    (REPORT_DIR / 'coco_{0}.json'.format(tag)).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    md = ['| 类别 | AP50 | AP50-95 | P(F1最优) | R(F1最优) |', '|---|---|---|---|---|']
    for c in per_class:
        md.append('| {0} | {1} | {2} | {3} | {4} |'.format(
            c['class'], c['ap50'], c['ap50_95'], c['precision'], c['recall']))
    md.append('')
    md.append('**mAP50 = {0}，mAP50-95 = {1}**（conf={2}，全 PR 曲线，{3} 集）'.format(
        out['map50'], out['map50_95'], conf, split))
    (REPORT_DIR / 'coco_{0}.md'.format(tag)).write_text('\n'.join(md), encoding='utf-8')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--split', default='test', choices=['val', 'test', 'train'])
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='0')
    ap.add_argument('--name', default=None)
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args()
    device = args.device if args.device == 'cpu' else int(args.device)
    out = evaluate(args.weights, args.split, args.imgsz, args.batch, device,
                   args.name, plots=not args.no_plots)
    print(json.dumps({k: out[k] for k in ('map50', 'map50_95', 'macro_precision_f1opt',
                                          'macro_recall_f1opt')}, ensure_ascii=False))


if __name__ == '__main__':
    main()