"""临时诊断：打印 BboxLoss 内部量纲与数值，定位 box_loss 异常。用完即删。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import src.models_ext as ext  # noqa: E402

ext.install_loss('mpdiou')
import ultralytics.utils.loss as L  # noqa: E402

orig_forward = L.BboxLoss.forward
COUNT = {'n': 0}


def dbg(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
        target_scores_sum, fg_mask, imgsz, stride):
    if COUNT['n'] < 3:
        COUNT['n'] += 1
        fm = fg_mask.nonzero(as_tuple=True)
        w = target_scores[fm].sum(-1, keepdim=True)
        iou = L.bbox_iou(pred_bboxes[fm], target_bboxes[fm], xywh=False, CIoU=True)
        print('DBG fg={0} tss={1:.3f} w_sum={2:.3f} iou[{3:.3f},{4:.3f}] '
              'pred_range[{5:.1f},{6:.1f}] tgt_range[{7:.1f},{8:.1f}]'.format(
                  fm[0].numel(), float(target_scores_sum), float(w.sum()),
                  float(iou.min()), float(iou.max()),
                  float(pred_bboxes.min()), float(pred_bboxes.max()),
                  float(target_bboxes.min()), float(target_bboxes.max())), flush=True)
    r = orig_forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                     target_scores, target_scores_sum, fg_mask, imgsz, stride)
    if COUNT['n'] <= 3:
        print('DBG ret loss_iou={0:.4f} loss_dfl={1:.4f}'.format(float(r[0]), float(r[1])), flush=True)
    return r


L.BboxLoss.forward = dbg

inner = L.bbox_iou
LOG = {'n': 0}


def logwrap(box1, box2, **kw):
    r = inner(box1, box2, **kw)
    if LOG['n'] < 6:
        LOG['n'] += 1
        print('CALL xywh={0} CIoU={1} dt={2}/{3} n={4} out[{5:.3f},{6:.3f}] mean={7:.3f}'.format(
            kw.get('xywh'), kw.get('CIoU'), box1.dtype, box2.dtype, box1.shape[0],
            float(r.min()), float(r.max()), float(r.mean())), flush=True)
    return r


L.bbox_iou = logwrap

from ultralytics import YOLO  # noqa: E402

m = YOLO(str(ROOT / 'configs' / 'models' / 'yolov8s-p2-ema.yaml'))
m.train(data=str(ROOT / 'configs' / 'data.yaml'), epochs=1, fraction=0.005, batch=8,
        imgsz=640, workers=0, device=0, project=str(ROOT / 'runs'), name='dbg_loss',
        exist_ok=True, val=False, plots=False, amp=True,
        pretrained=str(ROOT / 'models' / 'yolov8s.pt'),
        optimizer='SGD', lr0=0.01, verbose=False, save=False)