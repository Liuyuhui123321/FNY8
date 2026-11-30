"""统一推理器：支持 fast / tta / slice 三种策略与分类别阈值。"""
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Detection:
    cls: str
    conf: float
    xyxy: tuple
    cls_id: int = 0


@dataclass
class PredictResult:
    boxes: List[Detection] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    mode: str = 'fast'
    image_size: tuple = (0, 0)

    def as_dict(self):
        return {
            'boxes': [
                {'class': d.cls, 'conf': round(d.conf, 4), 'xyxy': [round(v, 1) for v in d.xyxy]}
                for d in self.boxes
            ],
            'counts': self.counts,
            'elapsed_ms': round(self.elapsed_ms, 2),
            'mode': self.mode,
            'image_size': list(self.image_size),
        }


class FruitPredictor:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        import src.models_ext  # noqa: F401  自定义模块注册（加载含 EMA 的权重前必需）
        self.model = YOLO(cfg['model'])
        self.names = self.model.names if isinstance(self.model.names, dict) else dict(enumerate(self.model.names))
        self.class_conf = {str(k): float(v) for k, v in (cfg.get('class_conf') or {}).items()}
        # 验证集标定的分类别 F1 最优阈值（若存在则覆盖手工配置）
        cal = ROOT / 'configs' / 'class_thresholds.json'
        if cal.exists():
            import json
            with open(cal, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for k, v in (data.get('thresholds') or {}).items():
                self.class_conf[str(k)] = float(v)

    # ---------- 内部工具 ----------
    def _keep(self, cls_name: str, conf: float, global_conf: float) -> bool:
        thres = self.class_conf.get(cls_name, global_conf)
        return conf >= thres

    def _collect(self, result, global_conf: float, offset=(0, 0)) -> List[Detection]:
        out = []
        names = result.names if isinstance(result.names, dict) else dict(enumerate(result.names))
        if result.boxes is None:
            return out
        for b in result.boxes:
            cls_id = int(b.cls[0])
            name = str(names.get(cls_id, cls_id))
            conf = float(b.conf[0])
            if not self._keep(name, conf, global_conf):
                continue
            xy = [float(v) for v in b.xyxy[0].tolist()]
            xy[0] += offset[0]
            xy[2] += offset[0]
            xy[1] += offset[1]
            xy[3] += offset[1]
            out.append(Detection(cls=name, conf=conf, xyxy=tuple(xy), cls_id=cls_id))
        return out

    @staticmethod
    def _nms(dets: List[Detection], iou_thres: float) -> List[Detection]:
        if not dets:
            return dets
        import torch
        from torchvision.ops import nms

        keep_all: List[Detection] = []
        classes = sorted({d.cls_id for d in dets})
        for cid in classes:
            sub = [d for d in dets if d.cls_id == cid]
            if not sub:
                continue
            boxes = torch.tensor([d.xyxy for d in sub], dtype=torch.float32)
            scores = torch.tensor([d.conf for d in sub], dtype=torch.float32)
            idx = nms(boxes, scores, iou_thres).tolist()
            keep_all.extend(sub[i] for i in idx)
        keep_all.sort(key=lambda d: -d.conf)
        return keep_all

    @staticmethod
    def _tiles(img_w: int, img_h: int, size: int, overlap: float):
        step = max(int(size * (1.0 - overlap)), 1)
        xs = list(range(0, max(img_w - size, 0) + 1, step)) or [0]
        ys = list(range(0, max(img_h - size, 0) + 1, step)) or [0]
        if xs[-1] + size < img_w:
            xs.append(max(img_w - size, 0))
        if ys[-1] + size < img_h:
            ys.append(max(img_h - size, 0))
        return xs, ys, size

    def _counts(self, dets: List[Detection]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for d in dets:
            counts[d.cls] = counts.get(d.cls, 0) + 1
        return counts

    # ---------- 对外接口 ----------
    def predict(self, source, mode: Optional[str] = None, conf: Optional[float] = None,
                iou: Optional[float] = None, imgsz: Optional[int] = None) -> PredictResult:
        mode = mode or self.cfg.get('strategy', 'fast')
        conf = float(conf if conf is not None else self.cfg.get('conf', 0.25))
        iou = float(iou if iou is not None else self.cfg.get('iou', 0.6))
        imgsz = int(imgsz if imgsz is not None else self.cfg.get('imgsz', 640))
        max_det = int(self.cfg.get('max_det', 300))
        device = self.cfg.get('device', 0)

        if isinstance(source, np.ndarray):
            img = source
        else:
            # 用 PIL 读图，避免 OpenCV 在中文路径下 imread 失败
            from PIL import Image
            img = np.array(Image.open(str(source)).convert('RGB'))[:, :, ::-1]
        img_h, img_w = img.shape[:2]

        t0 = time.perf_counter()
        if mode == 'slice':
            dets = self._predict_slice(img, conf, iou, imgsz, max_det, device)
        elif mode == 'wbf_tta':
            dets = self._predict_tta_wbf(img, conf, iou, imgsz, max_det, device)
        elif mode == 'tta':
            r = self.model.predict(img, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det,
                                   augment=True, device=device, verbose=False)[0]
            dets = self._collect(r, conf)
        else:
            r = self.model.predict(img, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det,
                                   device=device, verbose=False)[0]
            dets = self._collect(r, conf)
        elapsed = (time.perf_counter() - t0) * 1000.0

        return PredictResult(boxes=dets, counts=self._counts(dets),
                             elapsed_ms=elapsed, mode=mode, image_size=(img_w, img_h))

    def _predict_slice(self, img, conf, iou, imgsz, max_det, device) -> List[Detection]:
        slice_size = int(self.cfg.get('slice_size', imgsz))
        overlap = float(self.cfg.get('slice_overlap', 0.2))
        img_h, img_w = img.shape[:2]
        xs, ys, size = self._tiles(img_w, img_h, slice_size, overlap)

        dets: List[Detection] = []
        # 全图先跑一次，保证大目标不被切片截断
        r = self.model.predict(img, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det,
                               device=device, verbose=False)[0]
        dets.extend(self._collect(r, conf))

        crops = []
        offsets = []
        for y in ys:
            for x in xs:
                crop = img[y:y + size, x:x + size]
                if crop.size == 0:
                    continue
                crops.append(crop)
                offsets.append((x, y))

        batch = 4 if device != 'cpu' else 1
        for i in range(0, len(crops), batch):
            rs = self.model.predict(crops[i:i + batch], conf=conf, iou=iou, imgsz=imgsz,
                                    max_det=max_det, device=device, verbose=False)
            for j, r in enumerate(rs):
                dets.extend(self._collect(r, conf, offsets[i + j]))
        if self.cfg.get('fusion', 'nms') == 'wbf':
            from .fusion import fuse_detections
            return fuse_detections(dets, iou_thr=0.55)
        return self._nms(dets, iou)

    def _predict_tta_wbf(self, img, conf, iou, imgsz, max_det, device) -> List[Detection]:
        """多趟显式 TTA（原图 + 水平翻转 + 1.25 倍尺度）后 WBF 融合。"""
        import cv2
        from .fusion import fuse_detections

        h, w = img.shape[:2]
        dets: List[Detection] = []
        # 原图
        r = self.model.predict(img, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det,
                               device=device, verbose=False)[0]
        dets.extend(self._collect(r, conf))
        # 水平翻转（坐标镜像还原）
        flip = img[:, ::-1, :]
        r = self.model.predict(flip, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det,
                               device=device, verbose=False)[0]
        for d in self._collect(r, conf):
            x1, y1, x2, y2 = d.xyxy
            dets.append(Detection(cls=d.cls, conf=d.conf,
                                  xyxy=(w - x2, y1, w - x1, y2), cls_id=d.cls_id))
        # 1.25 倍尺度（坐标缩放还原）
        sc = 1.25
        big = cv2.resize(img, (int(w * sc), int(h * sc)))
        r = self.model.predict(big, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det,
                               device=device, verbose=False)[0]
        for d in self._collect(r, conf):
            dets.append(Detection(cls=d.cls, conf=d.conf,
                                  xyxy=tuple(v / sc for v in d.xyxy), cls_id=d.cls_id))
        return fuse_detections(dets, iou_thr=0.55)
