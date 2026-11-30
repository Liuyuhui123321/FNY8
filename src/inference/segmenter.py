"""检测引导的实例分割：为体积估算提供像素级掩膜轴长。

后端：
  geometric —— 几何回退（检测框内切椭圆），无需任何模型/下载，离线可用（默认）
  sam2      —— SAM2.1 盒提示分割（精度最高，需下载权重）
  fastsam   —— FastSAM 全图分割 + 按框匹配（速度快）

任何后端失败都逐目标回退到 None，由 shapes.axes_from_bbox 接管，保证流水线不中断。
权重缺失时自动尝试 hf-mirror 下载；下载失败则回退 geometric。
"""
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..core.config import MODEL_DIR

_MIRRORS = {
    'FastSAM-s.pt': 'https://hf-mirror.com/Ultralytics/YOLOv8/resolve/main/FastSAM-s.pt',
    'sam2.1_t.pt': 'https://hf-mirror.com/Ultralytics/YOLOv8/resolve/main/sam2.1_t.pt',
}


def _ensure_weights(name: str) -> Optional[Path]:
    p = MODEL_DIR / name
    if p.exists() and p.stat().st_size > 1e5:
        return p
    url = _MIRRORS.get(name)
    if not url:
        return None
    try:
        import urllib.request
        MODEL_DIR.mkdir(exist_ok=True)
        urllib.request.urlretrieve(url, str(p))
        if p.stat().st_size > 1e5:
            return p
    except Exception:
        pass
    return None


class FruitSegmenter:
    def __init__(self, backend: str = 'geometric', device=0):
        self.backend = backend
        self.device = device
        self.model = None
        self._ready = False

    def _load(self):
        if self._ready:
            return
        self._ready = True
        if self.backend == 'sam2':
            w = _ensure_weights('sam2.1_t.pt')
            if w:
                from ultralytics import SAM
                self.model = SAM(str(w))
        elif self.backend == 'fastsam':
            w = _ensure_weights('FastSAM-s.pt')
            if w:
                from ultralytics import FastSAM
                self.model = FastSAM(str(w))

    def segment(self, img_bgr: np.ndarray, dets: List) -> List[Optional[np.ndarray]]:
        """返回与 dets 等长的掩膜列表（HxW uint8，原图尺寸），失败项为 None。"""
        n = len(dets)
        if self.backend == 'geometric' or n == 0:
            return [None] * n
        self._load()
        if self.model is None:
            return [None] * n
        h, w = img_bgr.shape[:2]
        bboxes = [list(d.xyxy) for d in dets]
        try:
            if self.backend == 'sam2':
                r = self.model.predict(img_bgr, bboxes=bboxes, device=self.device,
                                       verbose=False)[0]
                masks = r.masks.data.cpu().numpy() if r.masks is not None else []
                out = []
                for i in range(n):
                    m = masks[i] if i < len(masks) else None
                    out.append(self._resize(m, h, w))
                return out
            # fastsam：全图分割后按框匹配
            r = self.model.predict(img_bgr, device=self.device, verbose=False)[0]
            all_masks = r.masks.data.cpu().numpy() if r.masks is not None else []
            return [self._match(all_masks, b, h, w) for b in bboxes]
        except Exception:
            return [None] * n

    @staticmethod
    def _resize(m, h, w):
        if m is None:
            return None
        import cv2
        m = (m > 0.5).astype(np.uint8)
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        return m

    @staticmethod
    def _match(all_masks, box, h, w):
        import cv2
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        best, best_score = None, 0.0
        for m in all_masks:
            mm = cv2.resize((m > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            area = mm.sum()
            if area < 20:
                continue
            inside = mm[y1:y2, x1:x2].sum()
            score = inside / area  # 掩膜落在框内的比例
            if score > best_score:
                best_score, best = score, mm
        return best if best_score > 0.5 else None