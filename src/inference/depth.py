"""单目相对深度估计（Depth Anything V2，可选增强）。

用途：果与参考物不在同一平面时，用相对视差把参考物尺度传递到果平面。
输出为相对逆深度（视差），值越大越近，非_metric_深度——因此只做尺度比值传递，
不单独用于绝对测距（绝对尺度仍由 ArUco/参考物提供）。

依赖 transformers（已安装）。模型权重首次使用经 HF 镜像下载；不可用时优雅降级，
流水线自动退回同平面假设并增大不确定度。设置 HF_ENDPOINT=https://hf-mirror.com 加速。
"""
import os
from typing import Optional

import numpy as np


class DepthEstimator:
    def __init__(self, model_name: str = 'depth-anything/Depth-Anything-V2-Small-hf',
                 device: int = 0):
        self.model_name = model_name
        self.device = device
        self._pipe = None
        self._failed = False

    def _load(self):
        if self._pipe is not None or self._failed:
            return
        os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        try:
            from transformers import pipeline
            self._pipe = pipeline('depth-estimation', model=self.model_name,
                                  device=self.device)
        except Exception:
            self._failed = True
            self._pipe = None

    def predict(self, img_bgr: np.ndarray) -> Optional[np.ndarray]:
        """返回原图尺寸的相对视差图（float32）。失败返回 None。"""
        self._load()
        if self._pipe is None:
            return None
        try:
            from PIL import Image
            rgb = img_bgr[:, :, ::-1]
            out = self._pipe(Image.fromarray(rgb))
            disp = np.array(out['depth'], dtype=np.float32)
            if disp.shape[:2] != img_bgr.shape[:2]:
                import cv2
                disp = cv2.resize(disp, (img_bgr.shape[1], img_bgr.shape[0]))
            return disp
        except Exception:
            return None

    @property
    def available(self) -> bool:
        self._load()
        return self._pipe is not None