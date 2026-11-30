"""跨平台文件 IO 工具。

Windows 下 OpenCV 的 imread/imwrite 对非 ASCII 路径（如 "D:\\基于 YOLOv8 ..."）会静默失败，
返回 None / False 而不抛异常——曾导致 ArUco 标定卡"生成成功"但磁盘无文件。
本模块统一走 imencode + pathlib 字节读写，保证中文路径可靠落盘。
"""
from pathlib import Path
from typing import Optional, Union

import numpy as np


def imwrite(path: Union[str, Path], img: np.ndarray) -> bool:
    """写图片，支持中文路径。返回是否成功。"""
    import cv2

    p = Path(path)
    if not p.parent.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix or '.png'
    try:
        ok, buf = cv2.imencode(ext, img)
        if not ok:
            return False
        p.write_bytes(buf.tobytes())
        return True
    except Exception:
        return False


def imread(path: Union[str, Path]) -> Optional[np.ndarray]:
    """读图片（BGR），支持中文路径。失败返回 None。"""
    import cv2

    p = Path(path)
    if not p.is_file():
        return None
    try:
        buf = np.frombuffer(p.read_bytes(), np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def write_text(path: Union[str, Path], text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')
    return p