"""评估共用数据工具：YOLO 标签读取与图片枚举。"""
from pathlib import Path
from typing import List, Tuple

from ..core.config import DATA_DIR

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def list_images(split: str = 'test') -> List[Path]:
    d = DATA_DIR / 'images' / split
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def label_path(img: Path, split: str = 'test') -> Path:
    return DATA_DIR / 'labels' / split / (img.stem + '.txt')


def load_gt(label_path: Path, names, img_w: int, img_h: int) -> List[Tuple[str, Tuple]]:
    boxes = []
    if not label_path.exists():
        return boxes
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
            x1 = (cx - w / 2) * img_w
            y1 = (cy - h / 2) * img_h
            x2 = (cx + w / 2) * img_w
            y2 = (cy + h / 2) * img_h
            if 0 <= cid < len(names):
                boxes.append((names[cid], (x1, y1, x2, y2)))
    return boxes