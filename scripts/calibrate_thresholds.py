"""在验证集上标定分类别 F1 最优阈值，写 configs/class_thresholds.json。
用法：python scripts/calibrate_thresholds.py --weights models/base_s_best.pt
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import infer_config  # noqa: E402
from src.eval.calibrate import calibrate  # noqa: E402
from src.inference.predictor import FruitPredictor  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=None)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args()
    cfg = infer_config()
    if args.weights:
        cfg['model'] = str(ROOT / args.weights) if not Path(args.weights).is_absolute() else args.weights
    predictor = FruitPredictor(cfg)
    out = calibrate(predictor, split='val', imgsz=args.imgsz, limit=args.limit)
    print(json.dumps(out['per_class'], ensure_ascii=False, indent=2))
    print('macro_f1 =', out['macro_f1'])
    print('已写入 configs/class_thresholds.json')


if __name__ == '__main__':
    main()