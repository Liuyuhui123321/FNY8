"""引导式重量真值采集（厨房秤 + ArUco 参考物）。

采集规范（详见 docs/weight_gt_protocol.md）：
  1. 打印 docs/aruco_a4_sheet.png 中的标记（100% 比例，边长 60mm）
  2. 水果与标记同平面、标记完整可见、俯拍减少透视
  3. 厨房秤称整果重量（g），逐果拍照
运行本脚本：对文件夹内每张图检出实例，提示输入实测重量，自动写 GT csv（含 bbox 便于匹配）。

用法：python scripts/collect_weight_gt.py --folder samples/gt_photos
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import infer_config, physical_priors  # noqa: E402
from src.core.nutrition import load_table  # noqa: E402
from src.core.pipeline import analyze_v3  # noqa: E402
from src.inference.predictor import FruitPredictor  # noqa: E402

GT = ROOT / 'data' / 'weight_gt' / 'weight_gt.csv'
FIELDS = ['image', 'class', 'gt_g', 'x1', 'y1', 'x2', 'y2', 'note']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folder', required=True)
    ap.add_argument('--weights', default=None)
    ap.add_argument('--marker-side-mm', type=float, default=60.0)
    args = ap.parse_args()
    folder = Path(args.folder)
    images = sorted(p for p in folder.iterdir()
                    if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    if not images:
        print('文件夹无图片:', folder)
        return
    cfg = infer_config()
    if args.weights:
        cfg['model'] = str(ROOT / args.weights)
    predictor = FruitPredictor(cfg)
    table, priors = load_table(), physical_priors()

    GT.parent.mkdir(parents=True, exist_ok=True)
    exists = GT.exists() and GT.stat().st_size > 0
    with open(GT, 'a', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        for img in images:
            res = analyze_v3(predictor, str(img), cfg, table=table, priors=priors,
                             weight_mode='geometric', marker_side_mm=args.marker_side_mm)
            if not res.get('scale_info'):
                print('[{0}] 未检测到 ArUco 标记，跳过（请确保标记入镜）'.format(img.name))
                continue
            print('\n[{0}] 检出 {1} 个目标，尺度 {2:.4f} mm/px'.format(
                img.name, len(res['detections']), res['scale_info']['mm_per_px']))
            for i, d in enumerate(res['detections']):
                est = d['weight_g']
                ans = input('  #{0} {1} 估重{2}g bbox={3} 输入实测重量g（s跳过）: '.format(
                    i, d['class'], est, [int(v) for v in d['xyxy']])).strip()
                if ans.lower() in ('s', ''):
                    continue
                try:
                    gt_g = float(ans)
                except ValueError:
                    print('  无效输入，跳过')
                    continue
                x1, y1, x2, y2 = d['xyxy']
                writer.writerow({'image': img.name, 'class': d['class'], 'gt_g': gt_g,
                                 'x1': round(x1, 1), 'y1': round(y1, 1),
                                 'x2': round(x2, 1), 'y2': round(y2, 1), 'note': ''})
                f.flush()
    print('\n已追加到', GT)


if __name__ == '__main__':
    main()