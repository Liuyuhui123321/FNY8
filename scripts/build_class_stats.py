"""从训练标注中统计各类别边界框中位面积，作为“标准果”参照。

标注为 YOLO 格式：class cx cy w h（均为归一化值）。
输出 configs/class_stats.json，供 geometry.py 使用。
其中 reference_diameter_mm 为初值，需用实测样本标定后替换。
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / 'data' / 'fruit_det' / 'labels' / 'train'
OUT = ROOT / 'configs' / 'class_stats.json'

NAMES = ['apple', 'banana', 'grape', 'orange', 'pineapple', 'watermelon']

# 参考等效直径初值（毫米），按常见商品果尺寸取值，待实测标定
REF_DIAMETER = {
    'apple': 75.0,
    'banana': 190.0,
    'grape': 18.0,
    'orange': 70.0,
    'pineapple': 200.0,
    'watermelon': 250.0,
}


def main():
    areas = defaultdict(list)
    for f in LABEL_DIR.glob('*.txt'):
        with open(f, 'r', encoding='utf-8') as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                w = float(parts[3])
                h = float(parts[4])
                if 0 <= cls_id < len(NAMES):
                    areas[NAMES[cls_id]].append(w * h)

    stats = {}
    for name in NAMES:
        vals = areas.get(name, [])
        if not vals:
            continue
        vals_sorted = sorted(vals)
        stats[name] = {
            'instances': len(vals),
            'median_area_norm': round(statistics.median(vals), 6),
            'mean_area_norm': round(statistics.mean(vals), 6),
            'p25_area_norm': round(vals_sorted[int(len(vals) * 0.25)], 6),
            'p75_area_norm': round(vals_sorted[int(len(vals) * 0.75)], 6),
            'reference_diameter_mm': REF_DIAMETER.get(name),
            'calibrated': False,
        }

    with open(OUT, 'w', encoding='utf-8') as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    for name in NAMES:
        if name in stats:
            s = stats[name]
            print('{0:12s} n={1:6d} median={2:.5f} mean={3:.5f}'.format(
                name, s['instances'], s['median_area_norm'], s['mean_area_norm']))
    print('saved:', OUT)


if __name__ == '__main__':
    main()
