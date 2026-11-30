"""生成可打印 ArUco 参考物 + 合成尺度自检图。

产出：
  docs/aruco_marker_60mm.png   单标记（按实际尺寸打印，边长 60mm）
  docs/aruco_a4_sheet.png      A4 排版（含打印说明）
  samples/synthetic_scale.png  合成自检图：已知 mm/px 的标记 + 已知尺寸椭圆

--validate 运行合成自检：验证 detect_aruco 恢复的 mm/px 与椭圆轴长换算误差，
无需真实相机即可端到端校验"尺度恢复→形状轴长→体积"链路（论文可复现性自检）。

用法：python scripts/make_aruco.py --side-mm 60 --dpi 300 --validate
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.core.config import DOCS_DIR  # noqa: E402
from src.core.io_utils import imwrite  # noqa: E402
from src.core.scale import detect_aruco  # noqa: E402
from src.core import shapes  # noqa: E402


def make_marker(side_mm=60.0, dpi=300, marker_id=0):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side_px = int(round(side_mm / 25.4 * dpi))
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, side_px)
    border = int(side_px * 0.25)
    canvas = np.full((side_px + 2 * border, side_px + 2 * border), 255, np.uint8)
    canvas[border:border + side_px, border:border + side_px] = marker
    return canvas, side_px


def make_a4(side_mm=60.0, dpi=300):
    marker, side_px = make_marker(side_mm, dpi)
    w, h = int(210 / 25.4 * dpi), int(297 / 25.4 * dpi)
    sheet = np.full((h, w), 255, np.uint8)
    mh, mw = marker.shape
    x0, y0 = (w - mw) // 2, int(40 / 25.4 * dpi)
    sheet[y0:y0 + mh, x0:x0 + mw] = marker
    cv2.putText(sheet, 'ArUco 4X4_50 ID0  side=%.0fmm' % side_mm,
                (x0, y0 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    cv2.putText(sheet, 'Print at 100% scale (no fit-to-page).',
                (x0, y0 + mh + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    cv2.putText(sheet, 'Place beside fruit, same plane, fully visible.',
                (x0, y0 + mh + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    return sheet


def make_synthetic(mm_per_px=0.5, marker_side_mm=60.0):
    """合成图：标记 + 椭圆，已知真实尺度。返回 (img_bgr, truth)。"""
    H, W = 700, 900
    img = np.full((H, W, 3), 240, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side_px = int(marker_side_mm / mm_per_px)
    marker = cv2.aruco.generateImageMarker(dictionary, 0, side_px)
    mx, my = 80, 450
    img[my:my + side_px, mx:mx + side_px] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    # 椭圆：长轴 80mm 短轴 60mm（苹果近似）
    major_mm, minor_mm = 80.0, 60.0
    cx, cy = 550, 350
    axes = (int(major_mm / mm_per_px / 2), int(minor_mm / mm_per_px / 2))
    cv2.ellipse(img, (cx, cy), axes, 0, 0, 360, (60, 120, 200), -1)
    mask = np.zeros((H, W), np.uint8)
    cv2.ellipse(mask, (cx, cy), axes, 0, 0, 360, 255, -1)
    truth = {'mm_per_px': mm_per_px, 'major_mm': major_mm, 'minor_mm': minor_mm,
             'ellipse_bbox': (cx - axes[0], cy - axes[1], cx + axes[0], cy + axes[1]),
             'mask': mask}
    return img, truth


def validate():
    img, truth = make_synthetic()
    DOCS_DIR.mkdir(exist_ok=True)
    imwrite(ROOT / 'samples' / 'synthetic_scale.png', img)
    info = detect_aruco(img, marker_side_mm=60.0)
    assert info is not None, '合成图未检测到 ArUco'
    scale_err = abs(info['mm_per_px'] - truth['mm_per_px']) / truth['mm_per_px']
    axes = shapes.axes_from_mask(truth['mask'], truth['ellipse_bbox'])
    major_mm = axes['major_px'] * info['mm_per_px']
    minor_mm = axes['minor_px'] * info['mm_per_px']
    major_err = abs(major_mm - truth['major_mm']) / truth['major_mm']
    print('合成自检：')
    print('  mm/px 真值={0:.4f} 恢复={1:.4f} 相对误差={2:.2%}'.format(
        truth['mm_per_px'], info['mm_per_px'], scale_err))
    print('  长轴 真值={0:.1f}mm 恢复={1:.1f}mm 误差={2:.2%}'.format(
        truth['major_mm'], major_mm, major_err))
    print('  短轴 真值={0:.1f}mm 恢复={1:.1f}mm'.format(truth['minor_mm'], minor_mm))
    ok = scale_err < 0.03 and major_err < 0.05
    print('  结论:', 'PASS' if ok else 'FAIL')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--side-mm', type=float, default=60.0)
    ap.add_argument('--dpi', type=int, default=300)
    ap.add_argument('--validate', action='store_true')
    args = ap.parse_args()
    DOCS_DIR.mkdir(exist_ok=True)
    marker, _ = make_marker(args.side_mm, args.dpi)
    imwrite(DOCS_DIR / 'aruco_marker_{0:.0f}mm.png'.format(args.side_mm), marker)
    imwrite(DOCS_DIR / 'aruco_a4_sheet.png', make_a4(args.side_mm, args.dpi))
    print('已生成 docs/aruco_marker_*.png 与 docs/aruco_a4_sheet.png（按100%比例打印）')
    if args.validate:
        validate()


if __name__ == '__main__':
    main()
