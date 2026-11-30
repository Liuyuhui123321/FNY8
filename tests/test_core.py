"""核心逻辑单元测试。运行：python -m pytest tests -q"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from src.core.geometry import estimate_weight, normalized_area, pixel_scale_from_reference  # noqa: E402
from src.core.nutrition import load_table, nutrition_for_item, summarize  # noqa: E402
from src.eval.metrics import DetEvaluator, iou  # noqa: E402


def test_iou_basic():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    v = iou((0, 0, 10, 10), (5, 0, 15, 10))
    assert abs(v - 1 / 3) < 1e-6


def test_scale_from_reference():
    assert pixel_scale_from_reference(54.0, 200.0) == 0.27
    try:
        pixel_scale_from_reference(54.0, 0)
    except ValueError:
        pass
    else:
        raise AssertionError('零像素宽度应报错')


def test_relative_weight_scales_with_area():
    stats = {'apple': {'median_area_norm': 0.02, 'reference_diameter_mm': 75.0}}
    small = estimate_weight('apple', 100, 100, 640, 640, stats, 182.0, 'relative')
    large = estimate_weight('apple', 200, 200, 640, 640, stats, 182.0, 'relative')
    assert small['weight_g'] < large['weight_g']
    assert small['source'] == 'relative'


def test_prior_mode_falls_back():
    out = estimate_weight('apple', 100, 100, 640, 640, {}, 182.0, 'prior')
    assert out['weight_g'] == 182.0
    assert out['source'] == 'prior'


def test_absolute_mode_needs_scale():
    stats = {'apple': {'median_area_norm': 0.02, 'reference_diameter_mm': 75.0}}
    out = estimate_weight('apple', 100, 100, 640, 640, stats, 182.0, 'absolute', pixel_scale_mm=0.5)
    assert out['source'] == 'absolute'
    assert out['diameter_mm'] > 0


def test_nutrition_calculation():
    table = load_table()
    item = nutrition_for_item('apple', 2, 180.0, table)
    assert item['count'] == 2
    assert abs(item['total_weight_g'] - 360.0) < 1e-6
    s = summarize([item])
    assert s['total_count'] == 2
    assert s['kcal'] > 0


def test_evaluator_counts():
    ev = DetEvaluator(['apple', 'banana'])
    ev.add_image([('apple', (0, 0, 10, 10))], [('apple', 0.9, (0, 0, 10, 10))])
    ev.add_image([('apple', (0, 0, 10, 10))], [])
    s = ev.summary()
    row = [r for r in s['classes'] if r['class'] == 'apple'][0]
    assert row['tp'] == 1
    assert row['fn'] == 1
    assert s['total_gt'] == 2
