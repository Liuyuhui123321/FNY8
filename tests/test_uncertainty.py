"""不确定度传播与营养计算测试。"""
import numpy as np
import pytest

from src.core import nutrition, uncertainty


def test_summarize_samples_matches_numpy():
    s = np.random.default_rng(0).normal(100, 10, 5000)
    out = uncertainty.summarize_samples(s)
    assert out['mean'] == pytest.approx(float(s.mean()), abs=1e-9)
    assert out['std'] == pytest.approx(float(s.std()), abs=1e-9)
    assert out['ci95_low'] < out['mean'] < out['ci95_high']


def test_aggregate_independent_variance_adds():
    out = uncertainty.aggregate_independent([100, 200], [10, 20])
    assert out['mean'] == 300
    assert out['std'] == pytest.approx((100 + 400) ** 0.5)
    assert out['ci95_high'] - out['mean'] == pytest.approx(1.96 * out['std'])


def test_linear_nutrient_propagation():
    out = uncertainty.linear_nutrient(200, 20, 0.85, 0.05, 52.0)
    # 200*0.85*0.52 = 88.4 kcal
    assert out['mean'] == pytest.approx(88.4, abs=0.1)
    rel = ((20 / 200) ** 2 + (0.05 / 0.85) ** 2) ** 0.5
    assert out['std'] == pytest.approx(88.4 * rel, abs=0.2)
    assert out['ci95_low'] < out['mean'] < out['ci95_high']


def test_nutrition_table_schema(nutri_table):
    assert set(nutri_table) == {'apple', 'banana', 'grape', 'orange', 'pineapple', 'watermelon'}
    for k, v in nutri_table.items():
        assert v['edible_ratio'] > 0.5
        assert v['kcal_100g'] > 0
        assert v['fiber_100g'] > 0


def test_edible_ratio_values_match_china_table(nutri_table):
    expect = {'apple': 0.85, 'banana': 0.59, 'grape': 0.86,
              'orange': 0.74, 'pineapple': 0.68, 'watermelon': 0.59}
    for k, r in expect.items():
        assert nutri_table[k]['edible_ratio'] == pytest.approx(r, abs=0.01)


def test_nutrients_from_edible_linear(nutri_table):
    info = nutri_table['apple']
    a = nutrition.nutrients_from_edible(100, info)
    b = nutrition.nutrients_from_edible(200, info)
    assert b['kcal'] == pytest.approx(2 * a['kcal'], rel=1e-6)


def test_nutrition_for_item_with_edible_override(nutri_table):
    item = nutrition.nutrition_for_item('apple', 5, 180.0, nutri_table,
                                        unit_edible_g=150.0, weight_std=9.0, edible_std=0.05)
    assert item['total_weight_g'] == 900.0
    assert item['edible_weight_g'] == 750.0
    assert item['kcal'] == pytest.approx(750 * nutri_table['apple']['kcal_100g'] / 100, abs=0.1)
    assert item['kcal_ci95'][0] < item['kcal'] < item['kcal_ci95'][1]


def test_summarize_totals(nutri_table):
    items = [nutrition.nutrition_for_item('apple', 2, 180, nutri_table),
             nutrition.nutrition_for_item('orange', 3, 150, nutri_table)]
    s = nutrition.summarize(items)
    assert s['total_count'] == 5
    assert s['total_weight_g'] == pytest.approx(2 * 180 + 3 * 150, abs=0.1)
    assert s['kcal'] > 0