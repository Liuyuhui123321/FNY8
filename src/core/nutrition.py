"""营养计算 3.0：可食部修正 + 微量营养素扩展 + 不确定度传播。

链路：估计重量 → ×可食部比例 → 可食重量 → ×每100g含量 → 营养素（含95% CI）。
数据源：USDA SR 宏量/微量 + 中国食物成分表可食部比例（双来源，见 nutrition_v3.csv）。
向后兼容 2.0 的 fruit_nutrition.csv（缺失字段取默认值）。
"""
import csv
from pathlib import Path
from typing import Dict, List, Optional

from .config import nutrition_path
from .uncertainty import linear_nutrient

NUTRIENT_FIELDS = ['kcal_100g', 'protein_100g', 'carbs_100g', 'fat_100g',
                   'fiber_100g', 'sugar_100g', 'vitc_mg_100g', 'potassium_mg_100g']
OUT_KEYS = ['kcal', 'protein', 'carbs', 'fat', 'fiber', 'sugar', 'vitc_mg', 'potassium_mg']

NutriTable = Dict[str, Dict]


def load_table(path: Optional[Path] = None) -> NutriTable:
    path = Path(path) if path else nutrition_path()
    table: NutriTable = {}
    with open(path, 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            name = (row.get('class_name') or '').strip()
            if not name:
                continue
            try:
                entry = {k: float(row.get(k, 0) or 0) for k in NUTRIENT_FIELDS}
                entry['portion_g'] = float(row.get('portion_g', 150) or 150)
                entry['edible_ratio'] = float(row.get('edible_ratio', 0.8) or 0.8)
                entry['note'] = (row.get('note') or '').strip()
                entry['source'] = (row.get('source') or '').strip()
            except (TypeError, ValueError):
                continue
            table[name] = entry
    return table


def nutrients_from_edible(edible_g: float, info: Dict) -> Dict:
    ratio = edible_g / 100.0
    return {out: round(ratio * info[field], 2)
            for out, field in zip(OUT_KEYS, NUTRIENT_FIELDS)}


def nutrition_for_item(cls: str, count: int, weight_g: float, table: NutriTable,
                       weight_source: str = 'geometric', weight_range_g: float = 0.0,
                       unit_edible_g: Optional[float] = None,
                       weight_std: float = 0.0, edible_std: float = 0.0) -> Dict:
    """单类别营养汇总。weight_g 为单果估计重量；unit_edible_g 为单果可食重量。"""
    info = table[cls]
    total_g = count * weight_g
    edible_total = count * unit_edible_g if unit_edible_g is not None else total_g * info['edible_ratio']
    nuts = nutrients_from_edible(edible_total, info)
    edible_mean = info['edible_ratio']
    kcal_ci = linear_nutrient(total_g, weight_std * count, edible_mean, edible_std,
                              info['kcal_100g'])
    item = {
        'class': cls,
        'count': count,
        'unit_weight_g': round(weight_g, 1),
        'total_weight_g': round(total_g, 1),
        'edible_weight_g': round(edible_total, 1),
        'weight_range_g': round(count * weight_range_g, 1),
        'weight_source': weight_source,
        'kcal_ci95': [kcal_ci['ci95_low'], kcal_ci['ci95_high']],
    }
    item.update(nuts)
    return item


def summarize(items: List[Dict]) -> Dict:
    total = {
        'total_count': sum(i['count'] for i in items),
        'total_weight_g': round(sum(i['total_weight_g'] for i in items), 1),
        'edible_weight_g': round(sum(i.get('edible_weight_g', 0) for i in items), 1),
    }
    for k in OUT_KEYS:
        total[k] = round(sum(i.get(k, 0) for i in items), 2)
    return total