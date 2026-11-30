"""全局配置：路径解析与参数加载（3.0 扩展物理先验与营养表）。"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / 'configs'
MODEL_DIR = ROOT / 'models'
DATA_DIR = ROOT / 'data' / 'fruit_det'
REPORT_DIR = ROOT / 'reports'
RUN_DIR = ROOT / 'runs'
DOCS_DIR = ROOT / 'docs'


def load_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def infer_config():
    cfg = load_yaml(CONFIG_DIR / 'infer.yaml')
    cfg['model'] = str(ROOT / cfg['model']) if not Path(cfg['model']).is_absolute() else cfg['model']
    return cfg


def data_config():
    return load_yaml(CONFIG_DIR / 'data.yaml')


def class_stats():
    path = CONFIG_DIR / 'class_stats.json'
    if not path.exists():
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def class_cn():
    cfg = load_yaml(CONFIG_DIR / 'infer.yaml')
    return cfg.get('class_names_cn', {}) or {}


def physical_priors():
    """水果物理先验（密度/形状/可食部/不确定度）。"""
    path = CONFIG_DIR / 'physical_priors.yaml'
    if not path.exists():
        return {}
    return load_yaml(path)


def nutrition_path():
    v3 = CONFIG_DIR / 'nutrition_v3.csv'
    return v3 if v3.exists() else CONFIG_DIR / 'fruit_nutrition.csv'