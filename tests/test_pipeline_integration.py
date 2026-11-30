"""端到端集成测试：真实模型 + 合成标定图（需 GPU/模型，标记为 slow，默认跳过）。

运行：pytest tests/test_pipeline_integration.py -m slow
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAMPLE = ROOT / 'samples' / 'synthetic_scale.png'


@pytest.mark.slow
def test_analyze_v3_end_to_end():
    assert SAMPLE.exists(), '需先运行 scripts/make_aruco.py --validate'
    from src.core.config import infer_config, physical_priors
    from src.core.nutrition import load_table
    from src.core.pipeline import analyze_v3
    from src.inference.predictor import FruitPredictor
    from src.inference.segmenter import FruitSegmenter

    cfg = infer_config()
    pred = FruitPredictor(cfg)
    priors = physical_priors()
    res = analyze_v3(pred, str(SAMPLE), cfg, table=load_table(), priors=priors,
                     weight_mode='geometric', segmenter=FruitSegmenter('geometric'),
                     predict_opts={'mode': 'fast'})
    assert 'totals' in res and 'detections' in res
    sc = res.get('scale_info')
    assert sc is not None and sc['found'], '合成图必须能解算出尺度'
    assert abs(sc['mm_per_px'] - 0.5) / 0.5 < 0.03
    for d in res['detections']:
        assert d['source'] == 'geometric'
        assert d['weight_g'] > 0
        lo, hi = d['weight_ci95']
        assert lo < d['weight_g'] < hi
