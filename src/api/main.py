"""FastAPI 服务 3.0：请求级参数隔离、输入校验、结构化日志、v2/v3 双接口。

相对 2.0 的关键修复：
  - 2.0 直接修改全局 _cfg（strategy/conf），并发请求互相覆盖（竞态）。
    3.0 每个请求构造独立 predict_opts 透传，全局配置只读。
  - 输入校验（图片大小/格式、参数范围）、统一错误响应、请求耗时日志。
接口：
  GET  /health /config /classes
  POST /predict   2.0 兼容（relative/prior/absolute）
  POST /analyze   3.0（geometric/geometric_depth，ArUco 自动标定 + 分割 + 不确定度）
"""
import io
import logging
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from PIL import Image  # noqa: E402

from src.core.config import class_cn, class_stats, infer_config, physical_priors  # noqa: E402
from src.core.nutrition import load_table  # noqa: E402
from src.core.pipeline import analyze, analyze_v3  # noqa: E402
from src.inference.predictor import FruitPredictor  # noqa: E402
from src.inference.segmenter import FruitSegmenter  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('fruit-api')

app = FastAPI(title='水果营养估算服务', version='3.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])

_cfg = infer_config()
_table = load_table()
_stats = class_stats()
_priors = physical_priors()
_cn = class_cn()
_predictor = None
_segmenter = None
_lock = threading.Lock()
_start_ts = time.time()
_call_count = 0

MAX_BYTES = 12 * 1024 * 1024
VALID_STRATEGIES = {'fast', 'tta', 'wbf_tta', 'slice'}
VALID_MODES = {'relative', 'prior', 'absolute', 'geometric', 'geometric_depth'}


def get_predictor():
    global _predictor
    with _lock:
        if _predictor is None:
            _predictor = FruitPredictor(_cfg)
        return _predictor


def get_segmenter(backend):
    global _segmenter
    with _lock:
        if _segmenter is None or _segmenter.backend != backend:
            _segmenter = FruitSegmenter(backend)
        return _segmenter


def _read_image(raw: bytes) -> np.ndarray:
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, '图片超过 12MB 限制')
    try:
        img = Image.open(io.BytesIO(raw)).convert('RGB')
    except Exception as exc:
        raise HTTPException(400, '图片解析失败: {0}'.format(exc)) from exc
    return np.array(img)[:, :, ::-1]


def _predict_opts(strategy, conf, iou):
    opts = {}
    if strategy:
        if strategy not in VALID_STRATEGIES:
            raise HTTPException(422, 'strategy 须为 {0}'.format(VALID_STRATEGIES))
        opts['mode'] = strategy
    if conf is not None:
        if not 0.0 < conf < 1.0:
            raise HTTPException(422, 'conf 须在 (0,1)')
        opts['conf'] = float(conf)
    if iou is not None:
        opts['iou'] = float(iou)
    return opts


@app.get('/health')
def health():
    return {'status': 'ok', 'version': '3.0', 'model': Path(_cfg['model']).name,
            'uptime_s': round(time.time() - _start_ts, 1), 'calls': _call_count}


@app.get('/config')
def config():
    return {k: _cfg.get(k) for k in ('conf', 'iou', 'imgsz', 'strategy', 'weight_mode',
                                     'class_conf', 'fusion')}


@app.get('/classes')
def classes():
    return {'names': list(_cn.keys()), 'cn': _cn,
            'nutrition': {k: {f: v[f] for f in ('kcal_100g', 'edible_ratio')}
                          for k, v in _table.items()}}


@app.post('/predict')
async def predict(file: UploadFile = File(...), strategy: str = Form(None),
                  conf: float = Form(None), weight_mode: str = Form(None),
                  ref_width_mm: float = Form(None), ref_pixel_width: float = Form(None)):
    global _call_count
    raw = await file.read()
    arr = _read_image(raw)
    opts = _predict_opts(strategy, conf, None)
    wm = weight_mode or _cfg.get('weight_mode', 'relative')
    if wm not in VALID_MODES:
        raise HTTPException(422, 'weight_mode 非法')
    t0 = time.perf_counter()
    result = analyze(get_predictor(), arr, _cfg, table=_table, stats=_stats,
                     weight_mode=wm, ref_width_mm=ref_width_mm,
                     ref_pixel_width=ref_pixel_width, predict_opts=opts)
    _call_count += 1
    result['filename'] = file.filename
    log.info('predict %s mode=%s %.0fms', file.filename, wm, (time.perf_counter() - t0) * 1000)
    return result


@app.post('/analyze')
async def analyze_endpoint(file: UploadFile = File(...), strategy: str = Form(None),
                           conf: float = Form(None), weight_mode: str = Form('geometric'),
                           marker_side_mm: float = Form(60.0),
                           segmenter: str = Form('geometric'),
                           ref_width_mm: float = Form(None),
                           ref_pixel_width: float = Form(None)):
    global _call_count
    raw = await file.read()
    arr = _read_image(raw)
    opts = _predict_opts(strategy, conf, None)
    if weight_mode not in VALID_MODES:
        raise HTTPException(422, 'weight_mode 非法')
    if segmenter not in {'geometric', 'sam2', 'fastsam'}:
        raise HTTPException(422, 'segmenter 非法')
    seg = get_segmenter(segmenter) if weight_mode in ('geometric', 'geometric_depth') else None
    t0 = time.perf_counter()
    result = analyze_v3(get_predictor(), arr, _cfg, table=_table, priors=_priors,
                        stats=_stats, weight_mode=weight_mode, marker_side_mm=marker_side_mm,
                        ref_width_mm=ref_width_mm, ref_pixel_width=ref_pixel_width,
                        segmenter=seg, predict_opts=opts)
    _call_count += 1
    result['filename'] = file.filename
    log.info('analyze %s mode=%s seg=%s %.0fms', file.filename, weight_mode, segmenter,
             (time.perf_counter() - t0) * 1000)
    return result


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)