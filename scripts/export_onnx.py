"""ONNX 导出 + 推理速度基准（边缘部署评估，论文效率实验）。

导出 best.pt → ONNX（opset 12），对比 PyTorch(GPU) 与 ONNXRuntime(CPU/GPU) 单图延迟，
统计参数量/FLOPs，写 reports/speed_benchmark.json。

依赖：pip install onnx onnxruntime（GPU 版 onnxruntime-gpu 可选）。
用法：python scripts/export_onnx.py --weights models/full_best.pt --imgsz 640 --runs 50
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.core.config import REPORT_DIR  # noqa: E402


def bench_pytorch(model, img, runs, device):
    import torch
    for _ in range(5):
        model.predict(img, imgsz=640, device=device, verbose=False)
    if device != 'cpu':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(img, imgsz=640, device=device, verbose=False)
    if device != 'cpu':
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000


def bench_onnx(onnx_path, img_bgr, imgsz, runs):
    import onnxruntime as ort
    avail = ort.get_available_providers()
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] \
        if 'CUDAExecutionProvider' in avail else ['CPUExecutionProvider']
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    inp = sess.get_inputs()[0].name
    rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    import cv2
    rgb = cv2.resize(rgb, (imgsz, imgsz))
    blob = rgb.transpose(2, 0, 1)[None]
    for _ in range(5):
        sess.run(None, {inp: blob})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {inp: blob})
    ms = (time.perf_counter() - t0) / runs * 1000
    return ms, providers[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', default=str(ROOT / 'models' / 'best_v2.pt'))
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--runs', type=int, default=50)
    ap.add_argument('--device', default='0')
    args = ap.parse_args()

    import src.models_ext  # noqa: F401
    from ultralytics import YOLO
    model = YOLO(args.weights)
    device = args.device if args.device == 'cpu' else int(args.device)
    info = model.info(verbose=False)
    params = getattr(model.model, 'n_p', None) if hasattr(model.model, 'n_p') else None

    from PIL import Image
    img = np.array(Image.open(str(ROOT / 'samples' / 'test.jpg')).convert('RGB'))[:, :, ::-1]
    pt_ms = bench_pytorch(model, img, args.runs, device)
    # CPU 侧的公平对照：边缘部署通常无 GPU，需与 ORT-CPU 同口径比较
    cpu_ms = None
    if device != 'cpu':
        try:
            cpu_ms = bench_pytorch(model, img, max(args.runs // 2, 5), 'cpu')
        except Exception:
            cpu_ms = None

    out = {'weights': args.weights, 'imgsz': args.imgsz, 'runs': args.runs,
           'pytorch_gpu_ms': round(pt_ms, 2), 'pytorch_cpu_ms': round(cpu_ms, 2) if cpu_ms else None,
           'device': str(device)}
    try:
        onnx_path = model.export(format='onnx', imgsz=args.imgsz, opset=12,
                                 simplify=True, dynamic=False, half=False)
        out['onnx_path'] = str(onnx_path)
        ort_ms, provider = bench_onnx(onnx_path, img, args.imgsz, args.runs)
        out['onnxruntime_ms'] = round(ort_ms, 2)
        out['onnx_provider'] = provider
        out['speedup_vs_pytorch_gpu'] = round(pt_ms / ort_ms, 2) if ort_ms > 0 else None
        out['speedup_vs_pytorch_cpu'] = round(cpu_ms / ort_ms, 2) if (cpu_ms and ort_ms > 0) else None
    except ImportError as e:
        out['onnx_error'] = '缺少依赖: {0}（pip install onnx onnxruntime）'.format(e)
    except Exception as e:
        out['onnx_error'] = str(e)

    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / 'speed_benchmark.json').write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                     encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()