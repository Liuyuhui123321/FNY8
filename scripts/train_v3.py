"""3.0 训练与消融实验运行器（论文实验统一入口）。

预设（消融链，除 base_s 外均从 yolov8s COCO 权重迁移骨干）：
  base_s   YOLOv8s 标准结构（强基线）
  p2       + P2 小目标检测头
  p2_ema   + EMA 注意力（CIoU）
  full     + MPDIoU 回归损失（论文主方法，可用 --loss wiou3 切换）
  yolo26n  YOLO26n 微调（最新一代架构横向对比，NMS-free）

用法：
  python scripts/train_v3.py --preset full --epochs 50 --batch 16
  python scripts/train_v3.py --preset full --epochs 1 --fraction 0.02 --no-eval   # 冒烟
训练结束自动：best.pt 复制到 models/<preset>_best.pt，并在 val/test 上跑标准 COCO 评估。
"""
import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

import src.models_ext as ext  # noqa: E402  自定义模块注册（必须早于模型构建/加载）

PRESETS = {
    'base_s': dict(model='models/yolov8s.pt', yaml=None, loss='ciou'),
    'p2': dict(model=None, yaml='configs/models/yolov8s-p2.yaml', loss='ciou',
               pretrained='models/yolov8s.pt'),
    'p2_ema': dict(model=None, yaml='configs/models/yolov8s-p2-ema.yaml', loss='ciou',
                   pretrained='models/yolov8s.pt'),
    'full': dict(model=None, yaml='configs/models/yolov8s-p2-ema.yaml', loss='mpdiou',
                 pretrained='models/yolov8s.pt'),
    'yolo26n': dict(model='weights/yolo26n.pt', yaml=None, loss='ciou'),
}


def ensure_coco_weights():
    p = ROOT / 'models' / 'yolov8s.pt'
    if not p.exists():
        from ultralytics.utils.downloads import attempt_download_asset
        print('下载 yolov8s.pt COCO 预训练权重 ...', flush=True)
        attempt_download_asset(str(p))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', required=True, choices=list(PRESETS))
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--fraction', type=float, default=1.0)
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--loss', default=None, help='覆盖预设损失：ciou|mpdiou|wiou1|wiou3')
    ap.add_argument('--lr0', type=float, default=0.01)
    ap.add_argument('--device', default=None)
    ap.add_argument('--name', default=None)
    ap.add_argument('--no-eval', action='store_true')
    args = ap.parse_args()

    spec = PRESETS[args.preset]
    loss_name = args.loss or spec['loss']
    ext.install_loss(loss_name)
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else 'cpu')

    from ultralytics import YOLO
    if spec['yaml']:
        model = YOLO(str(ROOT / spec['yaml']))
        pretrained = str(ROOT / spec['pretrained']) if spec.get('pretrained') else True
        ensure_coco_weights()
    else:
        mp = ROOT / spec['model']
        if not mp.exists():
            ensure_coco_weights()
        model = YOLO(str(mp))
        pretrained = True

    name = args.name or '{0}_{1}'.format(args.preset, datetime.now().strftime('%Y%m%d_%H%M'))
    print('preset={0} loss={1} device={2} name={3}'.format(args.preset, loss_name, device, name), flush=True)
    t0 = time.time()
    model.train(
        data=str(ROOT / 'configs' / 'data.yaml'),
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=device,
        workers=args.workers, fraction=args.fraction,
        project=str(ROOT / 'runs'), name=name, exist_ok=False,
        pretrained=pretrained,
        optimizer='SGD', lr0=args.lr0, lrf=0.01, cos_lr=True,
        momentum=0.937, weight_decay=0.0005,
        warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1,
        patience=args.patience,
        close_mosaic=min(10, max(args.epochs // 5, 1)),
        mosaic=1.0, mixup=0.10, copy_paste=0.0,
        fliplr=0.5, flipud=0.0,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=5.0, translate=0.1, scale=0.5,
        amp=True, seed=0, deterministic=True,
        plots=True, val=True, save_period=-1,
    )
    train_min = (time.time() - t0) / 60.0
    best = ROOT / 'runs' / name / 'weights' / 'best.pt'
    print('训练完成 {0:.1f} min，best: {1}'.format(train_min, best), flush=True)

    promoted = ROOT / 'models' / '{0}_best.pt'.format(args.preset)
    if best.exists():
        shutil.copyfile(best, promoted)
        print('已复制到', promoted, flush=True)

    if not args.no_eval and best.exists():
        from src.eval.coco_eval import evaluate
        summary = {'preset': args.preset, 'loss': loss_name, 'epochs': args.epochs,
                   'imgsz': args.imgsz, 'batch': args.batch, 'train_minutes': round(train_min, 1),
                   'run_name': name, 'weights': str(promoted)}
        for split in ('val', 'test'):
            r = evaluate(str(promoted), split=split, imgsz=args.imgsz, batch=args.batch,
                         device=device, name='coco_{0}_{1}'.format(args.preset, split))
            summary[split] = {k: r[k] for k in ('map50', 'map50_95', 'macro_precision_f1opt',
                                                'macro_recall_f1opt')}
            print('{0}: mAP50={1} mAP50-95={2}'.format(split, r['map50'], r['map50_95']), flush=True)
        out = ROOT / 'reports' / 'ablation_{0}.json'.format(args.preset)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print('消融记录:', out, flush=True)


if __name__ == '__main__':
    main()