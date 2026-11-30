"""2.0 训练脚本：在 1.0 权重基础上做更高分辨率微调，并启用更强的正则与增强。

与 1.0 的差异：
  1. 输入分辨率 640 -> 800，改善小目标（葡萄、橙子）的可分性
  2. 从 1.0 的 best.pt 热启动，而不是从 COCO 预训练权重重新开始，收敛更快
  3. 余弦学习率 + 更长 warmup，末尾关闭 Mosaic，让模型在真实分布上收尾
  4. 提高 mixup 与 copy_paste，缓解类别不均衡（菠萝 154 / 西瓜 217 实例偏少）
  5. 每轮固定评估验证集，产物按时间戳命名，避免覆盖历史实验

用法：
    python src/train.py --epochs 60 --imgsz 800 --batch 8 --model models/best_v1.pt
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(ROOT / 'models' / 'yolov8s.pt'),
                    help='基础权重：yolov8s.pt 从 COCO 预训练开始；换 y8n 则传 models/yolov8n.pt')
    ap.add_argument('--data', default=str(ROOT / 'configs' / 'data.yaml'))
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--fraction', type=float, default=1.0, help='使用训练集的比例，用于快速估算耗时')
    ap.add_argument('--lr0', type=float, default=0.001, help='初始学习率，热启动微调建议不超过 0.002')
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--name', default=None)
    args = ap.parse_args()

    device = 0 if torch.cuda.is_available() else 'cpu'
    print('device:', device, flush=True)

    name = args.name or 'v2_{0}'.format(datetime.now().strftime('%Y%m%d_%H%M'))
    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        fraction=args.fraction,
        project=str(ROOT / 'runs'),
        name=name,
        exist_ok=False,
        pretrained=True,
        optimizer='auto',
        lr0=args.lr0,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=1.0,
        patience=args.patience,
        close_mosaic=max(int(args.epochs * 0.15), 5),
        # 增强
        mosaic=1.0,
        mixup=0.15,
        copy_paste=0.15,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        erasing=0.4,
        # 训练稳定性
        amp=True,
        plots=True,
        val=True,
        save_period=10,
    )

    best = ROOT / 'runs' / name / 'weights' / 'best.pt'
    print('训练完成，最优权重:', best, flush=True)
    print('后续操作：把 best.pt 复制到 models/best_v2.pt，再把 configs/infer.yaml 的 model 指向它', flush=True)


if __name__ == '__main__':
    main()
