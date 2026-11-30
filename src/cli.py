"""统一命令行入口：python -m src.cli <command> [options]

命令：
  analyze    单图分析（检测+重量+营养），输出 JSON
  eval       标准 COCO 评估
  calibrate  验证集阈值标定
  battery    评估电池（COCO+标定+策略对比）
  aruco      生成参考物标记 / 合成自检
  export     ONNX 导出与测速
  figures    论文图表生成
  serve      启动 FastAPI 服务
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cmd_analyze(args):
    from src.core.config import infer_config, physical_priors
    from src.core.nutrition import load_table
    from src.core.pipeline import analyze_v3
    from src.inference.predictor import FruitPredictor
    from src.inference.segmenter import FruitSegmenter
    cfg = infer_config()
    if args.weights:
        cfg['model'] = str(ROOT / args.weights)
    predictor = FruitPredictor(cfg)
    seg = FruitSegmenter(args.segmenter)
    opts = {'mode': args.strategy} if args.strategy else {}
    res = analyze_v3(predictor, args.image, cfg, table=load_table(),
                     priors=physical_priors(), weight_mode=args.mode,
                     marker_side_mm=args.marker_side_mm, segmenter=seg, predict_opts=opts)
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding='utf-8')
        print('saved:', args.out)
    else:
        print(text)


def cmd_eval(args):
    from src.eval.coco_eval import evaluate
    out = evaluate(args.weights, split=args.split, imgsz=args.imgsz)
    print('mAP50={0} mAP50-95={1}'.format(out['map50'], out['map50_95']))


def cmd_calibrate(args):
    from src.core.config import infer_config
    from src.eval.calibrate import calibrate
    from src.inference.predictor import FruitPredictor
    cfg = infer_config()
    if args.weights:
        cfg['model'] = str(ROOT / args.weights)
    out = calibrate(FruitPredictor(cfg), imgsz=args.imgsz)
    print('macro_f1=', out['macro_f1'], 'thresholds=', out['thresholds'])


def cmd_battery(args):
    sys.argv = ['eval_battery', '--weights', args.weights] + (['--limit', str(args.limit)] if args.limit else [])
    from scripts.eval_battery import main
    main()


def cmd_aruco(args):
    sys.argv = ['make_aruco', '--side-mm', str(args.side_mm)] + (['--validate'] if args.validate else [])
    from scripts.make_aruco import main
    main()


def cmd_export(args):
    sys.argv = ['export_onnx', '--weights', args.weights]
    from scripts.export_onnx import main
    main()


def cmd_figures(args):
    from scripts.paper_assets import main
    main()


def cmd_serve(args):
    import uvicorn
    from src.api.main import app
    uvicorn.run(app, host=args.host, port=args.port)


def main():
    ap = argparse.ArgumentParser(prog='fruit-cli')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('analyze')
    p.add_argument('--image', required=True)
    p.add_argument('--weights', default=None)
    p.add_argument('--mode', default='geometric')
    p.add_argument('--strategy', default=None)
    p.add_argument('--segmenter', default='geometric')
    p.add_argument('--marker-side-mm', type=float, default=60.0)
    p.add_argument('--out', default=None)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser('eval')
    p.add_argument('--weights', required=True)
    p.add_argument('--split', default='test')
    p.add_argument('--imgsz', type=int, default=640)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser('calibrate')
    p.add_argument('--weights', default=None)
    p.add_argument('--imgsz', type=int, default=640)
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser('battery')
    p.add_argument('--weights', required=True)
    p.add_argument('--limit', type=int, default=None)
    p.set_defaults(func=cmd_battery)

    p = sub.add_parser('aruco')
    p.add_argument('--side-mm', type=float, default=60.0)
    p.add_argument('--validate', action='store_true')
    p.set_defaults(func=cmd_aruco)

    p = sub.add_parser('export')
    p.add_argument('--weights', required=True)
    p.set_defaults(func=cmd_export)

    sub.add_parser('figures').set_defaults(func=cmd_figures)

    p = sub.add_parser('serve')
    p.add_argument('--host', default='0.0.0.0')
    p.add_argument('--port', type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()