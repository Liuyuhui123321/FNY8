"""训练完成后一键切换：把最新 best.pt 提升为 2.0 主模型，并更新推理配置。

用法：
    python scripts/promote_v2.py --run v2_y8n_640
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None, help='runs 下的实验目录名；不填则取最新一个有 best.pt 的')
    args = ap.parse_args()

    runs_dir = ROOT / 'runs'
    if args.run:
        run_dir = runs_dir / args.run
    else:
        candidates = [p for p in runs_dir.iterdir()
                      if p.is_dir() and (p / 'weights' / 'best.pt').exists()
                      and p.name not in ('speedtest', 'speedtest16')]
        if not candidates:
            raise SystemExit('runs 下没有可用的训练结果')
        run_dir = max(candidates, key=lambda p: (p / 'weights' / 'best.pt').stat().st_mtime)

    best = run_dir / 'weights' / 'best.pt'
    if not best.exists():
        raise SystemExit('未找到 best.pt: {0}'.format(best))

    target = ROOT / 'models' / 'best_v2.pt'
    shutil.copy2(best, target)
    print('已复制: {0} -> {1}'.format(best, target))

    cfg_path = ROOT / 'configs' / 'infer.yaml'
    text = cfg_path.read_text(encoding='utf-8')
    for old in ('models/best_v1.pt', 'models/best_v2.pt'):
        text = text.replace('model: {0}'.format(old), 'model: models/best_v2.pt')
    cfg_path.write_text(text, encoding='utf-8')
    print('已更新 {0} 的 model 字段为 models/best_v2.pt'.format(cfg_path.name))

    print('\n下一步：')
    print('  python scripts/eval_strategies.py --experiments E0 E1 E4a --out v2_compare')
    print('  streamlit run src/ui/app.py')
    print('  python src/api/main.py')


if __name__ == '__main__':
    main()
