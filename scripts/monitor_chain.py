"""训练链监控：打印当前阶段、各 preset 进度、mAP 走势与粗估剩余时间。

用法：
  python scripts/monitor_chain.py
  python scripts/monitor_chain.py --watch 60      # 每 60 秒刷新
"""
import argparse
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports'
RUNS = ROOT / 'runs'
PRESETS = ['base_s', 'full', 'p2', 'p2_ema']


def read_status():
    p = REPORT / 'chain_status.json'
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return {}


def run_progress(preset):
    f = RUNS / '{0}_v3'.format(preset) / 'results.csv'
    if not f.exists():
        return None
    with open(f, 'r', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    last = rows[-1]
    return {'epoch': int(float(last['epoch'])),
            'map50': float(last['metrics/mAP50(B)']),
            'map50_95': float(last['metrics/mAP50-95(B)']),
            'time_s': float(last['time']),
            'n': len(rows)}


def report():
    st = read_status()
    print('=' * 62)
    print('当前阶段: {0}    启动: {1}'.format(st.get('current', '未启动'),
                                           st.get('started_at', '—')))
    print('-' * 62)
    print('{0:<9}{1:>8}{2:>10}{3:>12}{4:>8}'.format('preset', 'epoch', 'mAP50', 'mAP50-95', 's/epoch'))
    for p in PRESETS:
        done = (REPORT / 'ablation_{0}.json'.format(p)).exists()
        pr = run_progress(p)
        if done:
            a = json.loads((REPORT / 'ablation_{0}.json'.format(p)).read_text(encoding='utf-8'))
            t = a.get('test', {})
            print('{0:<9}{1:>8}{2:>10.4f}{3:>12.4f}{4:>8}'.format(
                p, 'done', t.get('map50', 0), t.get('map50_95', 0), '—'))
        elif pr:
            spe = pr['time_s'] / max(pr['epoch'], 1)
            print('{0:<9}{1:>8}{2:>10.4f}{3:>12.4f}{4:>8.1f}'.format(
                p, '{0}/50'.format(pr['epoch']), pr['map50'], pr['map50_95'], spe))
        else:
            print('{0:<9}{1:>8}'.format(p, 'waiting'))
    print('=' * 62)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--watch', type=int, default=0, help='刷新间隔秒数，0 表示只打印一次')
    args = ap.parse_args()
    if not args.watch:
        report()
        return
    try:
        while True:
            report()
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()