"""消融训练链：独立进程顺序训练 + 自动评估，支持断点续跑。

设计目标（商业级可复现）：
  - 顺序：base_s(强基线) -> full(主方法 P2+EMA+MPDIoU) -> p2 -> p2_ema，主对比最先产出
  - 每个 preset 训练完自动在 val/test 跑标准 COCO 评估，写 reports/ablation_<preset>.json
  - 已完成（存在 ablation json）的 preset 自动跳过，掉线/重启后重跑本脚本即可续接
  - 单个 preset 失败（如 OOM）记录后继续下一个，不中断整条链
  - 全程状态写 reports/chain_status.json，日志写 reports/train_<preset>.log

启动（完全脱离豆包客户端，掉线不影响）：
  Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine='"D:\\software\\miniconda3-py39_25.7.0-2\\python.exe" "D:\\基于 YOLOv8 的水果营养估算系统2.0\\scripts\\train_chain.py"';
    CurrentDirectory='D:\\基于 YOLOv8 的水果营养估算系统2.0'}
"""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
REPORTS = ROOT / 'reports'
REPORTS.mkdir(exist_ok=True)

# (preset, 额外参数)。batch=12 兼顾 6GB 显存与 P2 头；workers=4 适配 Windows。
CHAIN = [
    ('base_s', ['--epochs', '50', '--batch', '12', '--workers', '4', '--patience', '15']),
    ('full', ['--epochs', '50', '--batch', '12', '--workers', '4', '--patience', '15']),
    ('p2', ['--epochs', '50', '--batch', '12', '--workers', '4', '--patience', '15']),
    ('p2_ema', ['--epochs', '50', '--batch', '12', '--workers', '4', '--patience', '15']),
]


def log(msg):
    line = '[{0}] {1}'.format(datetime.now().strftime('%H:%M:%S'), msg)
    print(line, flush=True)
    with open(REPORTS / 'chain_run.log', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def main():
    status = {'started_at': datetime.now().isoformat(), 'steps': [], 'current': None}
    log('训练链启动，共 {0} 个 preset'.format(len(CHAIN)))
    for preset, extra in CHAIN:
        done_marker = REPORTS / 'ablation_{0}.json'.format(preset)
        if done_marker.exists():
            log('跳过 {0}（已完成）'.format(preset))
            status['steps'].append({'preset': preset, 'state': 'skipped_done'})
            continue
        status['current'] = preset
        status['steps'].append({'preset': preset, 'state': 'running',
                                'start': datetime.now().isoformat()})
        (REPORTS / 'chain_status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2),
                                                   encoding='utf-8')
        cmd = [PY, str(ROOT / 'scripts' / 'train_v3.py'), '--preset', preset,
               '--name', '{0}_v3'.format(preset)] + extra
        log('开始 {0}: {1}'.format(preset, ' '.join(extra)))
        t0 = time.time()
        logfile = REPORTS / 'train_{0}.log'.format(preset)
        with open(logfile, 'w', encoding='utf-8') as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT))
        mins = (time.time() - t0) / 60.0
        step = status['steps'][-1]
        step['minutes'] = round(mins, 1)
        step['returncode'] = rc
        step['state'] = 'done' if (rc == 0 and done_marker.exists()) else 'failed'
        step['end'] = datetime.now().isoformat()
        log('结束 {0}: rc={1} 耗时 {2:.1f} min -> {3}'.format(preset, rc, mins, step['state']))
        (REPORTS / 'chain_status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2),
                                                   encoding='utf-8')
    status['current'] = None
    status['finished_at'] = datetime.now().isoformat()
    (REPORTS / 'chain_status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2),
                                               encoding='utf-8')
    log('训练链全部结束')


if __name__ == '__main__':
    main()