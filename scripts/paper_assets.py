"""论文图表与表格自动生成（从 reports/ 实验结果一键产出）。

产出 docs/figures/：
  ablation.png        消融实验 mAP50 / mAP50-95 柱状对比
  pr_<model>.png      各类 PR 曲线（复制 ultralytics 评估产物）
  bland_altman.png    重量估计 Bland-Altman 一致性图（需 weight_eval.json）
  pipeline.png        系统流水线示意图
产出 docs/paper_tables.md：消融表、分类别 AP 表、重量误差表（Markdown，可直接进论文）。

用法：python scripts/paper_assets.py
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from src.core.config import DOCS_DIR, REPORT_DIR, RUN_DIR  # noqa: E402

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

FIG = DOCS_DIR / 'figures'
FIG.mkdir(parents=True, exist_ok=True)

METHOD_LABELS = {
    'best_v2': 'YOLOv8n (2.0基线)',
    'base_s': 'YOLOv8s',
    'p2': 'YOLOv8s+P2',
    'p2_ema': 'YOLOv8s+P2+EMA',
    'full': '本文方法(P2+EMA+MPDIoU)',
    'yolo26n': 'YOLO26n',
}


def _load_json(p):
    try:
        return json.loads(p.read_text(encoding='utf-8'))
    except Exception:
        return None


def collect_ablation():
    rows = []
    base = _load_json(REPORT_DIR / 'coco_best_v2_test.json')
    if base:
        rows.append({'key': 'best_v2', 'map50': base['map50'], 'map50_95': base['map50_95']})
    for key in ('base_s', 'p2', 'p2_ema', 'full', 'yolo26n'):
        a = _load_json(REPORT_DIR / 'ablation_{0}.json'.format(key))
        if a and 'test' in a:
            rows.append({'key': key, 'map50': a['test']['map50'],
                         'map50_95': a['test']['map50_95']})
    return rows


def fig_ablation(rows):
    if not rows:
        return
    labels = [METHOD_LABELS.get(r['key'], r['key']) for r in rows]
    map50 = [r['map50'] for r in rows]
    map95 = [r['map50_95'] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(9, 5))
    w = 0.38
    ax.bar([i - w / 2 for i in x], map50, w, label='mAP50', color='#4C72B0')
    ax.bar([i + w / 2 for i in x], map95, w, label='mAP50-95', color='#DD8452')
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=9)
    ax.set_ylabel('mAP')
    ax.set_title('检测消融实验（test 集，COCO 协议）')
    ax.legend()
    ax.set_ylim(0, max(map50 + map95) * 1.2)
    for i, v in enumerate(map50):
        ax.text(i - w / 2, v + 0.005, '{0:.3f}'.format(v), ha='center', fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / 'ablation.png', dpi=150)
    plt.close(fig)


def fig_pr_curves():
    eval_dir = RUN_DIR / 'eval'
    if not eval_dir.exists():
        return
    for d in eval_dir.iterdir():
        pr = d / 'BoxPR_curve.png'
        if pr.exists():
            shutil.copyfile(pr, FIG / 'pr_{0}.png'.format(d.name))


def fig_bland_altman():
    w = _load_json(REPORT_DIR / 'weight_eval.json')
    if not w or not w.get('overall') or not w['overall'].get('bland_altman'):
        return
    ba = w['overall']['bland_altman']
    pts = ba['points']
    if not pts:
        return
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(xs, ys, s=18, alpha=0.7, color='#4C72B0')
    ax.axhline(ba['mean_diff'], color='green', ls='-', label='平均差 {0:.1f}g'.format(ba['mean_diff']))
    ax.axhline(ba['loa_upper'], color='red', ls='--', label='95% LoA')
    ax.axhline(ba['loa_lower'], color='red', ls='--')
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_xlabel('真值与预测均值 (g)')
    ax.set_ylabel('预测 - 真值 (g)')
    ax.set_title('重量估计 Bland-Altman 一致性分析')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'bland_altman.png', dpi=150)
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.axis('off')
    steps = ['输入图像', '改进YOLOv8检测\n(P2+EMA+MPDIoU)', '实例分割\n(SAM2/几何)',
             '尺度恢复\n(ArUco+单目深度)', '形状体积×密度\n+蒙特卡洛不确定度',
             '可食部修正\n营养估算+95%CI']
    n = len(steps)
    for i, s in enumerate(steps):
        x = i / (n - 1) * 0.92 + 0.02
        ax.add_patch(plt.Rectangle((x - 0.07, 0.3), 0.14, 0.4, fill=True,
                                   facecolor='#EAF0F6', edgecolor='#4C72B0'))
        ax.text(x, 0.5, s, ha='center', va='center', fontsize=8)
        if i < n - 1:
            ax.annotate('', xy=(x + 0.075, 0.5), xytext=(x + 0.07, 0.5),
                        arrowprops=dict(arrowstyle='->', color='#4C72B0'))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title('水果营养估算系统 3.0 流水线', fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / 'pipeline.png', dpi=150)
    plt.close(fig)


def fig_training_curves():
    """训练曲线：只取正式训练（*_v3），画损失与 mAP50。"""
    import csv as _csv

    runs = []
    for d in RUN_DIR.iterdir() if RUN_DIR.exists() else []:
        if not d.name.endswith('_v3'):
            continue
        f = d / 'results.csv'
        if f.exists():
            runs.append((d.name.replace('_v3', ''), f))
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, f in runs:
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                rows = list(_csv.DictReader(fh))
        except Exception:
            continue
        if not rows:
            continue
        ep = [int(float(r['epoch'])) for r in rows]
        loss = [float(r['train/box_loss']) + float(r['train/cls_loss']) for r in rows]
        m50 = [float(r['metrics/mAP50(B)']) for r in rows]
        axes[0].plot(ep, loss, label=name)
        axes[1].plot(ep, m50, label=name)
    axes[0].set_xlabel('epoch'); axes[0].set_ylabel('box+cls loss')
    axes[0].set_title('训练损失曲线')
    axes[1].set_xlabel('epoch'); axes[1].set_ylabel('mAP50')
    axes[1].set_title('验证集 mAP50 曲线')
    for a in axes:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / 'training_curves.png', dpi=150)
    plt.close(fig)


def copy_confusion():
    """复制正式 run 的混淆矩阵与 PR 曲线（ultralytics 评估产物）。"""
    for d in RUN_DIR.iterdir() if RUN_DIR.exists() else []:
        if not (d.name.endswith('_v3') or d.name.startswith('coco_')):
            continue
        tag_name = d.name.replace('_v3', '')
        for pat, tag in (('confusion_matrix.png', 'confusion_matrix'),
                         ('confusion_matrix_normalized.png', 'confusion_matrix_norm'),
                         ('BoxPR_curve.png', 'pr_{0}'.format(tag_name))):
            src = d / pat
            if src.exists():
                try:
                    shutil.copyfile(src, FIG / '{0}.png'.format(tag))
                except Exception:
                    pass


def tables_md(rows):
    md = ['# 论文实验表格（自动生成）', '', '## 表1 检测消融实验（test 集，COCO 协议）', '',
          '| 方法 | mAP50 | mAP50-95 |', '|---|---|---|']
    for r in rows:
        md.append('| {0} | {1} | {2} |'.format(METHOD_LABELS.get(r['key'], r['key']),
                                               r['map50'], r['map50_95']))
    base = _load_json(REPORT_DIR / 'coco_best_v2_test.json')
    full = _load_json(REPORT_DIR / 'ablation_full.json')
    if base and full and 'test' in full:
        md += ['', '注：本文方法相对 2.0 基线 mAP50 提升 {0:.1f} 个百分点，mAP50-95 提升 {1:.1f} 个百分点。'.format(
            (full['test']['map50'] - base['map50']) * 100,
            (full['test']['map50_95'] - base['map50_95']) * 100)]
    # 分类别 AP
    if full and 'test' in full:
        coco = _load_json(REPORT_DIR / 'coco_full_test.json')
        if coco:
            md += ['', '## 表2 本文方法分类别精度（test）', '',
                   '| 类别 | AP50 | AP50-95 |', '|---|---|---|']
            for c in coco['per_class']:
                md.append('| {0} | {1} | {2} |'.format(c['class'], c['ap50'], c['ap50_95']))
    # 重量误差
    w = _load_json(REPORT_DIR / 'weight_eval.json')
    if w and w.get('overall'):
        o = w['overall']
        md += ['', '## 表3 重量估计精度（实测真值）', '',
               '| 指标 | 数值 |', '|---|---|',
               '| 样本数 | {0} |'.format(o['n']),
               '| MAE (g) | {0} |'.format(o['mae_g']),
               '| RMSE (g) | {0} |'.format(o['rmse_g']),
               '| MAPE (%) | {0} |'.format(o['mape_pct']),
               '| R² | {0} |'.format(o['r2']),
               '| 95%区间覆盖率 | {0} |'.format(o['coverage95'])]
    (DOCS_DIR / 'paper_tables.md').write_text('\n'.join(md), encoding='utf-8')


def main():
    rows = collect_ablation()
    fig_ablation(rows)
    fig_pr_curves()
    fig_bland_altman()
    fig_pipeline()
    fig_training_curves()
    copy_confusion()
    tables_md(rows)
    print('已生成 docs/figures/ 与 docs/paper_tables.md')
    print('消融数据:', [r['key'] for r in rows])


if __name__ == '__main__':
    main()