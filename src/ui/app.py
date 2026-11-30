"""3.0 界面：形状感知重量、ArUco 自动标定、不确定度区间、微量营养与消融结果面板。

启动：streamlit run src/ui/app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from src.core.config import class_cn, class_stats, infer_config, physical_priors  # noqa: E402
from src.core.nutrition import load_table  # noqa: E402
from src.core.pipeline import analyze_v3  # noqa: E402
from src.inference.predictor import FruitPredictor  # noqa: E402
from src.inference.segmenter import FruitSegmenter  # noqa: E402

st.set_page_config(page_title='水果营养估算系统 3.0', page_icon='🍇', layout='wide')

CFG = infer_config()
CN = class_cn()
PRIORS = physical_priors()
REPORT = ROOT / 'reports'

WEIGHT_MODES = {'geometric': '几何体积法（ArUco 自动标定）',
                'geometric_depth': '几何体积法 + 深度尺度传递',
                'relative': '相对尺寸（无参考物）',
                'prior': '类别先验重量'}


@st.cache_resource
def get_resources():
    return FruitPredictor(CFG), load_table(), class_stats(), physical_priors()


@st.cache_resource
def get_segmenter(backend):
    return FruitSegmenter(backend)


predictor, table, stats, priors = get_resources()

st.title('基于 YOLOv8 的水果营养估算系统 3.0')
st.caption('形状感知体积估重 · ArUco 自动尺度标定 · 蒙特卡洛不确定度 · 可食部修正营养计算')

with st.sidebar:
    st.subheader('推理设置')
    strategy = st.selectbox('推理策略', ['fast', 'tta', 'wbf_tta', 'slice'], index=0,
                            help='wbf_tta 用加权框融合多增强结果，定位更稳；slice 提升密集小目标召回')
    conf = st.slider('置信度阈值', 0.05, 0.60, float(CFG.get('conf', 0.25)), 0.05)
    iou = st.slider('NMS IoU', 0.30, 0.90, float(CFG.get('iou', 0.60)), 0.05)

    st.subheader('重量估算')
    mode_key = st.selectbox('估算方式', list(WEIGHT_MODES), index=0,
                            format_func=lambda k: WEIGHT_MODES[k])
    segmenter_backend = 'geometric'
    marker_side_mm = 60.0
    ref_width_mm = ref_pixel_width = None
    if mode_key in ('geometric', 'geometric_depth'):
        segmenter_backend = st.selectbox('掩膜来源', ['geometric', 'sam2', 'fastsam'], index=0,
                                         help='geometric 用类别形状先验拟合；sam2/fastsam 提供更高保真掩膜（更慢）')
        marker_side_mm = st.number_input('ArUco 标记边长(mm)', 10.0, 200.0, 60.0, 1.0)
        st.caption('把 docs/aruco_a4_sheet.png 打印后放在果旁，同框拍摄即可自动解算尺度。')
        with st.expander('没有标记？改用手动参考物'):
            use_manual = st.checkbox('启用手动参考物')
            if use_manual:
                ref_width_mm = st.number_input('参考物实际宽度(mm)', 5.0, 500.0, 54.0, 0.1)
                ref_pixel_width = st.number_input('参考物像素宽度', 1.0, 5000.0, 200.0, 1.0)

    st.divider()
    st.caption('模型：{0}'.format(Path(CFG['model']).name))
    st.caption('类别：{0}'.format(' / '.join(CN.values())))

tab_infer, tab_ablation, tab_docs = st.tabs(['图像分析', '实验与消融', '论文与采集工具'])

with tab_infer:
    files = st.file_uploader('上传水果图片（可多选）', type=['jpg', 'jpeg', 'png'],
                             accept_multiple_files=True)
    if files:
        agg, rows = {}, []
        for f in files:
            img = Image.open(f).convert('RGB')
            arr = np.array(img)[:, :, ::-1]
            res = analyze_v3(predictor, arr, CFG, table=table, priors=priors, stats=stats,
                             weight_mode=mode_key, marker_side_mm=marker_side_mm,
                             ref_width_mm=ref_width_mm, ref_pixel_width=ref_pixel_width,
                             segmenter=get_segmenter(segmenter_backend)
                             if mode_key.startswith('geometric') else None,
                             predict_opts={'mode': strategy, 'conf': conf, 'iou': iou})

            for item in res['nutrition']:
                key = item['class']
                if key not in agg:
                    agg[key] = dict(item)
                    agg[key]['_ci'] = [list(item.get('kcal_ci95') or [0, 0])]
                else:
                    agg[key]['count'] += item['count']
                    for k in ('total_weight_g', 'edible_weight_g', 'kcal', 'protein',
                              'carbs', 'fat', 'fiber', 'sugar', 'vitc_mg', 'potassium_mg'):
                        agg[key][k] = agg[key].get(k, 0) + item.get(k, 0)
                    agg[key]['_ci'].append(list(item.get('kcal_ci95') or [0, 0]))

            rows.append({'图片': f.name,
                         '识别结果': '、'.join('{0}×{1}'.format(CN.get(k, k), v)
                                           for k, v in res['counts'].items()) or '无',
                         '总数': sum(res['counts'].values()),
                         '尺度来源': (res.get('scale_info') or {}).get('source', '无'),
                         '耗时(ms)': res['elapsed_ms']})

            with st.expander('{0} —— 检出 {1} 个目标（{2}）'.format(
                    f.name, sum(res['counts'].values()), res['strategy']), expanded=True):
                c1, c2 = st.columns(2)
                with c1:
                    st.image(img, caption='原图', use_container_width=True)
                with c2:
                    canvas = img.copy()
                    drawer = ImageDraw.Draw(canvas)
                    for d in res['detections']:
                        b = d['xyxy']
                        color = (255, 80, 80) if d.get('weight_g') else (80, 160, 255)
                        drawer.rectangle(b, outline=color, width=3)
                        label = '{0} {1:.2f}'.format(CN.get(d['class'], d['class']), d['conf'])
                        if d.get('weight_g'):
                            label += ' {0:.0f}g'.format(d['weight_g'])
                        drawer.text((b[0] + 3, max(b[1] - 12, 0)), label, fill=color)
                    st.image(canvas, caption='检测与单果估重', use_container_width=True)

                sc = res.get('scale_info') or {}
                if sc.get('found'):
                    st.caption('尺度：{0:.4f} mm/px（{1}，倾角 {2}°）'.format(
                        sc['mm_per_px'], sc.get('source'),
                        round(sc['tilt_deg'], 1) if sc.get('tilt_deg') is not None else '—'))
                elif mode_key.startswith('geometric'):
                    st.warning('未检测到 ArUco 标记，已回退到相对尺寸估算。把标记放在果旁同框重拍可提升精度。')

                if res.get('detections'):
                    df_det = pd.DataFrame([{
                        '类别': CN.get(d['class'], d['class']), '置信度': d['conf'],
                        '单果重量(g)': d.get('weight_g'),
                        '95%CI(g)': '{0}–{1}'.format(*(d.get('weight_ci95') or ['—', '—'])),
                        '体积(cm³)': d.get('volume_cm3'), '形状模型': d.get('shape_model'),
                    } for d in res['detections']])
                    st.dataframe(df_det, use_container_width=True, hide_index=True)

        st.subheader('各图片汇总')
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        if agg:
            st.subheader('营养估算（可食部修正）')
            df = pd.DataFrame(agg.values())
            df['class'] = df['class'].map(lambda x: CN.get(x, x))
            df['单果重量'] = df.apply(lambda r: '{0:.0f} g'.format(r['unit_weight_g']), axis=1)
            show = df.rename(columns={
                'class': '水果', 'count': '数量', '单果重量': '单果重量',
                'total_weight_g': '总重(g)', 'edible_weight_g': '可食重量(g)',
                'kcal': '热量(kcal)', 'protein': '蛋白质(g)', 'carbs': '碳水(g)',
                'fat': '脂肪(g)', 'fiber': '膳食纤维(g)', 'sugar': '糖(g)',
                'vitc_mg': '维C(mg)', 'potassium_mg': '钾(mg)',
            })[['水果', '数量', '单果重量', '总重(g)', '可食重量(g)', '热量(kcal)',
                '蛋白质(g)', '碳水(g)', '脂肪(g)', '膳食纤维(g)', '糖(g)', '维C(mg)', '钾(mg)']]
            st.dataframe(show, use_container_width=True, hide_index=True)

            c = st.columns(5)
            c[0].metric('总重量', '{0:.0f} g'.format(show['总重(g)'].sum()))
            c[1].metric('可食部分', '{0:.0f} g'.format(show['可食重量(g)'].sum()))
            c[2].metric('总热量', '{0:.0f} kcal'.format(show['热量(kcal)'].sum()))
            c[3].metric('碳水', '{0:.1f} g'.format(show['碳水(g)'].sum()))
            c[4].metric('膳食纤维', '{0:.1f} g'.format(show['膳食纤维(g)'].sum()))

            st.download_button('下载营养结果 CSV', show.to_csv(index=False).encode('utf-8-sig'),
                               file_name='nutrition_result_v3.csv', mime='text/csv')
    else:
        st.info('上传图片后可查看检测、单果估重与营养结果；建议同框放置 ArUco 标记以获得最高精度。')

with tab_ablation:
    st.subheader('消融实验结果')
    rows = []
    for preset in ('base_s', 'full', 'p2', 'p2_ema'):
        p = REPORT / 'ablation_{0}.json'.format(preset)
        if not p.exists():
            rows.append({'配置': preset, '状态': '未完成'})
            continue
        d = json.loads(p.read_text(encoding='utf-8'))
        rows.append({'配置': preset,
                     'mAP50': d.get('map50'), 'mAP50-95': d.get('map50_95'),
                     '参数量(M)': d.get('params_m'), 'FLOPs(G)': d.get('flops_g'),
                     '单图延迟(ms)': d.get('latency_ms'), '状态': '完成'})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption('消融链：base_s（YOLOv8s 基线）→ full（+MPDIoU+EMA）→ p2（+P2 小目标头）→ p2_ema（全组合）')

    mc = REPORT / 'eval_battery.md'
    if mc.exists():
        st.markdown(mc.read_text(encoding='utf-8'))
    else:
        st.info('尚未生成评估电池（python -m src.cli battery --weights models/full_best.pt）')

with tab_docs:
    st.subheader('ArUco 标定卡')
    sheet = ROOT / 'docs' / 'aruco_a4_sheet.png'
    if sheet.exists():
        st.image(str(sheet), caption='A4 打印后裁下标记，放在水果旁同框拍摄', use_container_width=True)
    st.subheader('重量真值采集规程')
    proto = ROOT / 'docs' / 'weight_gt_protocol.md'
    if proto.exists():
        st.markdown(proto.read_text(encoding='utf-8'))
    st.subheader('论文写作包')
    kit = ROOT / 'docs' / 'paper_kit.md'
    if kit.exists():
        st.markdown(kit.read_text(encoding='utf-8'))