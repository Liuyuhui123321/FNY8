# 水果营养估算系统 3.0

基于 YOLOv8 改进检测 + 形状感知体积建模 + ArUco 自动标定 + 蒙特卡洛不确定度的一条龙
"检测 → 重量 → 可食部 → 营养"系统。面向毕业论文与期刊投稿，兼顾商业级工程规范。

## 亮点

- **检测**：YOLOv8s + P2 小目标头 + EMA 注意力 + MPDIoU，四级消融可归因
- **重量**：按类别形状（椭球/球/弯曲圆柱/带冠圆柱/果串）重建体积，单目尺度由 ArUco 自动解算
- **不确定度**：2000 次蒙特卡洛合成尺度/轴长/形状/密度四路误差，输出 95% CI 与覆盖率
- **营养**：可食部修正（香蕉 59%、西瓜 59%…）+ 纤维/糖/维C/钾，一阶误差传播
- **工程**：59 项单元测试、请求级配置隔离、统一 CLI、FastAPI + Streamlit、中文路径安全 IO

## 快速开始

```powershell
# 单图分析（自动检测 ArUco 标定）
python -m src.cli analyze --image samples/synthetic_scale.png --mode geometric

# 标准 COCO 评估
python -m src.cli eval --weights models/best_v2.pt --split test

# 评估电池（COCO + 阈值标定 + 推理策略）
python -m src.cli battery --weights models/full_best.pt

# 交互界面
streamlit run src/ui/app.py

# 服务
python -m src.cli serve --port 8000
```

## 目录

```
configs/       infer.yaml / physical_priors.yaml / nutrition_v3.csv / class_stats.json
src/core/      shapes, scale, weight, uncertainty, nutrition, pipeline, io_utils
src/models_ext/ EMA 注意力, MPDIoU/WIoU
src/inference/ predictor(fast/tta/wbf_tta/slice), fusion(WBF), segmenter, depth
src/eval/      coco_eval, calibrate, weight_metrics, metrics(2.0 保留)
src/api/       FastAPI（/predict 兼容、/analyze 3.0）
src/ui/        Streamlit 三页签
scripts/       训练链、标定、评估、图表、导出、采集
tests/         59 项单元测试
docs/          architecture / paper_kit / weight_gt_protocol / experiments / api
```

## 文档入口

| 文档 | 内容 |
|---|---|
| `docs/architecture.md` | 分层设计、数据流、误差预算论证、已知边界 |
| `docs/paper_kit.md` | **论文写作包**：选题、创新点、大纲、实验表、期刊策略、复试话术 |
| `docs/experiments.md` | 基线复评、消融、复现命令、结果索引 |
| `docs/weight_gt_protocol.md` | 重量真值采集规程（决定论文可信度） |
| `docs/api.md` | 接口与并发部署 |

## 版本差异（2.0 → 3.0）

| 项 | 2.0 | 3.0 |
|---|---|---|
| 检测 | YOLOv8n | YOLOv8s+P2+EMA+MPDIoU（消融验证） |
| mAP 口径 | 工作点截断（虚低 ~0.08） | COCO 标准协议 |
| 重量 | 相对尺寸 ±20% | 形状体积 + 尺度标定 + CI |
| 营养 | 总重×每100g | 可食部 + 微量 + 误差传播 |
| API | 全局配置竞态 | 请求级隔离 + 校验 + 日志 |
| 测试 | 无 | 59 项 |

## 许可与引用

学术使用请引用本项目与 `docs/paper_kit.md` 中列出的原始文献（EMA/ICASSP 2023、MPDIoU 2023、
WBF 2019、中国食物成分表第 2 版）。
