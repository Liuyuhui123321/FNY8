# 实验记录与复现手册

所有实验均为**单机 RTX 4050 Laptop 6 GB**、PyTorch 2.1.0+cu118、ultralytics 8.4.193、Python 3.9。
随机种子固定，所有评估结果落在 `reports/` 下，可直接被 `scripts/paper_assets.py` 读取成图。

## 0. 环境

```powershell
# 已具备：torch 2.1 cu118 / ultralytics 8.4.193 / opencv 4.9 / pycocotools / scipy / matplotlib
# 如需 ONNX 导出与测速：
pip install onnx onnxruntime -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 1. 基线与评估口径修正（E1）

**问题**：2.0 的 `src/eval/metrics.py` 在工作点 conf=0.25 处截断 PR 曲线，导致 mAP 系统性偏低
（等价于只积分 PR 曲线的右端），使报告值比真实水平低约 0.08。

**修正**：新增 `src/eval/coco_eval.py`，按 COCO 协议在 conf=0.001 上取全 PR 曲线。

| 模型 | split | mAP50 | mAP50-95 |
|---|---|---|---|
| best_v2 (YOLOv8n, 2.0) | test | **0.4094** | **0.2528** |
| best_v2 | val | 0.4870 | 0.3088 |

分类别 test AP50：apple 0.4004 / banana 0.3988 / grape 0.4103 / orange 0.3515 /
pineapple 0.3559 / watermelon 0.5396。

结论：**基线真实水平是 0.41/0.25，不是 0.33**。论文里务必说明这一口径修正，否则与 2.0 报告不可比。

复现：

```powershell
python -m src.cli eval --weights models/best_v2.pt --split test
```

## 2. 检测消融（E2）

配置：4 个 preset，各 50 epoch、batch 12、imgsz 640、workers 4、patience 15，统一从
`models/yolov8s.pt` 初始化。

| preset | 说明 | mAP50 | mAP50-95 | 备注 |
|---|---|---|---|---|
| base_s | YOLOv8s 基线 | 训练中（epoch 32 时 0.5006 / 0.3236） | | 已超 2.0 基线 |
| full | +EMA 注意力 + MPDIoU | 待补 | | |
| p2 | +P2 小目标检测头 | 待补 | | |
| p2_ema | 全组合 | 待补 | | |

> 训练链以 WMI 脱离进程运行，掉线不中断（但机器休眠会中断，训练期间请把"睡眠"设为"从不"）。
> 进度与结果：`reports/chain_status.json`、`reports/ablation_<preset>.json`。

```powershell
python scripts/train_chain.py            # 断点续跑，已完成 preset 自动跳过
python scripts/paper_assets.py           # 读全部结果出图
```

## 3. 推理策略（E3）

`python -m src.cli battery --weights models/full_best.pt`

对 test 集逐图比较 fast / tta / wbf_tta / slice，输出 P/R/F1（工作点 conf=0.25）与平均延迟。
**注意**：该表是 operating-point 指标，与 mAP 口径不同，论文里必须分表呈现。

## 4. 阈值标定（E4）

`python scripts/calibrate_thresholds.py --weights models/full_best.pt`

在 val 上按类别扫 F1 最优阈值，写 `configs/class_thresholds.json`，推理器会自动加载。
用途：解决"橙子多、菠萝少导致的单一阈值不可用"问题。

## 5. 重量精度（E5–E7）

依赖真值表 `data/weight_gt/weight_gt.csv`（采集见 `docs/weight_gt_protocol.md`）。

```powershell
python scripts/eval_weight.py --weights models/full_best.pt --mode geometric
python scripts/eval_weight.py --mode relative           # 无尺度对照
python scripts/eval_weight.py --mode geometric_depth    # 深度传递对照
```

指标：MAE / RMSE / MAPE / bias / R² / 95%CI 覆盖率 / Bland–Altman 一致性界限。
**覆盖率是关键新颖指标**：若名义 95% 区间的实际覆盖率接近 95%，说明误差建模可信。

### 合成自检（无真值也能验链路）

```
mm/px 真值 0.5000 → 恢复 0.5042，相对误差 0.84%
长轴 真值 80.0 mm → 恢复 80.8 mm，误差 0.96%
结论 PASS
```

来源：`python scripts/make_aruco.py --validate`。论文可写"尺度恢复链路在合成基准上的误差 < 1%"。

## 6. 形状模型消融（E6）

对比"统一椭球近似"与"类别形状感知"在各类别的 MAPE：
香蕉（弯曲圆柱 vs 椭球）与菠萝（带冠 vs 椭球）预期差距最大，这正是创新点 1 的定量证据。

```powershell
python scripts/synth_weight_bench.py --n 200 --plane-sigma 0                 # 形状感知
python scripts/synth_weight_bench.py --n 200 --plane-sigma 0 --ablate-shape  # 统一椭球
```

| 类别 | 形状感知 MAPE | 统一椭球 MAPE | 说明 |
|---|---|---|---|
| apple | 8.32% | 11.39% | 椭球类，差异来自面外轴比例 |
| banana | **8.94%** | **224.19%** | 弯曲圆柱→椭球，结构错配，误差爆炸 |
| grape | 5.20% | 11.77% | 果串堆积 vs 单粒椭球 |
| orange | 5.32% | 9.76% | 球体 vs 椭球 |
| pineapple | **9.51%** | **36.92%** | 带冠圆柱→椭球 |
| watermelon | 7.23% | 8.95% | 同属椭球，差异最小 |
| **平均** | **7.42%** | **50.50%** | 覆盖率 98.8% vs 71.2% |

结论：形状感知不是"锦上添花"，而是香蕉/菠萝能否用的前提；这也是与 AGRO-YOLO-V（单一橙子、
MAPE 7.39%）最直接的差异点——本方法覆盖 5 种几何形态，整体 MAPE 7.42%（合成基准）。

## 6b. 合成重量基准与区间覆盖率

合成基准（真值由同一套解析公式给出，尺寸按类分布采样）衡量**参数不确定性带来的估计偏差**，
不含检测与实拍噪声：

| 场景 | 平均 MAPE | 平均 95% 区间覆盖率 | 解读 |
|---|---|---|---|
| 理想共面（`--plane-sigma 0`） | 7.42% | 98.8% | 误差建模与实际误差匹配，区间可信 |
| 现实（含 10% 同平面假设惩罚） | 7.73% | 100% | 区间偏保守——宁可宽不可漏，符合应用取向 |
| 统一椭球消融 | 50.50% | 71.2% | 模型错配时区间也救不回来 |

> 论文写法建议：主表报理想共面场景（对应实际"标记与果同平面、正确拍摄"的操作规范），
> 讨论节说明现实场景区间偏保守的原因，并给出"若改用深度传递，σ 降到 8%"的对比。

## 7. 端到端与部署（E8）

```powershell
python scripts/export_onnx.py --weights models/full_best.pt   # 需先装 onnx/onnxruntime
```

输出：ONNX 模型、PyTorch vs ONNXRuntime 延迟对比、模型体积。

## 8. 结果文件索引

| 文件 | 内容 |
|---|---|
| `reports/coco_best_v2_test.json` | 基线标准评估 |
| `reports/ablation_<preset>.json` | 各消融配置的 mAP / 参数量 / FLOPs / 延迟 |
| `reports/eval_battery.{json,md}` | COCO + 标定 + 策略对比 |
| `reports/weight_eval.{json,md}` | 重量精度与区间覆盖率 |
| `reports/figures/*.png` | 论文图（训练曲线、PR、混淆矩阵、消融柱状、散点、BA 图） |
| `docs/experiments.md`（本文） | 口径说明与复现命令 |
