# API 文档（FastAPI，v3.0）

启动：

```powershell
python -m src.cli serve --port 8000
# 或 uvicorn src.api.main:app --reload
```

交互文档：`http://localhost:8000/docs`

## 相对 2.0 的修复

| 问题 | 2.0 | 3.0 |
|---|---|---|
| 全局配置竞态 | 请求里直接改模块级 `_cfg['strategy']`，并发请求互相覆盖 | 每请求构造 `predict_opts` 透传，全局配置只读 |
| 输入校验 | 无 | 12 MB 上限、图片解码失败 400、参数范围 422 |
| 错误响应 | 直接抛栈 | 统一 HTTPException + 结构化 detail |
| 日志 | 无 | 请求级 filename/mode/耗时 |
| 接口 | 仅 /predict | /predict（兼容）+ /analyze（3.0）+ /classes + /health |

## 接口一览

### GET /health
```json
{"status": "ok", "version": "3.0", "model": "best_v2.pt", "uptime_s": 12.3, "calls": 0}
```

### GET /config
返回生效的 conf / iou / imgsz / strategy / weight_mode / class_conf / fusion。

### GET /classes
类别中文名与营养摘要（kcal_100g、edible_ratio）。

### POST /predict（2.0 兼容）

`multipart/form-data`

| 参数 | 类型 | 说明 |
|---|---|---|
| file | 文件 | 必填，jpg/png，≤12 MB |
| strategy | str | `fast` / `tta` / `wbf_tta` / `slice` |
| conf | float | (0,1) |
| weight_mode | str | `relative` / `prior` / `absolute` |
| ref_width_mm | float | absolute 模式：参考物实际宽度 |
| ref_pixel_width | float | absolute 模式：参考物像素宽度 |

### POST /analyze（3.0）

| 参数 | 类型 | 默认 | 说明 |
|---|---|---|---|
| file | 文件 | — | 必填 |
| strategy | str | 配置值 | 推理策略 |
| conf | float | 配置值 | 全局置信度 |
| weight_mode | str | `geometric` | `geometric` / `geometric_depth` / `relative` / `prior` |
| marker_side_mm | float | 60.0 | ArUco 打印边长 |
| segmenter | str | `geometric` | `geometric` / `sam2` / `fastsam` |
| ref_width_mm / ref_pixel_width | float | null | 无 ArUco 时的手动参考物 |

响应（节选）：

```json
{
  "detections": [
    {"class": "orange", "conf": 0.694, "xyxy": [464.2, 282.9, 636.4, 414.0],
     "weight_g": 226.6, "weight_std": 71.2, "weight_ci95": [113.2, 382.8],
     "edible_weight_g": 167.5, "source": "geometric", "volume_cm3": 222.0,
     "shape_model": "sphere", "diameter_mm": 75.8, "mm_per_px": 0.5042}
  ],
  "counts": {"orange": 1},
  "nutrition": [{"class": "orange", "count": 1, "unit_weight_g": 226.6,
                 "total_weight_g": 226.6, "edible_weight_g": 167.5,
                 "kcal": 78.73, "kcal_ci95": [.., ..], "fiber": 4.02, "vitc_mg": 89.11}],
  "totals": {...},
  "scale_info": {"mm_per_px": 0.5042, "source": "aruco", "tilt_deg": 2.1},
  "segmented": true, "has_depth": false, "elapsed_ms": 512.7
}
```

### 错误码

| 码 | 场景 |
|---|---|
| 400 | 图片无法解码 |
| 413 | 超过 12 MB |
| 422 | strategy / weight_mode / segmenter 非法，conf 越界 |

## 并发与部署建议

- 单进程默认单模型实例，`_lock` 保护懒加载；多 worker 部署（`uvicorn --workers 4`）时每进程各持一份模型。
- GPU 显存 6 GB 下建议 `--workers 1`，用批处理或队列提高吞吐。
- 生产环境加 Nginx 反代 + `--limit-concurrency`，并把日志接入 JSON 格式。
