"""边界框回归损失改进：MPDIoU 与 WIoU v1/v3，作为 CIoU 的可插拔替换。

接入方式：ultralytics 的 BboxLoss 通过 `from .metrics import bbox_iou` 引入函数，
本模块替换 ultralytics.utils.loss 命名空间中的 bbox_iou 引用（不改动安装包源码），
在 CIoU=True 的调用路径上返回改进后的 IoU 度量，使 loss = 1 - metric 自然成立。

参考：
  MPDIoU: A Loss for Efficient and Accurate Bounding Box Regression (2023)
  Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism (2023)

说明：MPDIoU 原式以输入图像宽高归一化角点距离；损失函数内部拿不到 imgsz，
此处采用最小外接框宽高归一（社区通用等价实现），保持尺度自适应且数值稳定。
"""
import threading

import torch

_ORIG = None
_LOCK = threading.Lock()
_STATE = {'wiou_mean': None}


def _enclose(box1, box2):
    """box1/box2: (N,4) xyxy。返回 IoU 与外接框、角点距离等公共量。"""
    x1 = torch.max(box1[:, 0], box2[:, 0])
    y1 = torch.max(box1[:, 1], box2[:, 1])
    x2 = torch.min(box1[:, 2], box2[:, 2])
    y2 = torch.min(box1[:, 3], box2[:, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (box1[:, 2] - box1[:, 0]).clamp(min=0) * (box1[:, 3] - box1[:, 1]).clamp(min=0)
    area2 = (box2[:, 2] - box2[:, 0]).clamp(min=0) * (box2[:, 3] - box2[:, 1]).clamp(min=0)
    union = area1 + area2 - inter + 1e-7
    iou = inter / union
    cw = torch.max(box1[:, 2], box2[:, 2]) - torch.min(box1[:, 0], box2[:, 0])
    ch = torch.max(box1[:, 3], box2[:, 3]) - torch.min(box1[:, 1], box2[:, 1])
    return iou, cw, ch


def mpdiou(box1, box2, eps=1e-7):
    """MPDIoU = IoU - d1^2/(cw^2+ch^2) - d2^2/(cw^2+ch^2)，角点距离直接惩罚。

    返回值刻意保持 (N,) 一维：ultralytics 的 BboxLoss 按 (1-iou)*weight 计算，
    若返回 (N,1) 会与 weight(N,) 广播成 (N,N)，使 box_loss 放大数百倍。
    数值范围约为 [-1, 1]；两框相距很远时可为负（对应 loss>1，梯度更强）。
    """
    iou, cw, ch = _enclose(box1, box2)
    denom = cw ** 2 + ch ** 2 + eps
    d1 = (box1[:, 0] - box2[:, 0]) ** 2 + (box1[:, 1] - box2[:, 1]) ** 2
    d2 = (box1[:, 2] - box2[:, 2]) ** 2 + (box1[:, 3] - box2[:, 3]) ** 2
    return iou - d1 / denom - d2 / denom


def wiou(box1, box2, version=3, eps=1e-7, alpha=1.9, delta=0.5, momentum=0.05):
    """WIoU v1：距离注意力加权；v3：非单调聚焦系数，抑制低质量样本梯度主导。

    返回 1 - loss，使上层 (1 - ret) 恰为 WIoU 损失。
    """
    iou, cw, ch = _enclose(box1, box2)
    loss_iou = 1.0 - iou
    cx1 = (box1[:, 0] + box1[:, 2]) / 2
    cy1 = (box1[:, 1] + box1[:, 3]) / 2
    cx2 = (box2[:, 0] + box2[:, 2]) / 2
    cy2 = (box2[:, 1] + box2[:, 3]) / 2
    dist = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2
    r_wiou = torch.exp(dist / (cw ** 2 + ch ** 2 + eps).detach())
    loss = r_wiou * loss_iou
    if version == 3:
        with torch.no_grad():
            batch_mean = loss_iou.mean()
            if _STATE['wiou_mean'] is None:
                _STATE['wiou_mean'] = batch_mean.clone()
            else:
                _STATE['wiou_mean'] = (1 - momentum) * _STATE['wiou_mean'] + momentum * batch_mean
            beta = loss_iou / (_STATE['wiou_mean'] + eps)
            r = beta / (delta * alpha ** (beta - delta))
        loss = r * loss
    return 1.0 - loss


def install_loss(name='ciou'):
    """name: ciou(默认/还原) | mpdiou | wiou1 | wiou3。进程内全局生效。"""
    import ultralytics.utils.loss as L

    global _ORIG
    with _LOCK:
        if _ORIG is None:
            _ORIG = L.bbox_iou
        orig = _ORIG
        if name in (None, 'ciou', 'default'):
            L.bbox_iou = orig
            return 'ciou'
        _STATE['wiou_mean'] = None

        # 关键兼容点：不同 ultralytics 版本 bbox_iou 返回 (N,) 或 (N,1)。
        # BboxLoss 中 (1-iou)*weight 的 weight 为 (N,1)，若本函数返回 (N,)
        # 会广播成 (N,N) 矩阵使损失被放大 N 倍。这里探测原始输出形状并对齐。
        with torch.no_grad():
            probe = orig(torch.zeros(2, 4), torch.ones(2, 4), xywh=False, CIoU=True)
            keepdim = probe.dim() == 2

        def _align(out):
            return out.unsqueeze(-1) if keepdim else out

        if name == 'mpdiou':
            def patched(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
                if CIoU and not xywh:
                    return _align(mpdiou(box1, box2, eps=eps))
                return orig(box1, box2, xywh=xywh, GIoU=GIoU, DIoU=DIoU, CIoU=CIoU, eps=eps)
        elif name in ('wiou1', 'wiou3'):
            ver = 1 if name == 'wiou1' else 3

            def patched(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
                if CIoU and not xywh:
                    return _align(wiou(box1, box2, version=ver, eps=eps))
                return orig(box1, box2, xywh=xywh, GIoU=GIoU, DIoU=DIoU, CIoU=CIoU, eps=eps)
        else:
            raise ValueError('未知损失: {0}'.format(name))
        L.bbox_iou = patched
        return name