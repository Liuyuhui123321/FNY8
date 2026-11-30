"""EMA 注意力（Efficient Multi-Scale Attention, ICASSP 2023）。

论文：Efficient Multi-Scale Attention Module with Cross-Spatial Learning。
通过通道分组 + 1x1/3x3 双分支 + 跨空间交互，以极低参数量同时建模通道与空间依赖，
适合密集小目标（葡萄、橙子）场景下增强特征可分性。

实现说明（与 ultralytics 8.4.x 的兼容方式）：
  - parse_model 对未注册进 base_modules 的自定义模块按原样传参、输出通道取输入通道，
    因此本模块采用惰性构建：首次前向时按实际输入通道数创建子层。
    模型初始化时的 stride 探测前向会先于优化器创建触发构建，参数可正常注册与训练。
  - 注册时将 __module__ 指向 ultralytics.nn.tasks，保证 checkpoint 反序列化可解析。
"""
import torch
import torch.nn as nn


class EMA(nn.Module):
    """通道保持的注意力模块。YAML 用法：[-1, 1, EMA, [8]]，8 为分组数。"""

    def __init__(self, factor: int = 8):
        super().__init__()
        self.factor = int(factor)
        self._built = False
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

    def _build(self, c: int, device):
        if c % self.factor != 0:
            raise ValueError('EMA: 通道数 {0} 无法被分组数 {1} 整除'.format(c, self.factor))
        gc = c // self.factor
        self._channels = c
        self.gn = nn.GroupNorm(gc, gc)
        self.conv1x1 = nn.Conv2d(gc, gc, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(gc, gc, kernel_size=3, stride=1, padding=1)
        self._built = True
        self.to(device=device)

    def forward(self, x):
        b, c, h, w = x.shape
        if not self._built:
            self._build(c, x.device)
        elif getattr(self, '_channels', c) != c:
            raise RuntimeError('EMA 实例通道已绑定为 {0}，收到 {1}；请为不同尺度分别实例化'
                               .format(self._channels, c))
        group_x = x.reshape(b * self.factor, -1, h, w)
        # 1x1 分支：水平/垂直方向编码（坐标注意力式）
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        # 3x3 分支：局部空间上下文
        x2 = self.conv3x3(group_x)
        # 跨空间交互：两分支全局描述子做矩阵乘，聚合空间权重
        x11 = self.softmax(self.agp(x1).reshape(b * self.factor, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.factor, c // self.factor, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.factor, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.factor, c // self.factor, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.factor, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)