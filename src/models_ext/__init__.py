"""自定义模型扩展注册入口。

任何加载/构建含自定义模块（EMA）的权重之前，必须先 import 本包：
    import src.models_ext  # 完成注册
注册内容：
  1. EMA 注入 ultralytics.nn.tasks 命名空间（parse_model 通过 globals()[name] 解析），
     并将 __module__ 指向该命名空间，保证 checkpoint pickle 可反序列化。
  2. 提供 install_loss 用于切换 MPDIoU / WIoU 回归损失。
"""
from ultralytics.nn import tasks as _tasks

from .attention import EMA
from .losses import install_loss

_registered = False


def register():
    global _registered
    if _registered:
        return
    EMA.__module__ = 'ultralytics.nn.tasks'
    _tasks.EMA = EMA
    _registered = True


register()

__all__ = ['EMA', 'install_loss', 'register']