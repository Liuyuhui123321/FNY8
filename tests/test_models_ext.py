"""改进模块测试：MPDIoU/WIoU 形状与数值、EMA 注意力前向与惰性通道适配。"""
import pytest
import torch

from src.models_ext.losses import mpdiou, wiou


def test_mpdiou_returns_1d_and_bounded():
    """关键回归：必须返回 (N,)，否则 (1-iou)*weight 会广播成 (N,N) 放大损失。"""
    pred = torch.tensor([[0., 0., 10., 10.], [5., 5., 15., 15.]])
    gt = torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 10.]])
    out = mpdiou(pred, gt)
    assert out.shape == (2,)
    assert float(out[0]) == pytest.approx(1.0, abs=1e-5)
    assert -1 <= float(out[1]) < 1  # 相距远时允许为负（loss>1）


def test_mpdiou_identical_boxes_is_one():
    b = torch.tensor([[10., 10., 20., 20.]])
    assert float(mpdiou(b, b)[0]) == pytest.approx(1.0, abs=1e-5)


def test_mpdiou_bad_predictions_lower_than_good():
    gt = torch.tensor([[0., 0., 20., 20.]])
    good = torch.tensor([[2., 2., 22., 22.]])
    bad = torch.tensor([[50., 50., 70., 70.]])
    assert float(mpdiou(good, gt)[0]) > float(mpdiou(bad, gt)[0])


def test_wiou_versions_bounded_and_shaped():
    pred = torch.tensor([[0., 0., 10., 10.]])
    gt = torch.tensor([[2., 2., 12., 12.]])
    for v in (1, 2, 3):
        out = wiou(pred, gt, version=v)
        assert out.shape == (1,)
        assert -0.1 <= float(out[0]) <= 1.05


def test_ema_forward_preserves_shape():
    from src.models_ext.attention import EMA
    for c in (32, 64, 128):
        m = EMA(factor=8)          # 每个尺度独立实例（EMA 通道绑定）
        x = torch.randn(2, c, 20, 20)
        y = m(x)
        assert y.shape == x.shape
        assert torch.isfinite(y).all()


def test_ema_channel_mismatch_raises():
    from src.models_ext.attention import EMA
    m = EMA(factor=8)
    m(torch.randn(1, 32, 10, 10))
    with pytest.raises(RuntimeError):
        m(torch.randn(1, 64, 10, 10))


def test_ema_is_injectable_by_name():
    """确认模块可被 ultralytics parse_model 通过 globals 解析。"""
    import src.models_ext  # noqa: F401
    import ultralytics.nn.tasks as tasks
    assert hasattr(tasks, 'EMA')