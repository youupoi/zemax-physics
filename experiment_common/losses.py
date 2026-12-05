"""多个实验共用的光学物理损失、掩膜误差、TV 与 piston 规范工具。"""

import torch


def masked_l1(a, b, mask):
    """只在掩膜有效区域计算平均绝对误差。"""
    expanded = mask.expand_as(a)
    return (torch.abs(a - b) * expanded).sum() / expanded.sum().clamp_min(1.0)

def masked_mse(a, b, mask):
    """只在掩膜有效区域计算平均平方误差。"""
    expanded = mask.expand_as(a)
    return (torch.square(a - b) * expanded).sum() / expanded.sum().clamp_min(1.0)

def _channel_mae(sim, raw, mask):
    """分别计算每个样本、每个通道的掩膜内 MAE。"""
    expanded = mask.expand_as(sim)
    numerator = (torch.abs(sim - raw) * expanded).sum(dim=(-2, -1))
    denominator = expanded.sum(dim=(-2, -1)).clamp_min(1.0)
    return numerator / denominator

def _channel_mse(sim, raw, mask):
    """分别计算每个样本、每个通道的掩膜内 MSE。"""
    expanded = mask.expand_as(sim)
    numerator = (torch.square(sim - raw) * expanded).sum(dim=(-2, -1))
    denominator = expanded.sum(dim=(-2, -1)).clamp_min(1.0)
    return numerator / denominator

def physics_mae_loss(phase, dirs, pos, raw, mask, propagator):
    """计算传播强度与观测强度之间的光瞳内 MAE。"""
    sim = propagator(phase, dirs, pos)
    return _channel_mae(sim, raw, mask).mean()

def physics_mse_loss(phase, dirs, pos, raw, mask, propagator):
    """计算传播强度与观测强度之间的光瞳内 MSE。"""
    sim = propagator(phase, dirs, pos)
    return _channel_mse(sim, raw, mask).mean()

def physics_phy_loss(phase, dirs, pos, raw, mask, propagator):
    """保留旧版物理 MAE 调用语义；新训练代码应显式选择 MAE 或 MSE。"""
    sim = propagator(phase, dirs, pos)
    return _channel_mae(sim, raw, mask).mean()


def masked_tv(phase, mask):
    """计算按批次和光瞳内相邻像素对取平均的各向异性总变差。"""
    dx = phase[:, :, :, 1:] - phase[:, :, :, :-1]
    dy = phase[:, :, 1:, :] - phase[:, :, :-1, :]
    mx = (mask[:, :, :, 1:] * mask[:, :, :, :-1]).expand_as(dx)
    my = (mask[:, :, 1:, :] * mask[:, :, :-1, :]).expand_as(dy)
    tv_x = (torch.abs(dx) * mx).sum() / mx.sum().clamp_min(1.0)
    tv_y = (torch.abs(dy) * my).sum() / my.sum().clamp_min(1.0)
    return tv_x + tv_y


def zero_mean_pupil(phase, mask):
    """将每幅波前的光瞳内均值设为零；仅用于无监督形状实验。"""
    phase = phase * mask
    count = mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    mean = phase.sum(dim=(-2, -1), keepdim=True) / count
    return (phase - mean) * mask
