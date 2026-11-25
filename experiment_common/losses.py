"""多个实验共用的光学物理损失、掩膜 L1、TV 与 piston 规范工具。"""

import torch


def masked_l1(a, b, mask):
    """只在掩膜有效区域计算平均绝对误差。"""
    expanded = mask.expand_as(a)
    return (torch.abs(a - b) * expanded).sum() / expanded.sum().clamp_min(1.0)


def _channel_mae(sim, raw, mask):
    """分别计算每个样本、每个通道的掩膜内 MAE。"""
    expanded = mask.expand_as(sim)
    numerator = (torch.abs(sim - raw) * expanded).sum(dim=(-2, -1))
    denominator = expanded.sum(dim=(-2, -1)).clamp_min(1.0)
    return numerator / denominator


def physics_phy_loss(phase, dirs, pos, raw, mask, propagator):
    """传播预测波前后，计算各强度通道的光瞳内 L1 均值。"""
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


def legacy_masked_tv(phase, mask):
    """保留 U1 原有的 TV 批次缩放，确保旧实验续训目标不改变。"""
    dx = phase[:, :, :, 1:] - phase[:, :, :, :-1]
    dy = phase[:, :, 1:, :] - phase[:, :, :-1, :]
    mx = mask[:, :, :, 1:] * mask[:, :, :, :-1]
    my = mask[:, :, 1:, :] * mask[:, :, :-1, :]
    tv_x = (torch.abs(dx) * mx).sum() / mx.sum().clamp_min(1.0)
    tv_y = (torch.abs(dy) * my).sum() / my.sum().clamp_min(1.0)
    return tv_x + tv_y


def zero_mean_pupil(phase, mask):
    """将每幅波前的光瞳内均值设为零；仅用于无监督形状实验。"""
    phase = phase * mask
    count = mask.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0)
    mean = phase.sum(dim=(-2, -1), keepdim=True) / count
    return (phase - mean) * mask
