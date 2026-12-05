"""S1 的未去 piston 有监督复合训练目标。"""

import torch

from experiment_common.losses import masked_mse, masked_tv, physics_mse_loss
from .config import LAMBDA_PHY_MSE, LAMBDA_TV, LAMBDA_WAVE_MSE


def supervised_losses(pred, gt, dirs, pos, raw, mask, propagator):
    """对原始预测与标签计算波前 MSE、物理强度 MSE、TV 及加权总损失。"""
    loss_wave_mse = masked_mse(pred, gt, mask)
    loss_phy_mse = physics_mse_loss(pred, dirs, pos, raw, mask, propagator)
    loss_tv = masked_tv(pred, mask)
    total = (
        LAMBDA_WAVE_MSE * loss_wave_mse
        + LAMBDA_PHY_MSE * loss_phy_mse
        + LAMBDA_TV * loss_tv
    )
    return total, loss_wave_mse, loss_phy_mse, loss_tv
