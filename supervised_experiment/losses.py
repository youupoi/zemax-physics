"""S1 的未去 piston 有监督复合训练目标。"""

import torch

from experiment_common.losses import masked_l1, masked_tv, physics_phy_loss
from .config import LAMBDA_L1, LAMBDA_PHY, LAMBDA_TV


def supervised_losses(pred, gt, dirs, pos, raw, mask, propagator):
    """对原始预测与标签计算 L1、物理一致性、TV 及加权总损失。"""
    loss_l1 = masked_l1(pred, gt, mask)
    loss_phy = physics_phy_loss(pred, dirs, pos, raw, mask, propagator)
    loss_tv = masked_tv(pred, mask)
    total = LAMBDA_L1 * loss_l1 + LAMBDA_PHY * loss_phy + LAMBDA_TV * loss_tv
    return total, loss_l1, loss_phy, loss_tv
