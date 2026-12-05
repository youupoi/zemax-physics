"""U1 对公共损失函数的兼容导入层。"""

from experiment_common.losses import (
    _channel_mae,
    legacy_masked_tv as masked_tv,
    masked_l1,
    masked_mse,
    physics_mse_loss,
    physics_phy_loss,
    zero_mean_pupil,
)

__all__ = [
    "_channel_mae", "masked_l1", "masked_mse", "masked_tv",
    "physics_mse_loss", "physics_phy_loss",
    "zero_mean_pupil",
]
