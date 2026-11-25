"""实验和指标共用的圆形光瞳掩膜。"""

import numpy as np

from config import D, N


def pupil_mask_numpy():
    """按传播模型使用的坐标约定生成 NumPy 光瞳掩膜。"""
    x_coords = np.linspace(-D / 2, D / 2, N)
    y_coords = np.linspace(D / 2, -D / 2, N)
    xp_grid, yp_grid = np.meshgrid(x_coords, y_coords, indexing="xy")
    return (xp_grid ** 2 + yp_grid ** 2) <= (D / 2) ** 2
