"""多个实验共用的光瞳内波前误差指标。"""

import numpy as np


def _masked_values(array, mask):
    values = np.asarray(array, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool)
    if values.shape != valid.shape:
        raise ValueError(f"波前与光瞳掩膜形状不同：{values.shape} vs {valid.shape}")
    if not valid.any():
        raise ValueError("光瞳掩膜为空，无法计算波前指标。")
    if not np.isfinite(values[valid]).all():
        raise ValueError("光瞳内波前含 NaN 或无穷大，无法计算指标。")
    return values[valid]


def _residual_metrics(pred, gt, mask):
    pred_values = _masked_values(pred, mask)
    gt_values = _masked_values(gt, mask)
    residual = pred_values - gt_values
    rms_error = float(np.sqrt(np.mean(np.square(residual))))
    rms_gt = float(np.sqrt(np.mean(np.square(gt_values))))
    return {
        "rms_waves": rms_error,
        "mae_waves": float(np.mean(np.abs(residual))),
        "pv_error_waves": float(np.max(residual) - np.min(residual)),
        "rms_ratio": rms_error / rms_gt if rms_gt > 1e-12 else None,
    }


def shape_metrics(pred_zero_mean, gt_zero_mean, mask):
    """比较调用方已按同一形状规范处理的预测波前与标签。"""
    return _residual_metrics(pred_zero_mean, gt_zero_mean, mask)


def direct_wavefront_metrics(pred, gt, mask):
    """直接比较原始预测与 GT，不调整二者的整体偏移。"""
    return _residual_metrics(pred, gt, mask)
