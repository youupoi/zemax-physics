"""物理前向审计、去 piston 形状指标和直接波前误差指标。"""

import numpy as np

from config import WAVELENGTH
from experiment_common.metrics import direct_wavefront_metrics, shape_metrics


def _corr(x, y):
    """计算去均值后的 Pearson 相关系数。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / denom) if denom > 0 else float("nan")


def _image_metrics(sim, raw, mask):
    """汇总光瞳内强度误差、动态范围归一化误差及相关系数。"""
    s = sim[mask].astype(np.float64)
    r = raw[mask].astype(np.float64)
    err = s - r
    scale = np.percentile(r, 99) - np.percentile(r, 1)
    return {
        "mae_pupil": float(np.mean(np.abs(err))),
        "rmse_pupil": float(np.sqrt(np.mean(err ** 2))),
        "max_abs_pupil": float(np.max(np.abs(err))),
        "nrmse_pupil_p99_p1": float(np.sqrt(np.mean(err ** 2)) / max(scale, 1e-15)),
        "corr_pupil": _corr(s, r),
        "mae_full": float(np.mean(np.abs(sim.astype(np.float64) - raw.astype(np.float64)))),
    }


def _shape_metrics(pred, gt, mask):
    """在光瞳区域比较分别去 piston 后的波前形状。"""
    values = shape_metrics(pred, gt, mask)
    values["rms_nm"] = float(values["rms_waves"] * WAVELENGTH * 1e6)
    values["removed_mean_pred_waves"] = float(np.mean(np.asarray(pred)[mask]))
    values["removed_mean_gt_waves"] = float(np.mean(np.asarray(gt)[mask]))
    return values


def _direct_wavefront_metrics(pred, gt, mask):
    """直接比较原始网络输出和原始 GT，不对任一波前去除 piston。"""
    values = direct_wavefront_metrics(pred, gt, mask)
    return {
        "direct_pv_error_waves": values["pv_error_waves"],
        "direct_rms_error_waves": values["rms_waves"],
        "direct_mae_error_waves": values["mae_waves"],
        "direct_rms_ratio": values["rms_ratio"],
    }
