"""生成测试集波前形状对比图，采用项目约定的多面板展示样式。"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"max": 0.0, "min": 0.0, "pv": 0.0, "rms": 0.0}
    return {
        "max": float(np.max(values)),
        "min": float(np.min(values)),
        "pv": float(np.max(values) - np.min(values)),
        "rms": float(np.sqrt(np.mean(values ** 2))),
    }


def _symmetric_limit(*arrays):
    """返回严格大于输入数组绝对值最大值的对称色标半宽。"""
    max_abs = max(
        (float(np.max(np.abs(values))) for values in arrays if values.size),
        default=0.0,
    )
    if not np.isfinite(max_abs):
        raise ValueError("颜色范围数据包含非有限值。")
    # 留出少量边距，并保证全零/极小数据仍有可读的颜色范围。
    limit = max(max_abs * 1.05, max_abs + 1e-12, 1e-12)
    return float(limit)


def save_shape_grid(
    samples,
    pupil_mask,
    save_path,
    title="Wavefront Reconstruction Examples",
    dpi=300,
):
    """保存 GT、预测和两种色标下的同一原始残差，并标注光瞳内统计量。

    每个样本行独立定标。前三幅图共用以零为中心的对称色标；最后一幅图使用
    仅由该样本残差决定的独立对称色标。残差始终直接计算为 pred - gt，
    不额外减去残差均值。光瞳外显示为白色。
    """
    if not samples:
        raise ValueError("波前对比图至少需要一个样本。")

    mask = np.asarray(pupil_mask, dtype=bool)
    prepared = []
    for item in samples:
        gt = np.asarray(item["gt"], dtype=np.float64)
        pred = np.asarray(item["pred"], dtype=np.float64)
        if gt.shape != mask.shape or pred.shape != mask.shape:
            raise ValueError(
                f"波前图形状必须与光瞳掩膜 {mask.shape} 一致；"
                f"当前 gt={gt.shape}，pred={pred.shape}。"
            )
        residual = pred - gt
        if not np.isfinite(gt[mask]).all() or not np.isfinite(pred[mask]).all():
            raise ValueError(f"数据组 {item.get('group', 'sample')} 的光瞳内波前包含非有限值。")
        # 最后一列不做任何额外均值校正；两列 residual 使用相同数据。
        prepared.append((item, gt, pred, residual))

    # 将无效像素显示为白色，使圆形光瞳边界清楚可见。
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("white")
    text_bbox = {
        "boxstyle": "round,pad=0.3", "facecolor": "black",
        "edgecolor": "none", "alpha": 1.0,
    }

    n_samples = len(prepared)
    fig = plt.figure(figsize=(22, 5 * n_samples), dpi=dpi)
    fig.suptitle(title, fontsize=24, fontweight="bold", y=0.98)
    grid = GridSpec(
        n_samples, 6, figure=fig, wspace=0.08, hspace=0.3,
        top=0.93, bottom=0.10, left=0.06, right=0.96,
        width_ratios=[1, 1, 1, 0.12, 1, 0.12],
    )

    for row, (item, gt, pred, residual) in enumerate(prepared):
        gt_view = np.where(mask, gt, np.nan)
        pred_view = np.where(mask, pred, np.nan)
        residual_view = np.where(mask, residual, np.nan)
        shared_limit = _symmetric_limit(
            gt[mask], pred[mask], residual[mask]
        )
        single_limit = _symmetric_limit(residual[mask])
        vmin_shared, vmax_shared = -shared_limit, shared_limit
        vmin_single, vmax_single = -single_limit, single_limit

        gt_stats = _stats(gt[mask])
        pred_stats = _stats(pred[mask])
        residual_stats = _stats(residual[mask])
        denominator = gt_stats["rms"]
        residual_ratio = residual_stats["rms"] / denominator if denominator > 1e-10 else 0.0

        ax_gt = fig.add_subplot(grid[row, 0])
        im_gt = ax_gt.imshow(
            gt_view, cmap=cmap, vmin=vmin_shared, vmax=vmax_shared, origin="lower"
        )
        ax_gt.set_title("Ground Truth", fontsize=14, pad=10)
        ax_gt.axis("off")
        ax_gt.text(
            -0.2, 0.5, f"Sample {row + 1:02d}", fontsize=14,
            va="center", ha="right", transform=ax_gt.transAxes,
            rotation=90, fontweight="bold",
        )
        ax_gt.text(
            0.02, 0.02, f"Max: {gt_stats['max']:.3f}λ\nMin: {gt_stats['min']:.3f}λ",
            color="white", fontsize=9, ha="left", va="bottom",
            transform=ax_gt.transAxes, bbox=text_bbox,
        )
        ax_gt.text(
            0.98, 0.02, f"PV: {gt_stats['pv']:.3f}λ\nRMS: {gt_stats['rms']:.3f}λ",
            color="white", fontsize=9, ha="right", va="bottom",
            transform=ax_gt.transAxes, bbox=text_bbox,
        )

        ax_pred = fig.add_subplot(grid[row, 1])
        ax_pred.imshow(
            pred_view, cmap=cmap, vmin=vmin_shared, vmax=vmax_shared, origin="lower"
        )
        ax_pred.set_title("Predicted", fontsize=14, pad=10)
        ax_pred.axis("off")
        ax_pred.text(
            0.02, 0.02, f"Max: {pred_stats['max']:.3f}λ\nMin: {pred_stats['min']:.3f}λ",
            color="white", fontsize=9, ha="left", va="bottom",
            transform=ax_pred.transAxes, bbox=text_bbox,
        )
        ax_pred.text(
            0.98, 0.02, f"PV: {pred_stats['pv']:.3f}λ\nRMS: {pred_stats['rms']:.3f}λ",
            color="white", fontsize=9, ha="right", va="bottom",
            transform=ax_pred.transAxes, bbox=text_bbox,
        )

        ax_residual = fig.add_subplot(grid[row, 2])
        ax_residual.imshow(
            residual_view, cmap=cmap, vmin=vmin_shared, vmax=vmax_shared, origin="lower"
        )
        ax_residual.set_title("Residual (Shared)", fontsize=14, pad=10)
        ax_residual.axis("off")
        ax_residual.text(
            0.02, 0.02,
            f"Max: {residual_stats['max']:.3f}λ\nMin: {residual_stats['min']:.3f}λ",
            color="white", fontsize=9, ha="left", va="bottom",
            transform=ax_residual.transAxes, bbox=text_bbox,
        )
        ax_residual.text(
            0.98, 0.02,
            f"PV: {residual_stats['pv']:.3f}λ\nRMS: {residual_stats['rms']:.4f}λ",
            color="white", fontsize=9, ha="right", va="bottom",
            transform=ax_residual.transAxes, bbox=text_bbox,
        )
        ax_residual.text(
            0.98, 0.98, f"RMS Ratio: {residual_ratio:.4f}", color="white",
            fontsize=10, ha="right", va="top", transform=ax_residual.transAxes,
            bbox=text_bbox,
        )
        cbar_shared = fig.colorbar(
            im_gt, cax=fig.add_subplot(grid[row, 3]),
            ticks=[-shared_limit, 0.0, shared_limit],
        )
        cbar_shared.set_label("Waves (λ)", fontsize=10, rotation=90, labelpad=10)
        cbar_shared.ax.tick_params(labelsize=8)

        ax_sym = fig.add_subplot(grid[row, 4])
        im_sym = ax_sym.imshow(
            residual_view, cmap=cmap, vmin=vmin_single, vmax=vmax_single, origin="lower"
        )
        ax_sym.set_title("Residual (Single)", fontsize=14, pad=10)
        ax_sym.axis("off")
        ax_sym.text(
            0.02, 0.02,
            f"Max: {residual_stats['max']:.3f}λ\nMin: {residual_stats['min']:.3f}λ",
            color="white", fontsize=9, ha="left", va="bottom",
            transform=ax_sym.transAxes, bbox=text_bbox,
        )
        ax_sym.text(
            0.98, 0.02,
            f"PV: {residual_stats['pv']:.3f}λ\nRMS: {residual_stats['rms']:.4f}λ",
            color="white", fontsize=9, ha="right", va="bottom",
            transform=ax_sym.transAxes, bbox=text_bbox,
        )
        ax_sym.text(
            0.98, 0.98, f"RMS Ratio: {residual_ratio:.4f}", color="white",
            fontsize=10, ha="right", va="top", transform=ax_sym.transAxes,
            bbox=text_bbox,
        )
        cbar_sym = fig.colorbar(
            im_sym, cax=fig.add_subplot(grid[row, 5]),
            ticks=[-single_limit, 0.0, single_limit],
        )
        cbar_sym.set_label("Waves (λ)", fontsize=10, rotation=90, labelpad=10)
        cbar_sym.ax.tick_params(labelsize=8)

    output = Path(save_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output
