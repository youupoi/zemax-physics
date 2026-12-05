"""在模型选定后评估留出测试集，并生成指标、波前图和损失曲线。"""

import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from shape_visualization import save_shape_grid
from .losses import masked_l1, zero_mean_pupil
from .metrics import _direct_wavefront_metrics, _shape_metrics


def evaluate_test_set(
    model,
    best_path,
    test_loader,
    propagator,
    mask,
    device,
    pin_memory,
    train_dir,
    history,
    best_val,
    best_epoch,
    physics_loss_label="MSE",
):
    """加载验证集选出的最佳权重，比较去 piston 后的测试波前形状并保存结果。"""
    if not best_path.is_file():
        raise RuntimeError("训练过程没有生成最佳模型检查点。")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    pupil_mask = propagator.mask.cpu().numpy().astype(bool)
    test_rows = []
    shape_viz = []
    direct_viz = []
    # 测试阶段才读取 GT；同时保留原始输出用于直接误差，并另算去 piston 形状误差。
    test_start = time.perf_counter()
    inference_seconds = 0.0
    cuda_inference_events = []
    with torch.no_grad():
        for norm, raw, pos, dirs, names, gt in test_loader:
            norm = norm.to(device, non_blocking=pin_memory)
            raw = raw.to(device, non_blocking=pin_memory)
            pos = pos.to(device, non_blocking=pin_memory)
            dirs = dirs.to(device, non_blocking=pin_memory)
            gt = gt.to(device, non_blocking=pin_memory)
            if device.type == "cuda":
                inference_start = torch.cuda.Event(enable_timing=True)
                inference_end = torch.cuda.Event(enable_timing=True)
                inference_start.record()
                pred_model = model(norm)
                inference_end.record()
                cuda_inference_events.append((inference_start, inference_end))
            else:
                inference_start_time = time.perf_counter()
                pred_model = model(norm)
                inference_seconds += time.perf_counter() - inference_start_time

            # 直接指标用未经均值校正的网络输出和原始 GT。
            pred_raw = pred_model[0, 0].detach().cpu().numpy()
            gt_raw = gt[0, 0].detach().cpu().numpy()
            direct_metrics = _direct_wavefront_metrics(pred_raw, gt_raw, pupil_mask)

            # 形状指标和物理强度重投影继续使用零光瞳均值的波前。
            pred = zero_mean_pupil(pred_model, mask)[0, 0].detach().cpu().numpy()
            gt_zero = zero_mean_pupil(gt, mask)[0, 0].detach().cpu().numpy()
            metrics = _shape_metrics(pred, gt_zero, pupil_mask)
            metrics.update(direct_metrics)
            pred_t = torch.from_numpy(pred)[None, None].to(device)
            # 强度误差使用去均值预测的物理前向结果；GT 不参与此预测过程。
            sim = propagator(pred_t, dirs, pos)
            metrics["forward_intensity_mae_strict_float64_boundary"] = float(
                masked_l1(sim, raw, mask).item()
            )
            metrics["group"] = names[0]
            test_rows.append(metrics)
            shape_viz.append({
                "group": names[0], "pred": pred, "gt": gt_zero,
                "rms": metrics["rms_waves"],
            })
            direct_viz.append({
                "group": names[0], "pred": pred_raw, "gt": gt_raw,
                "rms": direct_metrics["direct_rms_error_waves"],
            })

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        inference_seconds = sum(
            start.elapsed_time(end) / 1000.0
            for start, end in cuda_inference_events
        )
    total_test_time = time.perf_counter() - test_start

    test_csv = train_dir / "test_shape_metrics.csv"
    with test_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(test_rows[0].keys()))
        writer.writeheader()
        writer.writerows(test_rows)

    run_settings = checkpoint.get("run_config", {})
    summary = {
        "experiment": run_settings.get("experiment", "U1_unsupervised_wavefront_shape"),
        "test_samples": len(test_rows), "best_epoch": best_epoch,
        "best_val_total": best_val, "device": str(device),
    }
    for key in (
        "rms_waves", "mae_waves", "pv_error_waves",
        "rms_nm", "forward_intensity_mae_strict_float64_boundary",
    ):
        values = np.asarray([row[key] for row in test_rows], dtype=np.float64)
        summary[key] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }
    shape_rms_ratios = np.asarray(
        [row["rms_ratio"] for row in test_rows if row["rms_ratio"] is not None],
        dtype=np.float64,
    )
    if shape_rms_ratios.size:
        summary["rms_ratio"] = {
            "mean": float(np.mean(shape_rms_ratios)),
            "median": float(np.median(shape_rms_ratios)),
            "std": float(np.std(shape_rms_ratios)),
            "p95": float(np.percentile(shape_rms_ratios, 95)),
            "max": float(np.max(shape_rms_ratios)),
            "valid_samples": int(shape_rms_ratios.size),
        }
    else:
        summary["rms_ratio"] = {
            "mean": None, "median": None, "std": None, "p95": None,
            "max": None, "valid_samples": 0,
        }
    direct_metric_keys = (
        "direct_pv_error_waves", "direct_rms_error_waves",
        "direct_mae_error_waves", "direct_rms_ratio",
    )
    direct_summary = {}
    for key in direct_metric_keys:
        values = np.asarray(
            [row[key] for row in test_rows if row[key] is not None],
            dtype=np.float64,
        )
        if values.size:
            direct_summary[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "valid_samples": int(values.size),
            }
        else:
            direct_summary[key] = {
                "mean": None, "std": None, "min": None, "max": None,
                "valid_samples": 0,
            }
    summary["direct_wavefront_metrics_no_piston_removal"] = direct_summary
    summary["total_test_time_seconds"] = float(total_test_time)
    summary["average_inference_time_per_image_seconds"] = float(
        inference_seconds / max(len(test_rows), 1)
    )
    summary["timing_scope"] = (
        "total_test_time covers the test iteration loop, including data transfer, "
        "model inference, physical reprojection, and metric calculation; average "
        "inference time covers only the model forward pass"
    )
    summary["shape_gauge"] = "prediction and ground truth independently zeroed to pupil-mask mean"
    summary["rms_ratio_definition"] = (
        "per sample: zero-mean pupil RMS residual divided by zero-mean pupil RMS ground truth"
    )
    summary["absolute_piston_recovered"] = False
    summary["training_gt_used"] = False
    summary["test_group_ids"] = [row["group"] for row in test_rows]
    (train_dir / "test_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    shape_viz.sort(key=lambda item: item["rms"])
    chosen_shape = [
        shape_viz[0], shape_viz[len(shape_viz) // 2], shape_viz[-1]
    ]
    save_shape_grid(
        chosen_shape,
        pupil_mask,
        train_dir / "test_shape_examples.png",
        title="Wavefront Reconstruction Examples",
        dpi=300,
    )
    direct_viz.sort(key=lambda item: item["rms"])
    chosen_direct = [
        direct_viz[0], direct_viz[len(direct_viz) // 2], direct_viz[-1]
    ]
    save_shape_grid(
        chosen_direct,
        pupil_mask,
        train_dir / "test_wavefront_examples_no_piston_removal.png",
        title="Wavefront Reconstruction Without Piston Removal",
        dpi=300,
    )
    save_loss_curves(
        history, train_dir / "loss_curves.png", physics_loss_label=physics_loss_label
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"训练结果已保存至：{train_dir.resolve()}", flush=True)
    return summary


def save_loss_curves(history, output_path, physics_loss_label="MSE"):
    """保存训练集与验证集的物理损失和 TV 曲线。"""
    epochs_seen = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    train_phy_key = "train_physics_mse" if "train_physics_mse" in history[0] else "train_phy"
    val_phy_key = "val_physics_mse" if "val_physics_mse" in history[0] else "val_phy"
    if train_phy_key == "train_phy":
        physics_loss_label = "MAE (legacy)"
    axes[0].plot(
        epochs_seen, [row[train_phy_key] for row in history],
        label=f"Training Physics {physics_loss_label}",
    )
    axes[0].plot(
        epochs_seen, [row[val_phy_key] for row in history],
        label=f"Validation Physics {physics_loss_label}",
    )
    axes[0].set_yscale("log")
    axes[0].legend()
    axes[0].set_xlabel("Epoch")
    train_tv = np.asarray([row["train_tv"] for row in history], dtype=np.float64)
    val_tv = np.asarray([row["val_tv"] for row in history], dtype=np.float64)
    axes[1].plot(epochs_seen, train_tv, label="Training TV Loss")
    axes[1].plot(epochs_seen, val_tv, label="Validation TV Loss")
    if np.any(train_tv > 0) or np.any(val_tv > 0):
        axes[1].set_yscale("log")
    else:
        axes[1].set_title("TV Loss (disabled; lambda_tv=0)")
    axes[1].legend()
    axes[1].set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
