"""监督实验的原始波前测试指标、可视化和训练曲线保存。"""

import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import WavefrontOnlyDataset
from experiment_common.losses import zero_mean_pupil
from experiment_common.metrics import direct_wavefront_metrics, shape_metrics
from models import WavefrontUNet
from experiment_common.masks import pupil_mask_numpy
from shape_visualization import save_shape_grid
from .config import FEATURES, WORKERS


def _summary_stats(values):
    valid = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if not valid.size:
        return {
            "mean": None, "median": None, "std": None, "min": None,
            "max": None, "p95": None, "valid_samples": 0,
        }
    return {
        "mean": float(np.mean(valid)),
        "median": float(np.median(valid)),
        "std": float(np.std(valid)),
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
        "p95": float(np.percentile(valid, 95)),
        "valid_samples": int(valid.size),
    }


def evaluate_test_set(
    output_dir,
    best_path,
    groups,
    split,
    mean,
    std,
    history,
    best_val,
    best_epoch,
    experiment_name="S1_supervised_wavefront_reconstruction",
    title="Supervised Wavefront Reconstruction (Raw Piston Preserved)",
    best_validation_metric="val_total",
):
    """计算原始误差与分别去 piston 后的形状误差，并保存双口径测试图。"""
    output_dir = Path(output_dir)
    train_dir = output_dir / "training"
    best_path = Path(best_path)
    group_map = {Path(group).name: Path(group) for group in groups}
    missing = [name for name in split.get("test", []) if name not in group_map]
    if missing:
        raise FileNotFoundError(
            f"测试划分缺少 {len(missing)} 个数据组，例如：{missing[:5]}"
        )
    test_groups = [group_map[name] for name in split["test"]]
    if not test_groups:
        raise RuntimeError("测试集为空。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前测试设备：{device}", flush=True)
    pupil_mask = pupil_mask_numpy()
    pupil_mask_tensor = (
        torch.from_numpy(pupil_mask.astype(np.float32))[None, None].to(device)
    )
    dataset = WavefrontOnlyDataset(test_groups, mean, std)
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=WORKERS,
        pin_memory=device.type == "cuda",
    )

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
    model_settings = checkpoint.get("run_config", {})
    model = WavefrontUNet(
        in_channels=int(model_settings.get("input_channels", 4)),
        init_features=int(model_settings.get("model_features", FEATURES))
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_rows = []
    shape_visualization_samples = []
    raw_visualization_samples = []
    inference_seconds = 0.0
    cuda_events = []
    test_start = time.perf_counter()
    with torch.no_grad():
        for norm, gt, names in loader:
            pin_memory = device.type == "cuda"
            norm = norm.to(device, non_blocking=pin_memory)
            gt = gt.to(device, non_blocking=pin_memory)
            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                pred_tensor = model(norm)
                end_event.record()
                cuda_events.append((start_event, end_event))
            else:
                start_time = time.perf_counter()
                pred_tensor = model(norm)
                inference_seconds += time.perf_counter() - start_time

            pred_raw = pred_tensor[0, 0].detach().cpu().numpy()
            target_raw = gt[0, 0].detach().cpu().numpy()
            raw_metrics = direct_wavefront_metrics(pred_raw, target_raw, pupil_mask)

            # 形状口径下，预测与 GT 分别减去各自的光瞳内均值。
            pred_zero_tensor = zero_mean_pupil(pred_tensor, pupil_mask_tensor)
            target_zero_tensor = zero_mean_pupil(gt, pupil_mask_tensor)
            pred_zero = pred_zero_tensor[0, 0].detach().cpu().numpy()
            target_zero = target_zero_tensor[0, 0].detach().cpu().numpy()
            aligned_metrics = shape_metrics(pred_zero, target_zero, pupil_mask)

            row = {
                "group": names[0],
                "raw_rms_waves": raw_metrics["rms_waves"],
                "raw_pv_error_waves": raw_metrics["pv_error_waves"],
                "raw_mae_waves": raw_metrics["mae_waves"],
                "raw_rms_ratio": raw_metrics["rms_ratio"],
                "shape_rms_waves": aligned_metrics["rms_waves"],
                "shape_pv_error_waves": aligned_metrics["pv_error_waves"],
                "shape_mae_waves": aligned_metrics["mae_waves"],
                "shape_rms_ratio": aligned_metrics["rms_ratio"],
                "removed_mean_pred_waves": float(np.mean(pred_raw[pupil_mask])),
                "removed_mean_gt_waves": float(np.mean(target_raw[pupil_mask])),
            }
            test_rows.append(row)
            shape_visualization_samples.append({
                "group": names[0],
                "pred": pred_zero,
                "gt": target_zero,
                "rms": aligned_metrics["rms_waves"],
            })
            raw_visualization_samples.append({
                "group": names[0],
                "pred": pred_raw,
                "gt": target_raw,
                "rms": raw_metrics["rms_waves"],
            })

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        inference_seconds = sum(
            start.elapsed_time(end) / 1000.0 for start, end in cuda_events
        )
    total_test_time = time.perf_counter() - test_start

    metrics_path = train_dir / "test_wavefront_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(test_rows[0].keys()))
        writer.writeheader()
        writer.writerows(test_rows)

    summary = {
        "experiment": experiment_name,
        "test_samples": len(test_rows),
        "best_epoch": int(best_epoch),
        "best_validation_metric": best_validation_metric,
        "best_validation_value": float(best_val),
        "device": str(device),
        "piston_removal": False,
        "shape_alignment": (
            "for shape metrics and shape visualization, prediction and GT are "
            "independently zeroed to the pupil-mask mean"
        ),
        "training_gt_used": True,
        "metric_definitions": {
            "raw": {
                "rms_waves": "RMS(raw prediction - raw GT) over pupil pixels, with no mean removal",
                "pv_error_waves": "PV of raw prediction - raw GT over pupil pixels",
                "rms_ratio": "raw residual RMS divided by raw GT RMS over pupil pixels",
                "mae_waves": "mean absolute raw residual over pupil pixels",
            },
            "shape_aligned": {
                "rms_waves": "RMS of prediction and GT after independently removing each pupil mean",
                "pv_error_waves": "PV of the residual after independently removing each pupil mean",
                "rms_ratio": "shape-aligned residual RMS divided by zero-mean GT RMS",
                "mae_waves": "mean absolute residual after independently removing each pupil mean",
            },
        },
        "total_test_time_seconds": float(total_test_time),
        "average_inference_time_per_image_seconds": float(
            inference_seconds / max(len(test_rows), 1)
        ),
        "timing_scope": (
            "total test time covers test data loading, transfer, inference and metrics; "
            "average inference time covers only the network forward pass"
        ),
        "test_group_ids": [row["group"] for row in test_rows],
    }
    if best_validation_metric == "val_total":
        # 保留既有 S1 汇总字段，兼容已使用该 JSON 的分析脚本。
        summary["best_val_total"] = float(best_val)
    elif best_validation_metric == "val_mse":
        summary["best_val_mse"] = float(best_val)
    elif best_validation_metric == "val_l1":
        summary["best_val_l1"] = float(best_val)
    metric_names = ("rms_waves", "pv_error_waves", "rms_ratio", "mae_waves")
    raw_summary = {
        key: _summary_stats([row[f"raw_{key}"] for row in test_rows])
        for key in metric_names
    }
    shape_summary = {
        key: _summary_stats([row[f"shape_{key}"] for row in test_rows])
        for key in metric_names
    }
    summary["raw_wavefront_metrics_no_piston_removal"] = raw_summary
    summary["shape_aligned_metrics_zero_mean"] = shape_summary
    # 保留既有顶层字段的原始误差语义，兼容读取旧版 S1/B1 汇总文件的脚本。
    summary.update(raw_summary)
    summary_path = train_dir / "test_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    shape_visualization_samples.sort(key=lambda item: item["rms"])
    selected_shape = [
        shape_visualization_samples[0],
        shape_visualization_samples[len(shape_visualization_samples) // 2],
        shape_visualization_samples[-1],
    ]
    save_shape_grid(
        selected_shape,
        pupil_mask,
        train_dir / "test_shape_examples.png",
        title="Piston-Aligned Wavefront Shape Comparison",
        dpi=300,
    )
    raw_visualization_samples.sort(key=lambda item: item["rms"])
    selected_raw = [
        raw_visualization_samples[0],
        raw_visualization_samples[len(raw_visualization_samples) // 2],
        raw_visualization_samples[-1],
    ]
    save_shape_grid(
        selected_raw,
        pupil_mask,
        train_dir / "test_wavefront_examples_no_piston_removal.png",
        title=title,
        dpi=300,
    )
    save_loss_curves(history, train_dir / "loss_curves.png")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"{experiment_name} 测试结果已保存至：{train_dir.resolve()}", flush=True)
    return summary


def save_loss_curves(history, output_path):
    """绘制当前实验实际记录的训练和验证损失项。"""
    epochs = [row["epoch"] for row in history]
    if not epochs:
        return
    if "train_total" not in history[0]:
        fig, axis = plt.subplots(1, 1, figsize=(8, 5))
        metric = "mse" if "train_mse" in history[0] else "l1"
        metric_label = "MSE" if metric == "mse" else "L1"
        for key, label in (
            (f"train_{metric}", f"Training {metric_label}"),
            (f"val_{metric}", f"Validation {metric_label}"),
        ):
            values = np.maximum(
                np.asarray([row[key] for row in history], dtype=np.float64), 1e-12
            )
            axis.plot(epochs, values, label=label)
        axis.set_title(f"{metric_label}-Only Wavefront Loss")
        axis.set_xlabel("Epoch")
        axis.set_yscale("log")
        axis.legend()
        axis.grid(True, alpha=0.25)
        fig.tight_layout()
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180)
        plt.close(fig)
        return

    if "train_wavefront_mse" in history[0]:
        panels = (
            ("total", "Weighted Total Loss", "train_total", "val_total"),
            ("wavefront_mse", "Wavefront MSE Loss", "train_wavefront_mse", "val_wavefront_mse"),
            ("physics_mse", "Physics Intensity MSE Loss", "train_physics_mse", "val_physics_mse"),
            ("tv", "Total Variation Loss", "train_tv", "val_tv"),
        )
    else:
        # 旧 S1 日志仍含 L1/physics-MAE 字段；test-only 时按旧名称展示。
        panels = (
            ("total", "Weighted Total Loss", "train_total", "val_total"),
            ("l1", "Wavefront L1 Loss", "train_l1", "val_l1"),
            ("phy", "Physics Loss (Legacy MAE)", "train_phy", "val_phy"),
            ("tv", "Total Variation Loss", "train_tv", "val_tv"),
        )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (_key, title, train_key, val_key) in zip(axes.flat, panels):
        train_values = np.maximum(
            np.asarray([row[train_key] for row in history], dtype=np.float64),
            1e-12,
        )
        val_values = np.maximum(
            np.asarray([row[val_key] for row in history], dtype=np.float64),
            1e-12,
        )
        axis.plot(epochs, train_values, label="Training")
        axis.plot(epochs, val_values, label="Validation")
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.set_yscale("log")
        axis.legend()
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
