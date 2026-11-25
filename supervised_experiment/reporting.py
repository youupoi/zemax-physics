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
from experiment_common.metrics import direct_wavefront_metrics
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
    """在未去 piston 的预测与 GT 上直接计算四项测试指标。"""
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
    visualization_samples = []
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

            pred = pred_tensor[0, 0].detach().cpu().numpy()
            target = gt[0, 0].detach().cpu().numpy()
            metrics = direct_wavefront_metrics(pred, target, pupil_mask)
            row = {"group": names[0], **metrics}
            test_rows.append(row)
            visualization_samples.append({
                "group": names[0],
                "pred": pred,
                "gt": target,
                "rms": metrics["rms_waves"],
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
        "training_gt_used": True,
        "metric_definitions": {
            "rms_waves": "RMS(prediction - GT) over pupil pixels, with no mean removal",
            "pv_error_waves": "max(prediction - GT) - min(prediction - GT) over pupil pixels",
            "rms_ratio": "raw residual RMS divided by raw GT RMS over pupil pixels",
            "mae_waves": "mean absolute raw residual over pupil pixels",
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
    elif best_validation_metric == "val_l1":
        summary["best_val_l1"] = float(best_val)
    for key in ("rms_waves", "pv_error_waves", "rms_ratio", "mae_waves"):
        summary[key] = _summary_stats([row[key] for row in test_rows])
    summary_path = train_dir / "test_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    visualization_samples.sort(key=lambda item: item["rms"])
    selected = [
        visualization_samples[0],
        visualization_samples[len(visualization_samples) // 2],
        visualization_samples[-1],
    ]
    save_shape_grid(
        selected,
        pupil_mask,
        train_dir / "test_wavefront_examples_no_piston_removal.png",
        title=title,
        dpi=300,
        remove_residual_mean_for_display=False,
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
        for key, label in (("train_l1", "Training L1"), ("val_l1", "Validation L1")):
            values = np.maximum(
                np.asarray([row[key] for row in history], dtype=np.float64), 1e-12
            )
            axis.plot(epochs, values, label=label)
        axis.set_title("L1-Only Wavefront Loss")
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

    panels = (
        ("total", "Weighted Total Loss"),
        ("l1", "Wavefront L1 Loss"),
        ("phy", "Physics Loss"),
        ("tv", "Total Variation Loss"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (key, title) in zip(axes.flat, panels):
        train_values = np.maximum(
            np.asarray([row[f"train_{key}"] for row in history], dtype=np.float64),
            1e-12,
        )
        val_values = np.maximum(
            np.asarray([row[f"val_{key}"] for row in history], dtype=np.float64),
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
