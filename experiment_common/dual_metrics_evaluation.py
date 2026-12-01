"""对已训练检查点统一计算原始波前和形状对齐指标。"""

import csv
import json
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import WavefrontOnlyDataset, discover_groups, group_input_channels
from experiment_common.masks import pupil_mask_numpy
from experiment_common.metrics import direct_wavefront_metrics, shape_metrics
from experiment_common.losses import zero_mean_pupil
from models import WavefrontUNet


METRIC_KEYS = (
    "rms_waves",
    "pv_error_waves",
    "mae_waves",
    "rms_ratio",
)

LEGACY_MODEL_DATASET = {
    "U1_unsupervised_shape_pilot_float64_boundary_20261106": "dataset_unfixed",
    "S1_supervised_wavefront_l1_phy_tv_20261113": "dataset_unfixed",
    "B1_supervised_wavefront_l1_only_20261115": "dataset_unfixed",
}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _stats(values):
    valid = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if not valid.size:
        return {
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "p95": None,
            "max": None,
            "valid_samples": 0,
        }
    return {
        "mean": float(np.mean(valid)),
        "median": float(np.median(valid)),
        "std": float(np.std(valid)),
        "min": float(np.min(valid)),
        "p95": float(np.percentile(valid, 95)),
        "max": float(np.max(valid)),
        "valid_samples": int(valid.size),
    }


def _ratio_distribution(values):
    valid = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if not valid.size:
        return {"valid_samples": 0}
    thresholds = {
        "below_5_percent": int(np.count_nonzero(valid < 0.05)),
        "below_10_percent": int(np.count_nonzero(valid < 0.10)),
        "above_25_percent": int(np.count_nonzero(valid > 0.25)),
        "above_100_percent": int(np.count_nonzero(valid > 1.0)),
    }
    return {
        "valid_samples": int(valid.size),
        **{
            key: {
                "count": count,
                "share_percent": float(count / valid.size * 100.0),
            }
            for key, count in thresholds.items()
        },
    }


def _summarize_rows(rows):
    summary = {"test_samples": len(rows), "raw": {}, "shape_aligned": {}}
    for scope, prefix in (("raw", "raw"), ("shape_aligned", "shape")):
        scope_rows = summary[scope]
        for key in METRIC_KEYS:
            metric_key = f"{prefix}_{key}"
            scope_rows[key] = _stats([row[metric_key] for row in rows])
        scope_rows["rms_ratio_distribution"] = _ratio_distribution(
            [row[f"{prefix}_rms_ratio"] for row in rows]
        )
    return summary


def _write_model_outputs(rows, summary, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    csv_path = output_dir / "dual_metrics_per_sample.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "dual_metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _as_optional_float(value):
    if value is None or value == "":
        return None
    return float(value)


def copy_u1_saved_dual_metrics(model_dir, expected_test_groups, output_dir, dataset_group_count):
    """复用 U1 已保存的原始和去 piston 指标，并校验测试组顺序。"""
    model_dir = Path(model_dir)
    train_dir = model_dir / "training"
    metrics_path = train_dir / "test_shape_metrics.csv"
    summary_path = train_dir / "test_summary.json"
    if not metrics_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError(
            f"U1 已保存的双口径测试结果不完整：{metrics_path}、{summary_path}"
        )

    with metrics_path.open("r", newline="", encoding="utf-8-sig") as stream:
        source_rows = list(csv.DictReader(stream))
    source_groups = [row.get("group") for row in source_rows]
    if source_groups != list(expected_test_groups):
        raise ValueError("U1 已保存的测试 CSV 与当前 U1/S1/B1 测试组顺序不一致。")

    required = {
        "rms_waves", "pv_error_waves", "mae_waves", "rms_ratio",
        "direct_rms_error_waves", "direct_pv_error_waves",
        "direct_mae_error_waves", "direct_rms_ratio",
    }
    missing = required.difference(source_rows[0].keys()) if source_rows else required
    if missing:
        raise KeyError(f"U1 测试 CSV 缺少双口径指标列：{sorted(missing)}")

    rows = []
    for source in source_rows:
        rows.append({
            "group": source["group"],
            "raw_rms_waves": _as_optional_float(source["direct_rms_error_waves"]),
            "raw_pv_error_waves": _as_optional_float(source["direct_pv_error_waves"]),
            "raw_mae_waves": _as_optional_float(source["direct_mae_error_waves"]),
            "raw_rms_ratio": _as_optional_float(source["direct_rms_ratio"]),
            "shape_rms_waves": _as_optional_float(source["rms_waves"]),
            "shape_pv_error_waves": _as_optional_float(source["pv_error_waves"]),
            "shape_mae_waves": _as_optional_float(source["mae_waves"]),
            "shape_rms_ratio": _as_optional_float(source["rms_ratio"]),
            "removed_mean_pred_waves": _as_optional_float(
                source.get("removed_mean_pred_waves")
            ),
            "removed_mean_gt_waves": _as_optional_float(
                source.get("removed_mean_gt_waves")
            ),
        })

    saved_summary = _read_json(summary_path)
    if saved_summary.get("test_group_ids") != list(expected_test_groups):
        raise ValueError("U1 test_summary.json 与当前测试组顺序不一致。")
    summary = _summarize_rows(rows)
    summary.update({
        "model": "U1",
        "metric_source": str(metrics_path.resolve()),
        "checkpoint": str((train_dir / "best_model.pth").resolve()),
        "best_epoch": saved_summary.get("best_epoch"),
        "dataset_group_count": int(dataset_group_count),
        "test_group_ids": list(expected_test_groups),
        "device": saved_summary.get("device"),
        "total_test_time_seconds": saved_summary.get("total_test_time_seconds"),
        "average_inference_time_per_sample_seconds": saved_summary.get(
            "average_inference_time_per_image_seconds"
        ),
        "shape_gauge": "复用 U1 原测试结果：预测和 GT 分别减去各自的光瞳内均值",
        "raw_gauge": "复用 U1 原测试结果：直接比较未作整体偏置校正的预测与 GT",
        "rms_ratio_definition": "逐样本残差 RMS / 对应口径下 GT RMS，再对样本汇总",
    })
    _write_model_outputs(rows, summary, output_dir)
    return summary


def _load_model(model_dir, input_channels, device):
    model_dir = Path(model_dir)
    train_dir = model_dir / "training"
    config_path = train_dir / "run_config.json"
    checkpoint_path = train_dir / "best_model.pth"
    split_path = model_dir / "split_manifest.json"
    for path in (config_path, checkpoint_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(f"检查点评估所需文件不存在：{path}")

    run_config = _read_json(config_path)
    if "input_mean_train_only" not in run_config or "input_std_train_only" not in run_config:
        raise KeyError(f"{config_path} 缺少训练集输入归一化统计量。")
    mean = float(run_config["input_mean_train_only"])
    std = float(run_config["input_std_train_only"])
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError(f"{config_path} 中的输入归一化统计量无效。")

    configured_channels = int(run_config.get("input_channels", input_channels))
    if configured_channels != input_channels:
        raise ValueError(
            f"模型配置输入通道数为 {configured_channels}，数据集为 {input_channels}：{model_dir}"
        )
    features = int(run_config.get("model_features", 48))
    model = WavefrontUNet(in_channels=input_channels, init_features=features).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise KeyError(f"{checkpoint_path} 缺少 model_state_dict。")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return {
        "model": model,
        "run_config": run_config,
        "split": _read_json(split_path),
        "checkpoint_path": checkpoint_path,
        "mean": mean,
        "std": std,
        "best_epoch": checkpoint.get("epoch"),
    }


def evaluate_checkpoint_dual_metrics(
    model_name,
    model_dir,
    groups,
    expected_test_groups,
    output_dir,
    device,
    batch_size=1,
    workers=0,
):
    """在指定的既有测试划分上评估一个最佳检查点，保存到新目录。"""
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，为避免覆盖结果而停止：{output_dir}")

    group_map = {Path(group).name: Path(group) for group in groups}
    missing = [name for name in expected_test_groups if name not in group_map]
    if missing:
        raise FileNotFoundError(
            f"{model_name} 测试集缺少 {len(missing)} 组数据，例如：{missing[:5]}。"
        )
    test_groups = [group_map[name] for name in expected_test_groups]
    if not test_groups:
        raise ValueError("测试划分为空。")

    sample_channels = group_input_channels(test_groups[0])
    loaded = _load_model(model_dir, sample_channels, device)
    model = loaded["model"]
    dataset = WavefrontOnlyDataset(test_groups, loaded["mean"], loaded["std"])
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )

    pupil = pupil_mask_numpy()
    mask_tensor = torch.from_numpy(pupil)[None, None].to(device)
    rows = []
    inference_seconds = 0.0
    total_start = time.perf_counter()
    with torch.no_grad():
        for norm, gt_batch, names in loader:
            norm = norm.to(device, non_blocking=device.type == "cuda")
            gt_batch = gt_batch.to(device, non_blocking=device.type == "cuda")
            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                pred_batch = model(norm)
                end_event.record()
                torch.cuda.synchronize(device)
                inference_seconds += start_event.elapsed_time(end_event) / 1000.0
            else:
                start = time.perf_counter()
                pred_batch = model(norm)
                inference_seconds += time.perf_counter() - start

            pred_zero_batch = zero_mean_pupil(pred_batch, mask_tensor)
            gt_zero_batch = zero_mean_pupil(gt_batch, mask_tensor)
            batch_size_actual = pred_batch.shape[0]
            for index in range(batch_size_actual):
                pred = pred_batch[index, 0].detach().cpu().numpy()
                gt = gt_batch[index, 0].detach().cpu().numpy()
                pred_zero = pred_zero_batch[index, 0].detach().cpu().numpy()
                gt_zero = gt_zero_batch[index, 0].detach().cpu().numpy()
                raw_metrics = direct_wavefront_metrics(pred, gt, pupil)
                shape_aligned_metrics = shape_metrics(pred_zero, gt_zero, pupil)
                row = {
                    "group": names[index],
                    "raw_rms_waves": raw_metrics["rms_waves"],
                    "raw_pv_error_waves": raw_metrics["pv_error_waves"],
                    "raw_mae_waves": raw_metrics["mae_waves"],
                    "raw_rms_ratio": raw_metrics["rms_ratio"],
                    "shape_rms_waves": shape_aligned_metrics["rms_waves"],
                    "shape_pv_error_waves": shape_aligned_metrics["pv_error_waves"],
                    "shape_mae_waves": shape_aligned_metrics["mae_waves"],
                    "shape_rms_ratio": shape_aligned_metrics["rms_ratio"],
                    "removed_mean_pred_waves": float(np.mean(pred[pupil].astype(np.float64))),
                    "removed_mean_gt_waves": float(np.mean(gt[pupil].astype(np.float64))),
                }
                rows.append(row)

    if [row["group"] for row in rows] != list(expected_test_groups):
        raise RuntimeError(f"{model_name} 的测试输出顺序与划分清单不一致。")

    total_seconds = time.perf_counter() - total_start
    summary = _summarize_rows(rows)
    summary.update({
        "model": model_name,
        "checkpoint": str(loaded["checkpoint_path"].resolve()),
        "best_epoch": loaded["best_epoch"],
        "dataset_group_count": len(groups),
        "test_group_ids": [row["group"] for row in rows],
        "device": str(device),
        "total_test_time_seconds": float(total_seconds),
        "average_test_time_per_sample_seconds": float(total_seconds / len(rows)),
        "average_inference_time_per_sample_seconds": float(inference_seconds / len(rows)),
        "shape_gauge": "预测和 GT 分别减去各自的光瞳内均值",
        "raw_gauge": "直接比较未作整体偏置校正的预测与 GT",
        "rms_ratio_definition": "逐样本残差 RMS / 对应口径下 GT RMS，再对样本汇总",
    })

    _write_model_outputs(rows, summary, output_dir)
    return summary


def evaluate_dataset_models(
    data_root,
    dataset_name,
    model_dirs,
    output_dir,
    batch_size=1,
    workers=0,
    device_name=None,
):
    """在一个数据集上评估 U1/S1/B1，并写入独立、不可覆盖的输出目录。"""
    required_models = {"U1", "S1", "B1"}
    if set(model_dirs) != required_models:
        raise ValueError(f"model_dirs 必须且只能包含 {sorted(required_models)}。")

    groups = discover_groups(data_root)
    if not groups:
        raise FileNotFoundError(f"数据集目录没有有效数据组：{data_root}")
    actual_dataset_name = Path(data_root).name
    if actual_dataset_name != dataset_name:
        raise ValueError(
            f"指定数据集名为 {dataset_name}，但数据目录名为 {actual_dataset_name}。"
        )
    input_channels = group_input_channels(groups[0])
    if any(group_input_channels(group) != input_channels for group in groups):
        raise ValueError("数据集包含不同输入通道数的数据组。")

    loaded_metadata = {}
    test_groups = None
    for name in ("U1", "S1", "B1"):
        model_dir = Path(model_dirs[name])
        config_path = model_dir / "training" / "run_config.json"
        checkpoint_path = model_dir / "training" / "best_model.pth"
        split_path = model_dir / "split_manifest.json"
        required_paths = [config_path, split_path]
        if name == "U1":
            required_paths.extend([
                model_dir / "training" / "best_model.pth",
                model_dir / "training" / "test_shape_metrics.csv",
                model_dir / "training" / "test_summary.json",
            ])
        else:
            required_paths.append(checkpoint_path)
        for path in required_paths:
            if not path.is_file():
                raise FileNotFoundError(f"检查点评估所需文件不存在：{path}")
        run_config = _read_json(config_path)
        configured_data_root = run_config.get("data_root")
        if configured_data_root:
            configured_root = str(configured_data_root).rstrip("\\/")
            configured_dataset_name = (
                PureWindowsPath(configured_root).name
                if "\\" in configured_root
                else Path(configured_root).name
            )
            if configured_dataset_name != dataset_name:
                raise ValueError(
                    f"{name} 检查点配置的数据集为 {configured_dataset_name}，"
                    f"当前指定数据集为 {dataset_name}。"
                )
        else:
            legacy_dataset_name = LEGACY_MODEL_DATASET.get(model_dir.name)
            if legacy_dataset_name is None:
                raise ValueError(
                    f"{name} 配置中没有 data_root，且输出目录名不属于已知旧实验：{model_dir}。"
                )
            if legacy_dataset_name != dataset_name:
                raise ValueError(
                    f"旧实验目录 {model_dir.name} 对应 {legacy_dataset_name}，"
                    f"不能用于 {dataset_name}。"
                )
        configured_channels = int(run_config.get("input_channels", input_channels))
        if configured_channels != input_channels:
            raise ValueError(
                f"{name} 模型输入通道数 {configured_channels} 与数据集通道数 "
                f"{input_channels} 不符。"
            )
        current_test_groups = _read_json(split_path).get("test", [])
        if not current_test_groups:
            raise ValueError(f"{name} 划分清单中的 test 为空：{model_dir}")
        if test_groups is None:
            test_groups = list(current_test_groups)
        elif list(current_test_groups) != test_groups:
            raise ValueError("U1、S1、B1 的测试组名称或顺序不一致，停止跨模型评估。")
        loaded_metadata[name] = {"checkpoint": str(checkpoint_path.resolve())}

    group_map = {group.name: group for group in groups}
    missing_test_groups = [name for name in test_groups if name not in group_map]
    if missing_test_groups:
        raise FileNotFoundError(
            f"数据集缺少测试组 {len(missing_test_groups)} 个，例如："
            f"{missing_test_groups[:5]}。请使用与这些检查点对应的完整数据集。"
        )

    device = torch.device(
        device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前主机无法使用 CUDA。")

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，为避免覆盖结果而停止：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    summaries = {
        "U1": copy_u1_saved_dual_metrics(
            model_dir=model_dirs["U1"],
            expected_test_groups=test_groups,
            output_dir=output_dir / "U1",
            dataset_group_count=len(groups),
        )
    }
    for name in ("S1", "B1"):
        summaries[name] = evaluate_checkpoint_dual_metrics(
            model_name=name,
            model_dir=model_dirs[name],
            groups=groups,
            expected_test_groups=test_groups,
            output_dir=output_dir / name,
            device=device,
            batch_size=batch_size,
            workers=workers,
        )

    combined = {
        "dataset_name": dataset_name,
        "data_root": str(Path(data_root).resolve()),
        "dataset_groups": len(groups),
        "input_channels": input_channels,
        "test_samples": len(test_groups),
        "test_group_ids": test_groups,
        "device": str(device),
        "models": summaries,
        "checkpoint_metadata": loaded_metadata,
    }
    (output_dir / "all_models_dual_metrics.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return combined
