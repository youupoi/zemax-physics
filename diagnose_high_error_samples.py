"""用三个已训练模型定位共性高误差样本，并生成波前与物理前向诊断结果。"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from baseline_experiment.config import DEFAULT_OUTPUT as DEFAULT_B1_DIR
from config import DATA_ROOT, MODEL_FEATURES, N
from dataset import discover_groups, load_array
from experiment_common.metrics import direct_wavefront_metrics, shape_metrics
from experiment_common.masks import pupil_mask_numpy
from models import WavefrontUNet
from physics import DifferentiableFoucaultPropagator
from shape_experiment.config import DEFAULT_OUTPUT as DEFAULT_U1_DIR
from supervised_experiment.config import DEFAULT_OUTPUT as DEFAULT_S1_DIR


DEFAULT_OUTPUT = Path("experiments/high_error_diagnostics_20261116")
MODEL_SPECS = (
    ("U1", DEFAULT_U1_DIR),
    ("S1", DEFAULT_S1_DIR),
    ("B1", DEFAULT_B1_DIR),
)


def _load_model(name, experiment_dir, device):
    """读取某实验验证集选出的最佳 U-Net。"""
    train_dir = Path(experiment_dir) / "training"
    config_path = train_dir / "run_config.json"
    checkpoint_path = train_dir / "best_model.pth"
    for path in (config_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(f"{name} 缺少模型文件：{path}")
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    settings = checkpoint.get("run_config", run_config)
    features = int(settings.get("model_features", MODEL_FEATURES))
    model = WavefrontUNet(init_features=features).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return {
        "name": name,
        "directory": Path(experiment_dir),
        "mean": float(run_config["input_mean_train_only"]),
        "std": float(run_config["input_std_train_only"]),
        "model": model,
        "best_epoch": checkpoint.get("epoch"),
    }


def _load_sample(group, pupil_mask):
    """读取一组数据并验证本诊断脚本依赖的数组格式。"""
    raw = load_array(group, "inputs.npy")
    gt = load_array(group, "gt.npy")
    pos = load_array(group, "knife_pos.npy")
    dirs = load_array(group, "dir_idx.npy").astype(np.int64)
    if raw.dtype != np.float64:
        raise TypeError(f"{group / 'inputs.npy'} 必须保存为 float64。")
    if pos.dtype != np.float64:
        raise TypeError(f"{group / 'knife_pos.npy'} 必须保存为 float64。")
    if raw.shape != (4, N, N):
        raise ValueError(f"{group / 'inputs.npy'} 形状应为 (4,{N},{N})，当前为 {raw.shape}。")
    if gt.shape != (N, N):
        raise ValueError(f"{group / 'gt.npy'} 形状应为 ({N},{N})，当前为 {gt.shape}。")
    if pos.size != 4 or dirs.size != 4:
        raise ValueError(f"{group.name} 必须有 4 个刀口位置和 4 个方向编号。")
    if np.any((dirs < 0) | (dirs > 3)):
        raise ValueError(f"{group.name} 的方向编号必须全部是 0、1、2 或 3。")
    if not pupil_mask.any():
        raise ValueError("光瞳掩膜为空。")
    return raw, gt.astype(np.float32, copy=False), pos.reshape(4), dirs.reshape(4)


def _predict(entry, raw, device):
    normalized = ((raw - entry["mean"]) / entry["std"]).astype(np.float32)
    tensor = torch.from_numpy(normalized[None]).to(device)
    with torch.inference_mode():
        prediction = entry["model"](tensor)[0, 0].detach().cpu().numpy()
    return prediction.astype(np.float64, copy=False)


def _masked_stats(wavefront, pupil_mask):
    values = np.asarray(wavefront, dtype=np.float64)[pupil_mask]
    return {
        "mean": float(np.mean(values)),
        "rms": float(np.sqrt(np.mean(values ** 2))),
        "pv": float(np.max(values) - np.min(values)),
    }


def _gradient_rms_per_pixel(wavefront, pupil_mask):
    """汇总光瞳内水平、竖直相邻差的 RMS，单位为 waves/pixel。"""
    dx = np.asarray(wavefront)[:, 1:] - np.asarray(wavefront)[:, :-1]
    dy = np.asarray(wavefront)[1:, :] - np.asarray(wavefront)[:-1, :]
    mask_x = pupil_mask[:, 1:] & pupil_mask[:, :-1]
    mask_y = pupil_mask[1:, :] & pupil_mask[:-1, :]
    values = np.concatenate((dx[mask_x], dy[mask_y]))
    return float(np.sqrt(np.mean(values ** 2))) if values.size else 0.0


def _channel_mae(simulated, raw, pupil_mask):
    residual = np.abs(simulated - raw)
    return [float(np.mean(channel[pupil_mask])) for channel in residual]


def _forward_metrics(propagator, phase, raw, dirs, pos, pupil_mask, device):
    phase_tensor = torch.from_numpy(
        np.asarray(phase, dtype=np.float32)[None, None]
    ).to(device)
    raw_tensor = torch.from_numpy(raw[None]).to(device=device, dtype=torch.float64)
    dir_tensor = torch.from_numpy(dirs[None]).to(device=device, dtype=torch.long)
    pos_tensor = torch.from_numpy(pos[None]).to(device=device, dtype=torch.float64)
    with torch.inference_mode():
        simulated = propagator(phase_tensor, dir_tensor, pos_tensor)[0].cpu().numpy()
    return _channel_mae(simulated, raw, pupil_mask)


def _write_csv(path, rows, fieldnames=None):
    if not rows and not fieldnames:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames or list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_diagnostic(
    output_path, group_name, raw, gt, pos, dirs, predictions, metrics, pupil_mask
):
    """保存同一组样本在三个模型下的形状、残差和输入对照图。"""
    gt_stats = _masked_stats(gt, pupil_mask)
    gt_zero = np.where(pupil_mask, gt - gt_stats["mean"], np.nan)
    centered = {}
    shape_residuals = {}
    direct_residuals = {}
    for name, pred in predictions.items():
        pred_mean = float(np.mean(pred[pupil_mask]))
        centered[name] = np.where(pupil_mask, pred - pred_mean, np.nan)
        shape_residuals[name] = np.where(
            pupil_mask, centered[name] - gt_zero, np.nan
        )
        direct_residuals[name] = np.where(pupil_mask, pred - gt, np.nan)

    wave_values = [gt_zero[pupil_mask]] + [value[pupil_mask] for value in centered.values()]
    wave_limit = max(float(np.max(np.abs(values))) for values in wave_values)
    wave_limit = max(wave_limit, 1e-8)
    shape_limit = max(
        float(np.max(np.abs(value[pupil_mask]))) for value in shape_residuals.values()
    )
    shape_limit = max(shape_limit, 1e-8)
    input_values = raw[:, pupil_mask]
    intensity_min = float(np.min(input_values))
    intensity_max = float(np.max(input_values))
    if intensity_max - intensity_min < 1e-12:
        intensity_max = intensity_min + 1.0

    cmap_wave = plt.get_cmap("coolwarm").copy()
    cmap_wave.set_bad("white")
    cmap_intensity = plt.get_cmap("gray").copy()
    cmap_intensity.set_bad("white")
    figure, axes = plt.subplots(3, 8, figsize=(24, 10), constrained_layout=True)
    figure.suptitle(
        f"{group_name} | GT RMS={gt_stats['rms']:.4f} waves | "
        f"GT PV={gt_stats['pv']:.4f} waves | adjacent-difference RMS="
        f"{_gradient_rms_per_pixel(gt, pupil_mask):.5f} waves/pixel\n"
        f"Directions={dirs.tolist()} | Knife positions (mm)={np.round(pos, 8).tolist()}",
        fontsize=13,
    )
    model_names = ("U1", "S1", "B1")
    for row_index, name in enumerate(model_names):
        pred = predictions[name]
        row_metrics = metrics[name]
        row_images = (
            (gt_zero, "GT Shape", -wave_limit, wave_limit, cmap_wave),
            (centered[name], "Predicted Shape", -wave_limit, wave_limit, cmap_wave),
            (shape_residuals[name], "Shape Residual", -shape_limit, shape_limit, cmap_wave),
        )
        for col_index, (image, title, vmin, vmax, cmap) in enumerate(row_images):
            axes[row_index, col_index].imshow(
                image, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax
            )
            axes[row_index, col_index].set_title(title if row_index == 0 else "")
            axes[row_index, col_index].axis("off")

        raw_residual = direct_residuals[name]
        direct_limit = max(float(np.max(np.abs(raw_residual[pupil_mask]))), 1e-8)
        axes[row_index, 3].imshow(
            raw_residual, origin="lower", cmap=cmap_wave,
            vmin=-direct_limit, vmax=direct_limit,
        )
        axes[row_index, 3].set_title(
            "Raw Residual\n(row scale)" if row_index == 0 else ""
        )
        axes[row_index, 3].axis("off")
        axes[row_index, 3].text(
            0.02, 0.02,
            f"scale ±{direct_limit:.3g}λ\nmean={row_metrics['piston_error_waves']:.3g}λ",
            color="white", fontsize=8, transform=axes[row_index, 3].transAxes,
            bbox={"facecolor": "black", "alpha": 0.75, "edgecolor": "none"},
        )

        for channel in range(4):
            image = np.where(pupil_mask, raw[channel], np.nan)
            axes[row_index, channel + 4].imshow(
                image, origin="lower", cmap=cmap_intensity,
                vmin=intensity_min, vmax=intensity_max,
            )
            axes[row_index, channel + 4].set_title(
                f"Input {channel}: dir {int(dirs[channel])}, "
                f"pos {pos[channel]:.5g} mm" if row_index == 0 else ""
            )
            axes[row_index, channel + 4].axis("off")

        axes[row_index, 0].set_ylabel(
            f"{name}\nRaw RMS={row_metrics['direct_rms_waves']:.4f}λ\n"
            f"Shape RMS={row_metrics['shape_rms_waves']:.4f}λ",
            fontsize=9,
        )

    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description="对 U1、S1、B1 的共同高误差测试组生成统一诊断报告。"
    )
    parser.add_argument("--data-root", type=Path, default=Path(DATA_ROOT))
    parser.add_argument("--u1-dir", type=Path, default=DEFAULT_U1_DIR)
    parser.add_argument("--s1-dir", type=Path, default=DEFAULT_S1_DIR)
    parser.add_argument("--b1-dir", type=Path, default=DEFAULT_B1_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--min-models", type=int, default=2)
    parser.add_argument("--plot-count", type=int, default=20)
    parser.add_argument("--expected-groups", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--skip-forward", action="store_true",
        help="只比较波前，不计算 GT/预测波前的物理前向误差",
    )
    args = parser.parse_args()
    if args.top_k < 1 or args.min_models < 1 or args.plot_count < 0:
        parser.error("--top-k、--min-models 必须为正数，--plot-count 不能为负数。")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但当前主机没有可用的 CUDA 设备。")
    device = torch.device(
        "cuda" if args.device == "cuda" or
        (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    print(f"诊断设备：{device}", flush=True)

    groups = discover_groups(args.data_root)
    print(f"数据目录中发现 {len(groups)} 组完整数据。", flush=True)
    if args.expected_groups is not None and len(groups) != args.expected_groups:
        print(
            f"警告：预期 {args.expected_groups} 组，当前找到 {len(groups)} 组。",
            flush=True,
        )
    group_map = {group.name: group for group in groups}
    specs = (
        ("U1", args.u1_dir), ("S1", args.s1_dir), ("B1", args.b1_dir)
    )
    reference_split_path = args.u1_dir / "split_manifest.json"
    if not reference_split_path.is_file():
        raise FileNotFoundError(f"缺少 U1 划分文件：{reference_split_path}")
    reference_split = json.loads(reference_split_path.read_text(encoding="utf-8"))
    test_names = list(reference_split.get("test", []))
    if not test_names:
        raise RuntimeError("U1 测试划分为空。")
    missing_groups = [name for name in test_names if name not in group_map]
    if missing_groups:
        raise FileNotFoundError(
            f"当前数据目录缺少 {len(missing_groups)} 个测试组，例如：{missing_groups[:8]}"
        )
    for name, directory in specs[1:]:
        path = directory / "split_manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"缺少 {name} 划分文件：{path}")
        split = json.loads(path.read_text(encoding="utf-8"))
        if set(split.get("test", [])) != set(test_names):
            raise ValueError(f"{name} 与 U1 的测试组名单不同，停止跨实验比较。")

    entries = [_load_model(name, directory, device) for name, directory in specs]
    pupil_mask = pupil_mask_numpy().astype(bool)
    records = []
    print("正在对三个最佳模型使用相同测试组计算统一的形状/原始指标。", flush=True)
    for index, group_name in enumerate(test_names, start=1):
        group = group_map[group_name]
        raw, gt, _pos, _dirs = _load_sample(group, pupil_mask)
        gt_stats = _masked_stats(gt, pupil_mask)
        gt_zero = gt - gt_stats["mean"]
        record = {
            "group": group_name,
            "gt_pupil_mean_waves": gt_stats["mean"],
            "gt_pupil_rms_waves": gt_stats["rms"],
            "gt_pupil_pv_waves": gt_stats["pv"],
            "gt_neighbor_difference_rms_waves_per_pixel": _gradient_rms_per_pixel(
                gt, pupil_mask
            ),
        }
        for channel in range(4):
            channel_values = raw[channel, pupil_mask]
            record[f"input_ch{channel}_mean"] = float(np.mean(channel_values))
            record[f"input_ch{channel}_std"] = float(np.std(channel_values))
            record[f"input_ch{channel}_min"] = float(np.min(channel_values))
            record[f"input_ch{channel}_max"] = float(np.max(channel_values))
        for entry in entries:
            prediction = _predict(entry, raw, device)
            pred_stats = _masked_stats(prediction, pupil_mask)
            pred_zero = prediction - pred_stats["mean"]
            direct = direct_wavefront_metrics(prediction, gt, pupil_mask)
            shape = shape_metrics(pred_zero, gt_zero, pupil_mask)
            prefix = entry["name"].lower()
            record[f"{prefix}_pupil_mean_waves"] = pred_stats["mean"]
            record[f"{prefix}_piston_error_waves"] = float(
                pred_stats["mean"] - gt_stats["mean"]
            )
            for key, value in direct.items():
                record[f"{prefix}_direct_{key}"] = value
            for key, value in shape.items():
                record[f"{prefix}_shape_{key}"] = value
        records.append(record)
        if index % 250 == 0 or index == len(test_names):
            print(f"已处理测试组 {index}/{len(test_names)}。", flush=True)

    rankings = {}
    for entry in entries:
        key = f"{entry['name'].lower()}_shape_rms_waves"
        ordered = sorted(records, key=lambda row: row[key], reverse=True)
        rankings[entry["name"]] = {
            row["group"]: rank for rank, row in enumerate(ordered, start=1)
        }
    for row in records:
        ranks = [rankings[entry["name"]][row["group"]] for entry in entries]
        row["top_k_model_count"] = sum(rank <= args.top_k for rank in ranks)
        row["mean_shape_error_rank"] = float(np.mean(ranks))
        for entry, rank in zip(entries, ranks):
            row[f"{entry['name'].lower()}_shape_rms_rank"] = rank

    common_candidates = [
        row for row in records if row["top_k_model_count"] >= args.min_models
    ]
    common_candidates.sort(
        key=lambda row: (
            -row["top_k_model_count"],
            row["mean_shape_error_rank"],
            -float(np.mean([
                row[f"{entry['name'].lower()}_shape_rms_waves"] for entry in entries
            ])),
        )
    )
    if common_candidates:
        selected_for_plots = common_candidates[:args.plot_count]
        selection_mode = "common_top_k"
    else:
        selected_for_plots = sorted(
            records,
            key=lambda row: row["mean_shape_error_rank"],
        )[:args.plot_count]
        selection_mode = "worst_mean_rank_fallback"
        print("没有样本满足共同 Top-K 条件，改为选取平均排名最差样本。", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "all_test_metrics.csv", records)
    metric_fields = list(records[0].keys()) if records else []
    _write_csv(
        args.output_dir / "common_high_error_candidates.csv",
        common_candidates,
        fieldnames=metric_fields,
    )
    selected_records = [dict(row, selection_mode=selection_mode) for row in selected_for_plots]
    _write_csv(
        args.output_dir / "selected_diagnostic_samples.csv",
        selected_records,
        fieldnames=metric_fields + ["selection_mode"],
    )
    plot_records = selected_for_plots
    plot_names = {row["group"] for row in plot_records}
    plot_groups = [group_map[name] for name in test_names if name in plot_names]

    propagator = None
    if not args.skip_forward and plot_groups:
        propagator = DifferentiableFoucaultPropagator().to(device).eval()
    forward_rows = []
    plot_dir = args.output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for group in plot_groups:
        raw, gt, pos, dirs = _load_sample(group, pupil_mask)
        predictions = {
            entry["name"]: _predict(entry, raw, device) for entry in entries
        }
        row_metrics = {}
        gt_stats = _masked_stats(gt, pupil_mask)
        gt_zero = gt - gt_stats["mean"]
        for entry in entries:
            name = entry["name"]
            pred = predictions[name]
            pred_stats = _masked_stats(pred, pupil_mask)
            direct = direct_wavefront_metrics(pred, gt, pupil_mask)
            shape = shape_metrics(
                pred - pred_stats["mean"], gt_zero, pupil_mask
            )
            row_metrics[name] = {
                "piston_error_waves": pred_stats["mean"] - gt_stats["mean"],
                "direct_rms_waves": direct["rms_waves"],
                "shape_rms_waves": shape["rms_waves"],
            }

        if propagator is not None:
            result = {"group": group.name}
            gt_channel_mae = _forward_metrics(
                propagator, gt, raw, dirs, pos, pupil_mask, device
            )
            for channel, value in enumerate(gt_channel_mae):
                result[f"gt_forward_mae_ch{channel}"] = value
            for entry in entries:
                channel_mae = _forward_metrics(
                    propagator, predictions[entry["name"]], raw,
                    dirs, pos, pupil_mask, device,
                )
                prefix = entry["name"].lower()
                for channel, value in enumerate(channel_mae):
                    result[f"{prefix}_forward_mae_ch{channel}"] = value
                result[f"{prefix}_forward_mae_mean"] = float(np.mean(channel_mae))
            result["gt_forward_mae_mean"] = float(np.mean(gt_channel_mae))
            forward_rows.append(result)

        _plot_diagnostic(
            plot_dir / f"{group.name}_comparison.png",
            group.name, raw, gt, pos, dirs, predictions, row_metrics, pupil_mask,
        )
        print(f"已生成诊断图：{group.name}", flush=True)

    if forward_rows:
        _write_csv(args.output_dir / "forward_consistency.csv", forward_rows)

    summary = {
        "data_root": str(args.data_root),
        "test_samples": len(test_names),
        "top_k_per_model": args.top_k,
        "minimum_models_for_common_candidate": args.min_models,
        "common_candidate_count": len(common_candidates),
        "selection_mode": selection_mode,
        "plots_written": len(plot_groups),
        "forward_consistency_computed": propagator is not None,
        "models": {
            entry["name"]: {
                "directory": str(entry["directory"]),
                "best_epoch": entry["best_epoch"],
                "input_mean_train_only": entry["mean"],
                "input_std_train_only": entry["std"],
            }
            for entry in entries
        },
        "candidate_groups": [row["group"] for row in common_candidates],
        "selected_diagnostic_groups": [row["group"] for row in selected_for_plots],
        "plot_groups": [group.name for group in plot_groups],
        "interpretation": (
            "Ranks use pupil-mean-zeroed shape RMS for all three models; raw direct metrics "
            "are also included to show piston error."
        ),
    }
    (args.output_dir / "diagnostic_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"诊断结果目录：{args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
