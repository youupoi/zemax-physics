"""将物理前向模型与生成数据逐组比较，并记录数值审计结果。"""

import csv
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import N
from physics import DifferentiableFoucaultPropagator
from .config import FORWARD_MAE_TOL
from dataset import (
    group_format,
    group_input_channels,
    load_array,
    load_group_ground_truth,
    load_group_measurements,
    validate_group_mask,
)
from experiment_common.losses import masked_l1
from .metrics import _image_metrics


def forward_audit(output_dir, groups):
    # 此审计在训练前使用 GT 检查生成器与传播器是否一致；它不是训练过程。
    out_dir = output_dir / "forward_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not groups:
        raise ValueError("数据组列表为空，无法执行前向模型审计。")
    data_format = group_format(groups[0])
    channels = group_input_channels(groups[0])
    if any(group_format(group) != data_format for group in groups):
        raise ValueError("审计数据中混有不同格式的数据组。")

    propagator = DifferentiableFoucaultPropagator().cpu().eval()
    mask_np = propagator.mask.cpu().numpy().astype(bool)
    mask_t = propagator.mask[None, None].float()
    rows = []
    worst = None
    first = None
    max_piston_delta = 0.0
    gradient_norm = None
    gradient_finite = None
    group_masks_checked = 0
    start = time.perf_counter()

    input_dtypes = set()
    position_dtypes = set()
    # 遍历样本的全部方向/刀口通道，检查数据精度、掩膜及模拟强度误差。
    for group in groups:
        raw, knife_pos, dir_idx = load_group_measurements(group)
        gt = load_group_ground_truth(group).astype(np.float32)
        if validate_group_mask(group, mask_np):
            group_masks_checked += 1
        input_dtypes.add(str(raw.dtype))
        position_dtypes.add(str(knife_pos.dtype))
        if raw.dtype != np.float64:
            input_files = (
                "inputs.npy" if data_format == "four_direction"
                else "inputs_hd.npy 和 inputs_vl.npy"
            )
            raise TypeError(
                f"{group.name} 中的 {input_files} 必须为 float64；请重新生成数据集，"
                "不要将已舍入的 float32 强度数据直接提升为 float64。"
            )
        if knife_pos.dtype != np.float64:
            raise TypeError(
                f"{group / 'knife_pos.npy'} 必须为 float64；请使用原始精度的刀口位置重新生成数据集。"
            )
        expected = (channels, N, N)
        if raw.shape != expected or gt.shape != (N, N):
            raise ValueError(f"数据组 {group.name} 的数组形状不符合预期：inputs={raw.shape}, gt={gt.shape}")
        if knife_pos.shape != (channels,) or dir_idx.shape != (channels,):
            raise ValueError(
                f"数据组 {group.name} 应为每个阴影图提供一个刀口位置和方向编号。"
            )

        phase_t = torch.from_numpy(gt)[None, None]
        raw_t = torch.from_numpy(raw)[None]
        pos_t = torch.from_numpy(knife_pos)[None]
        dir_t = torch.from_numpy(dir_idx)[None]
        with torch.no_grad():
            sim = propagator(phase_t, dir_t, pos_t)[0].cpu().numpy()

        for channel in range(channels):
            metrics = _image_metrics(sim[channel], raw[channel], mask_np)
            row = {
                "group": group.name,
                "channel": channel,
                "direction_code": int(dir_idx[channel]),
                "knife_pos_mm": float(knife_pos[channel]),
                "input_dtype": str(raw.dtype),
                "knife_pos_dtype": str(knife_pos.dtype),
                **metrics,
            }
            rows.append(row)
            if worst is None or metrics["mae_pupil"] > worst["mae"]:
                worst = {
                    "group": group.name, "channel": channel,
                    "mae": metrics["mae_pupil"],
                    "raw": raw[channel].copy(), "sim": sim[channel].copy(),
                }
        if first is None:
            first = {
                "group": group.name, "raw": raw.copy(), "sim": sim.copy(),
                "dirs": dir_idx.copy(),
            }

        # 只在首组验证 piston 不改变强度，并检查非 piston 扰动的相位梯度有限且非零。
        if group == groups[0]:
            for piston_cycles in (0.137, 0.5, 1.0):
                with torch.no_grad():
                    shifted = propagator(
                        phase_t + piston_cycles, dir_t, pos_t
                    )[0].cpu().numpy()
                max_piston_delta = max(
                    max_piston_delta,
                    float(np.max(np.abs(shifted - sim))),
                )

            # 小幅非 piston 波前扰动应能产生有限且非零的反向梯度。
            yy, xx = torch.meshgrid(
                torch.linspace(-1, 1, N), torch.linspace(-1, 1, N), indexing="ij"
            )
            perturb = (1e-3 * (xx ** 2 - yy ** 2) * mask_t[0, 0]).float()
            phase_perturbed = (phase_t + perturb).detach().requires_grad_(True)
            sim_perturbed = propagator(phase_perturbed, dir_t, pos_t)
            loss = masked_l1(sim_perturbed, raw_t, mask_t)
            loss.backward()
            grad = phase_perturbed.grad
            gradient_finite = bool(torch.isfinite(grad).all())
            gradient_norm = float(torch.linalg.vector_norm(grad).item())

    csv_path = out_dir / "forward_per_sample_channel.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "samples": len(groups), "channels": channels,
        "channel_comparisons": len(groups) * channels,
        "data_format": data_format,
        "channel_layout": (
            "channels 0-3: hd (direction 0); channels 4-7: vl (direction 2)"
            if data_format == "bidir_hd_vl"
            else "channels ordered by direction code, then left/zero/right occurrence"
            if data_format == "multicut_four_direction"
            else "channel order and direction codes are read from dir_idx.npy"
        ),
        "group_masks_checked": group_masks_checked,
        "group_masks_match_physics": True,
        "data_root": str(groups[0].resolve().parent),
        "device": "cpu",
        "input_dtypes": sorted(input_dtypes),
        "knife_pos_dtypes": sorted(position_dtypes),
    }
    for key in ("mae_pupil", "rmse_pupil", "max_abs_pupil", "nrmse_pupil_p99_p1", "corr_pupil", "mae_full"):
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        summary[key] = {
            "mean": float(np.nanmean(values)),
            "median": float(np.nanmedian(values)),
            "p95": float(np.nanpercentile(values, 95)),
            "max": float(np.nanmax(values)),
        }
        summary[f"{key}_by_direction"] = {
            str(code): {
                "mean": float(np.nanmean([r[key] for r in rows if r["direction_code"] == code])),
                "max": float(np.nanmax([r[key] for r in rows if r["direction_code"] == code])),
            }
            for code in sorted({r["direction_code"] for r in rows})
        }
    summary["piston_invariance_max_abs_intensity_delta"] = max_piston_delta
    summary["perturbed_phase_gradient_norm"] = gradient_norm
    summary["perturbed_phase_gradient_finite"] = gradient_finite
    summary["elapsed_seconds"] = time.perf_counter() - start
    max_forward_mae = max(row["mae_pupil"] for row in rows)
    summary["strict_float64_boundary_mae_max"] = max_forward_mae
    summary["forward_audit_tolerance_mae"] = FORWARD_MAE_TOL
    summary["audit_pass"] = bool(
        input_dtypes == {"float64"}
        and position_dtypes == {"float64"}
        and max_forward_mae <= FORWARD_MAE_TOL
        and max_piston_delta <= FORWARD_MAE_TOL
        and gradient_finite and gradient_norm is not None and gradient_norm > 0
    )
    (out_dir / "forward_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 保存首组的通道总览和误差最大的单通道，供人工检查审计结果。
    fig, axes = plt.subplots(
        3, channels, figsize=(max(16, 3.2 * channels), 10), squeeze=False
    )
    fig.suptitle(f"Forward Model Audit: {first['group']} (Observed / Simulated / Absolute Difference)")
    for c in range(channels):
        axes[0, c].imshow(first["raw"][c], cmap="gray")
        axes[1, c].imshow(first["sim"][c], cmap="gray")
        axes[2, c].imshow(np.abs(first["sim"][c] - first["raw"][c]), cmap="inferno")
        axes[0, c].set_title(f"Direction {first['dirs'][c]}: Observed")
        axes[1, c].set_title("Simulated")
        axes[2, c].set_title("Absolute Residual")
        for ax in axes[:, c]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "forward_example.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(worst["raw"], cmap="gray"); axes[0].set_title(f"{worst['group']} Ch {worst['channel']}: Observed")
    axes[1].imshow(worst["sim"], cmap="gray"); axes[1].set_title("Simulated")
    im = axes[2].imshow(np.abs(worst["sim"] - worst["raw"]), cmap="inferno"); axes[2].set_title(f"Absolute Residual, MAE={worst['mae']:.3e}")
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    for ax in axes: ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "forward_worst_case.png", dpi=160)
    plt.close(fig)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"前向模型审计结果已保存至：{out_dir.resolve()}")
    return summary
