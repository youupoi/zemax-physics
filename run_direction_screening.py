"""固定零刀口值下的无监督方向配置筛选实验入口。"""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from config import RANDOM_SEED
from dataset import (
    DIRECTION_NAMES, discover_groups, group_format, load_array,
    load_group_measurements,
)
from experiment_common.data import (
    ensure_training_output_state, load_split_manifest,
)
from shape_experiment.audit import forward_audit
from shape_experiment.config import (
    BATCH_SIZE, CONFIG_EPOCHS, EARLY_STOP_MIN_DELTA, EARLY_STOP_PATIENCE,
    FORWARD_MAE_TOL, LAMBDA_PHY, LEARNING_RATE, NUM_WORKERS,
)
from shape_experiment.direction_screening_config import (
    CONFIG_SELECTIONS, LR_SCHEDULER_CONFIG, configurations_for_selection,
)
from shape_experiment.training import evaluate_saved_model, train_unsupervised


DEFAULT_OUTPUT_ROOT = Path(
    "experiments/U_direction_screening_dataset_fixed_20261207"
)
EXPECTED_DIRECTION_CODES = np.arange(4, dtype=np.int64)


def _seed_everything(seed):
    """每个方向配置使用同一随机种子，保证训练初始化可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    else:
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))


def _validate_fixed_direction_dataset(groups):
    """确认数据是四方向、每方向一张图、刀口值严格为零的数据集。"""
    if not groups:
        raise ValueError("数据组列表为空。")
    if any(group_format(group) != "four_direction" for group in groups):
        raise ValueError(
            "方向筛选实验只接受 inputs.npy、knife_pos.npy、dir_idx.npy、gt.npy 格式。"
        )

    # 用一组完整读取检查图像精度和数组形状；全部组的方向/位置元数据逐组核验。
    load_group_measurements(groups[0], direction_codes=(0, 1, 2, 3))
    for index, group in enumerate(groups, start=1):
        positions = load_array(group, "knife_pos.npy")
        directions = load_array(group, "dir_idx.npy")
        if positions.dtype != np.float64 or positions.shape != (4,):
            raise TypeError(
                f"{group.name}/knife_pos.npy 应为 float64 且形状为 (4,)，"
                f"实际为 dtype={positions.dtype}, shape={positions.shape}。"
            )
        if np.any(positions != 0.0):
            raise ValueError(
                f"{group.name}/knife_pos.npy 含非零刀口值；本阶段要求所有位置严格为 0。"
            )
        if not np.issubdtype(directions.dtype, np.integer):
            raise TypeError(f"{group.name}/dir_idx.npy 必须为整数方向代码。")
        if directions.shape != (4,) or not np.array_equal(
            np.sort(directions.astype(np.int64, copy=False)), EXPECTED_DIRECTION_CODES
        ):
            raise ValueError(
                f"{group.name}/dir_idx.npy 必须恰好包含方向代码 0、1、2、3 各一次；"
                f"当前为 {directions.tolist()}。"
            )
        if index % 10000 == 0:
            print(f"已检查固定零刀口元数据：{index}/{len(groups)} 组。", flush=True)

    print(
        "固定零刀口数据集检查通过；方向映射："
        + ", ".join(f"{code}={DIRECTION_NAMES[code]}" for code in range(4)),
        flush=True,
    )


def _summary_path_from_source(source):
    source = Path(source)
    if source.is_dir():
        return source / "forward_audit" / "forward_summary.json"
    return source


def _validate_audit_summary(summary, groups, summary_path):
    """确认可复用的审计确实对应当前数据集及完整四方向数据。"""
    expected_root = groups[0].resolve().parent
    if not summary.get("audit_pass", False):
        raise ValueError(f"前向审计未通过，不能用于方向筛选：{summary_path}")
    if int(summary.get("samples", -1)) != len(groups):
        raise ValueError("前向审计的组数与当前数据集不一致。")
    if summary.get("data_format") != "four_direction":
        raise ValueError("前向审计不是原四方向数据格式的审计结果。")
    if int(summary.get("channels", -1)) != 4:
        raise ValueError("前向审计没有覆盖四个方向。")
    saved_root = summary.get("data_root")
    if not saved_root or Path(saved_root).resolve() != expected_root:
        raise ValueError("前向审计对应的数据集路径与当前数据集不同。")
    boundary_mae = summary.get("strict_float64_boundary_mae_max")
    piston_delta = summary.get("piston_invariance_max_abs_intensity_delta")
    if boundary_mae is None or float(boundary_mae) > FORWARD_MAE_TOL:
        raise ValueError(
            f"审计最大强度 MAE 未满足当前阈值 {FORWARD_MAE_TOL:g}。"
        )
    if piston_delta is None or float(piston_delta) > FORWARD_MAE_TOL:
        raise ValueError(
            f"审计 piston 不变性误差未满足当前阈值 {FORWARD_MAE_TOL:g}。"
        )


def _prepare_shared_audit(output_root, groups, reuse_from=None, run_if_missing=False):
    """为所有方向配置共用一次完整四方向前向审计。"""
    target = output_root / "forward_audit" / "forward_summary.json"
    if reuse_from is not None:
        source = _summary_path_from_source(reuse_from)
        if not source.is_file():
            raise FileNotFoundError(f"找不到可复用的前向审计摘要：{source}")
        summary = json.loads(source.read_text(encoding="utf-8"))
        _validate_audit_summary(summary, groups, source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        print(f"已复用完整四方向前向审计：{source}", flush=True)
        return target

    if target.is_file():
        summary = json.loads(target.read_text(encoding="utf-8"))
        _validate_audit_summary(summary, groups, target)
        print(f"复用方向筛选目录中的前向审计：{target}", flush=True)
        return target

    if not run_if_missing:
        raise FileNotFoundError(
            f"缺少完整四方向前向审计：{target}。请先运行 --phase forward，"
            "或提供 --reuse-forward-audit-from。"
        )

    forward_audit(output_root, groups)
    summary = json.loads(target.read_text(encoding="utf-8"))
    _validate_audit_summary(summary, groups, target)
    return target


def _validate_existing_run(output_dir, groups, config_name, direction_codes):
    """防止将其他数据集或方向配置的检查点续用到当前实验。"""
    run_config_path = output_dir / "training" / "run_config.json"
    checkpoint_path = output_dir / "training" / "last_checkpoint.pth"
    if not run_config_path.is_file():
        if checkpoint_path.is_file():
            raise ValueError(
                f"{output_dir} 有检查点但没有 run_config.json，无法确认其方向配置；"
                "请使用新的 --output-root。"
            )
        return

    saved = json.loads(run_config_path.read_text(encoding="utf-8"))
    expected_root = groups[0].resolve().parent
    saved_root = saved.get("data_root")
    if not saved_root or Path(saved_root).resolve() != expected_root:
        raise ValueError(f"{output_dir} 已记录其他数据集，不能复用。")
    if saved.get("experiment") != f"U_direction_screening_{config_name}":
        raise ValueError(f"{output_dir} 中已有其他实验类型的结果。")
    if saved.get("selected_direction_codes") != list(direction_codes):
        raise ValueError(
            f"{output_dir} 中保存的方向配置与当前配置 {list(direction_codes)} 不一致。"
        )


def main():
    parser = argparse.ArgumentParser(
        description="使用无监督物理强度 MSE 筛选四个固定零刀口方向的采集配置。"
    )
    parser.add_argument(
        "--phase", choices=("forward", "train", "test", "all"), default="all",
        help="forward 仅审计；train 训练并测试；test 重算测试；all 先审计再训练测试",
    )
    parser.add_argument(
        "--config", choices=CONFIG_SELECTIONS, default="all",
        help="选择四方向、全部两方向组合、全部单方向组合、单个配置或 all",
    )
    parser.add_argument("--data-root", type=Path, default=Path("./dataset_fixed"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--expected-groups", type=int, default=50000,
        help="预期数据组数；设为 0 可跳过数量提示",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--checkpoint-every-steps", type=int, default=25)
    parser.add_argument(
        "--reuse-split-from", type=Path, default=None,
        help="从既有 split_manifest.json 或实验目录复用相同组划分",
    )
    parser.add_argument(
        "--reuse-forward-audit-from", type=Path, default=None,
        help="复用同一 dataset_fixed 的完整四方向审计目录或摘要 JSON",
    )
    parser.add_argument("--resume", action="store_true", help="要求每个所选配置均存在可续训检查点")
    parser.add_argument(
        "--fresh", action="store_true",
        help="删除本次所选方向配置的旧结果并从头训练；保留共享前向审计",
    )
    args = parser.parse_args()

    if args.resume and args.fresh:
        parser.error("--resume 和 --fresh 不能同时使用。")
    if args.phase == "test" and (args.resume or args.fresh):
        parser.error("--resume 和 --fresh 只适用于 train/all 阶段。")
    if args.reuse_split_from is not None and args.phase not in ("train", "all"):
        parser.error("--reuse-split-from 只适用于 train/all 阶段。")
    if args.reuse_forward_audit_from is not None and args.phase not in ("forward", "train", "all"):
        parser.error("--reuse-forward-audit-from 不适用于 test 阶段。")
    if args.expected_groups < 0:
        parser.error("--expected-groups 必须大于或等于 0。")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs 必须大于或等于 1。")
    if args.checkpoint_every_steps < 1:
        parser.error("--checkpoint-every-steps 必须大于或等于 1。")

    groups = discover_groups(args.data_root)
    if not groups:
        raise RuntimeError(f"在 {args.data_root} 下没有找到有效数据组。")
    print(f"发现有效数据组：{len(groups)} 组。", flush=True)
    if args.expected_groups and len(groups) != args.expected_groups:
        print(
            f"警告：预期有 {args.expected_groups} 组数据，实际找到 {len(groups)} 组。",
            flush=True,
        )

    _validate_fixed_direction_dataset(groups)
    selected_configs = configurations_for_selection(args.config)
    print(f"本次方向配置数：{len(selected_configs)}。", flush=True)
    print(
        "训练参数："
        f"epochs={args.epochs or CONFIG_EPOCHS}, patience={EARLY_STOP_PATIENCE}, "
        f"min_delta={EARLY_STOP_MIN_DELTA:g}, lr={LEARNING_RATE:g}, "
        f"lambda_phy={LAMBDA_PHY:g}, batch_size={BATCH_SIZE}, "
        f"num_workers={NUM_WORKERS}, forward_mae_tol={FORWARD_MAE_TOL:g}, "
        f"lr_scheduler=CosineAnnealingLR, "
        f"T_max={args.epochs or CONFIG_EPOCHS}, "
        f"eta_min={LR_SCHEDULER_CONFIG['eta_min']:g}",
        flush=True,
    )

    audit_path = None
    if args.phase in ("forward", "all"):
        audit_path = _prepare_shared_audit(
            args.output_root, groups,
            reuse_from=args.reuse_forward_audit_from,
            run_if_missing=True,
        )
        if args.phase == "forward":
            return
    elif args.phase == "train" and args.reuse_forward_audit_from is not None:
        audit_path = _prepare_shared_audit(
            args.output_root, groups,
            reuse_from=args.reuse_forward_audit_from,
        )
    elif args.phase == "train":
        audit_path = _prepare_shared_audit(args.output_root, groups)

    if args.reuse_split_from is not None:
        load_split_manifest(args.reuse_split_from, groups)

    if args.fresh:
        # 在任何配置开始训练前一次性清除所选配置，避免中途停止后剩余旧检查点
        # 被误当作新余弦退火实验续训；共享前向审计位于根目录，保持不动。
        for config_name in selected_configs:
            output_dir = args.output_root / config_name
            if output_dir.exists():
                if output_dir.parent.resolve() != args.output_root.resolve():
                    raise ValueError(f"拒绝清理输出根目录之外的路径：{output_dir}")
                shutil.rmtree(output_dir)
                print(
                    f"已清除配置 {config_name} 的旧训练、测试和划分结果。",
                    flush=True,
                )

    for config_name, direction_codes in selected_configs.items():
        output_dir = args.output_root / config_name
        experiment_name = f"U_direction_screening_{config_name}"
        print(
            f"\n配置 {config_name}: 方向代码 {list(direction_codes)} "
            f"({', '.join(DIRECTION_NAMES[code] for code in direction_codes)}), "
            f"输入图像数 {len(direction_codes)}。",
            flush=True,
        )
        _validate_existing_run(output_dir, groups, config_name, direction_codes)

        if args.phase in ("train", "all"):
            try:
                ensure_training_output_state(
                    output_dir, "train", args.resume, args.fresh,
                    f"{experiment_name} 无监督实验",
                )
            except (FileNotFoundError, FileExistsError) as exc:
                parser.error(str(exc))
            _seed_everything(RANDOM_SEED)
            result = train_unsupervised(
                output_dir,
                groups,
                epochs=args.epochs,
                checkpoint_interval=args.checkpoint_every_steps,
                allow_resume=not args.fresh,
                split_source=args.reuse_split_from,
                direction_codes=direction_codes,
                audit_summary_path=audit_path,
                experiment_name=experiment_name,
                lr_scheduler_config=LR_SCHEDULER_CONFIG,
            )
            if isinstance(result, dict) and result.get("interrupted"):
                rerun_hint = (
                    "再次运行时请移除 --fresh，程序会从检查点续训。"
                    if args.fresh else "重运行相同命令即可从检查点续训。"
                )
                print(f"配置 {config_name} 中断；{rerun_hint}", flush=True)
                return
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        elif args.phase == "test":
            evaluate_saved_model(output_dir, groups)


if __name__ == "__main__":
    main()
