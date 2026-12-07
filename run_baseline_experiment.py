"""B 波前监督 MSE 基线实验入口。"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch

from baseline_experiment.config import DEFAULT_OUTPUT, DEFAULT_SOURCE_OUTPUT
from baseline_experiment.training import evaluate_saved_model, train_mse_baseline
from config import DATA_ROOT, RANDOM_SEED
from dataset import discover_groups
from experiment_common.data import (
    ensure_output_dataset_compatible,
    ensure_training_output_state,
    load_split_manifest,
)


def main():
    parser = argparse.ArgumentParser(
        description="训练并评估仅使用波前 MSE 损失的 B U-Net 基线。"
    )
    parser.add_argument(
        "--phase", choices=("train", "test", "all"), default="all",
        help="train/all 训练并在结束后测试；test 只评估已保存的最佳模型",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--source-output-dir", type=Path, default=DEFAULT_SOURCE_OUTPUT,
        help="U 实验输出目录，用于复用同一数据集的划分与输入归一化统计量",
    )
    parser.add_argument(
        "--data-root", type=Path, default=DATA_ROOT,
        help="当前实验数据集根目录；支持原四方向与 hd/vl 八通道格式",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--checkpoint-every-steps", type=int, default=25)
    parser.add_argument("--expected-groups", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="要求存在 B1 检查点并续训")
    parser.add_argument("--fresh", action="store_true", help="从头训练；若输出目录已有训练文件则拒绝覆盖")
    args = parser.parse_args()

    if args.resume and args.fresh:
        parser.error("--resume 和 --fresh 不能同时使用。")
    if args.phase == "test" and (args.resume or args.fresh):
        parser.error("--resume 和 --fresh 只适用于 train/all 阶段。")

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    else:
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    groups = discover_groups(args.data_root)
    print(f"发现有效数据组：{len(groups)} 组。", flush=True)
    if args.expected_groups is not None and len(groups) != args.expected_groups:
        print(
            f"警告：预期 {args.expected_groups} 组，实际找到 {len(groups)} 组。",
            flush=True,
        )
    if not groups:
        raise RuntimeError(f"在 {args.data_root} 下没有找到有效的数据组。")
    ensure_output_dataset_compatible(
        args.output_dir, groups,
        expected_experiment=(
            None if args.phase == "test" else "B1_supervised_wavefront_mse_only"
        ),
    )
    source_split = args.source_output_dir / "split_manifest.json"
    if source_split.is_file():
        load_split_manifest(source_split, groups)

    try:
        ensure_training_output_state(
            args.output_dir, args.phase, args.resume, args.fresh,
            "B1 MSE-only 基线实验",
        )
    except (FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))

    if args.phase in ("train", "all"):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        train_mse_baseline(
            output_dir=args.output_dir,
            source_output_dir=args.source_output_dir,
            groups=groups,
            epochs=args.epochs,
            checkpoint_interval=args.checkpoint_every_steps,
            allow_resume=not args.fresh,
        )
    elif args.phase == "test":
        evaluate_saved_model(args.output_dir, groups)


if __name__ == "__main__":
    main()
