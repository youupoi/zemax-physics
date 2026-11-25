"""无监督波前形状实验的命令行主控入口。

训练和验证只优化物理一致性损失与波前总变差；GT 用于训练前的前向模型审计
以及选定模型后的测试评估，不参与网络训练损失。
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch

from shape_experiment.audit import forward_audit
from shape_experiment.config import DATA_ROOT, DEFAULT_OUTPUT, RANDOM_SEED
from dataset import discover_groups
from experiment_common.data import (
    ensure_output_dataset_compatible,
    ensure_training_output_state,
    load_split_manifest,
)
from shape_experiment.training import evaluate_saved_model, train_unsupervised


def main():
    # 前向模型审计与训练可分别运行，便于先核验物理模型再启动训练。
    parser = argparse.ArgumentParser(
        description="审计傅科物理前向模型，并训练、评估仅恢复波前形状的 U-Net。"
    )
    parser.add_argument(
        "--phase", choices=("forward", "train", "test", "all"), default="all",
        help="forward 运行物理审计；train 训练并测试；test 仅用已有最佳权重重算测试；all 依次执行",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--data-root", type=Path, default=DATA_ROOT,
        help="当前实验数据集根目录；支持原四方向与 hd/vl 八通道格式",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--reuse-split-from", type=Path, default=None,
        help="从既有实验目录或 split_manifest.json 复用完全相同的组划分",
    )
    parser.add_argument("--checkpoint-every-steps", type=int, default=25)
    parser.add_argument(
        "--expected-groups", type=int, default=None,
        help="可选的数据组数量检查值；不指定时支持任意数量的数据组",
    )
    parser.add_argument("--resume", action="store_true", help="要求存在检查点并从该检查点继续训练")
    parser.add_argument("--fresh", action="store_true", help="从头开始；若输出目录已有训练文件则拒绝覆盖")
    args = parser.parse_args()

    if args.resume and args.fresh:
        parser.error("--resume 和 --fresh 不能同时使用。")
    if args.phase == "test" and (args.resume or args.fresh):
        parser.error("--resume 和 --fresh 仅适用于 train/all 阶段；test 阶段直接读取最佳模型。")
    if args.reuse_split_from is not None and args.phase not in ("train", "all"):
        parser.error("--reuse-split-from 仅适用于 train/all 阶段。")

    # 固定 Python、NumPy、PyTorch 的随机状态；CUDA 可用时也固定其随机种子。
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)
    else:
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    # 只纳入具备完整必要文件的数据组，并检查其数量是否符合当前预期。
    groups = discover_groups(args.data_root)
    print(f"发现有效数据组：{len(groups)} 组。", flush=True)
    if args.expected_groups is not None and len(groups) != args.expected_groups:
        print(
            f"警告：预期有 {args.expected_groups} 组数据，实际找到 {len(groups)} 组。",
            flush=True,
        )
    if not groups:
        raise RuntimeError(f"在 {args.data_root} 下没有找到有效的数据组。")
    ensure_output_dataset_compatible(
        args.output_dir, groups,
        expected_experiment="U1_unsupervised_wavefront_shape",
    )
    if args.reuse_split_from is not None:
        # 在执行可能耗时的全量前向审计前，先确认清单与当前数据组完全匹配。
        load_split_manifest(args.reuse_split_from, groups)

    # 在训练前检查目录状态，避免从头训练覆盖已保存的实验文件。
    try:
        ensure_training_output_state(
            args.output_dir, args.phase, args.resume, args.fresh,
            "U1 无监督实验",
        )
    except (FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))

    if args.phase in ("forward", "all"):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        forward_audit(args.output_dir, groups)
    if args.phase in ("train", "all"):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        train_unsupervised(
            args.output_dir,
            groups,
            epochs=args.epochs,
            checkpoint_interval=args.checkpoint_every_steps,
            allow_resume=not args.fresh,
            split_source=args.reuse_split_from,
        )
    if args.phase == "test":
        evaluate_saved_model(args.output_dir, groups)


if __name__ == "__main__":
    main()
