"""无监督波前形状实验的命令行主控入口。

训练和无监督检查点选择优化物理强度 MSE，并可选加入波前总变差
（--lambda-tv 0 时为 U2）；GT 不参与训练损失或检查点选择，最终在测试阶段计算波前指标。
"""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from shape_experiment.audit import forward_audit
from shape_experiment.config import DATA_ROOT, DEFAULT_OUTPUT, LAMBDA_TV, RANDOM_SEED
from dataset import discover_groups, group_format, group_input_channels
from experiment_common.data import (
    ensure_output_dataset_compatible,
    ensure_training_output_state,
    load_split_manifest,
)
from shape_experiment.training import evaluate_saved_model, train_unsupervised


def _reuse_forward_audit(source_dir, output_dir, groups):
    """复用同一数据集 U1 已通过的前向审计摘要，避免 U2 重跑全量审计。"""
    source_summary = Path(source_dir) / "forward_audit" / "forward_summary.json"
    if not source_summary.is_file():
        raise FileNotFoundError(f"找不到可复用的前向审计摘要：{source_summary}")
    summary = json.loads(source_summary.read_text(encoding="utf-8"))
    expected_root = groups[0].resolve().parent
    expected_format = group_format(groups[0])
    expected_channels = group_input_channels(groups[0])
    if not summary.get("audit_pass", False):
        raise ValueError("来源实验的前向审计未通过，不能复用于 U2。")
    if int(summary.get("samples", -1)) != len(groups):
        raise ValueError("来源前向审计的样本组数与当前数据集不一致。")
    saved_root = summary.get("data_root")
    if not saved_root or Path(saved_root).resolve() != expected_root:
        raise ValueError("来源前向审计对应的数据集路径与当前数据集不同。")
    if summary.get("data_format") != expected_format:
        raise ValueError("来源前向审计的数据格式与当前数据集不同。")
    if int(summary.get("channels", -1)) != expected_channels:
        raise ValueError("来源前向审计的输入通道数与当前数据集不同。")

    target_summary = Path(output_dir) / "forward_audit" / "forward_summary.json"
    target_summary.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_summary, target_summary)
    print(f"已复用同数据集的前向审计摘要：{source_summary}", flush=True)


def main():
    # 前向模型审计与训练可分别运行，便于先核验物理模型再启动训练。
    parser = argparse.ArgumentParser(
        description="审计傅科物理前向模型，并训练、评估物理 MSE（可选 TV）的 U-Net。"
    )
    parser.add_argument(
        "--phase", choices=("forward", "train", "test", "all"), default="all",
        help="forward 运行物理审计；train 训练并测试；test 重算测试；all 依次执行",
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
    parser.add_argument(
        "--reuse-forward-audit-from", type=Path, default=None,
        help="复用同一数据集既有的前向审计摘要，避免重复全量审计",
    )
    parser.add_argument(
        "--lambda-tv", type=float, default=LAMBDA_TV,
        help=f"TV 损失权重；设为 0 即运行 U2（纯物理 MSE），默认 {LAMBDA_TV}",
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
    if args.reuse_forward_audit_from is not None and args.phase not in ("train", "all"):
        parser.error("--reuse-forward-audit-from 仅适用于 train/all 阶段。")
    if args.lambda_tv < 0:
        parser.error("--lambda-tv 不能小于零。")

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
    experiment_name = (
        "U2_unsupervised_physics_only"
        if args.lambda_tv == 0.0 else "U1_unsupervised_wavefront_shape"
    )
    ensure_output_dataset_compatible(
        args.output_dir, groups,
        expected_experiment=None if args.phase == "test" else experiment_name,
    )
    if args.reuse_split_from is not None:
        # 在执行可能耗时的全量前向审计前，先确认清单与当前数据组完全匹配。
        load_split_manifest(args.reuse_split_from, groups)

    # 在训练前检查目录状态，避免从头训练覆盖已保存的实验文件。
    try:
        ensure_training_output_state(
            args.output_dir, args.phase, args.resume, args.fresh,
            f"{experiment_name} 无监督实验",
        )
    except (FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))

    if args.phase in ("forward", "all"):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if args.reuse_forward_audit_from is not None:
            _reuse_forward_audit(
                args.reuse_forward_audit_from, args.output_dir, groups
            )
        else:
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
            lambda_tv=args.lambda_tv,
        )
    if args.phase == "test":
        evaluate_saved_model(args.output_dir, groups)


if __name__ == "__main__":
    main()
