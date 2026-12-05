"""S1 有监督波前实验主控入口。"""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from dataset import discover_groups, group_format, group_input_channels
from shape_experiment.audit import forward_audit
from supervised_experiment.config import DEFAULT_OUTPUT, DEFAULT_SOURCE_OUTPUT
from supervised_experiment.training import (
    evaluate_saved_model,
    train_supervised,
)
from config import DATA_ROOT, RANDOM_SEED
from experiment_common.data import (
    ensure_output_dataset_compatible,
    ensure_training_output_state,
    load_split_manifest,
)


def _ensure_forward_audit(output_dir, source_output_dir, groups):
    """优先复用同一数据集已通过的 U1 全量前向审计。"""
    output_dir = Path(output_dir)
    source_output_dir = Path(source_output_dir)
    current_root = groups[0].resolve().parent if groups else None

    source_config_path = source_output_dir / "training" / "run_config.json"
    if source_config_path.is_file() and current_root is not None:
        source_config = json.loads(source_config_path.read_text(encoding="utf-8"))
        source_root = source_config.get("data_root")
        if source_root is not None and Path(source_root).resolve() != current_root:
            raise ValueError(
                "S1 的来源实验使用了另一个数据集；请将 --source-output-dir "
                "指向当前数据集对应的 U1 输出目录。"
            )
        if source_root is None and current_root.name != Path(DATA_ROOT).name:
            raise ValueError(
                "来源 U1 结果未记录数据集路径，不能安全复用于当前数据集；"
                "请先为当前数据集运行 U1。"
            )
        if source_config.get("dataset_format") not in (None, group_format(groups[0])):
            raise ValueError(
                "来源 U1 与当前数据集格式不同；请指定当前数据集对应的 U1 输出目录。"
            )
        if (source_config.get("input_channels") is not None
                and int(source_config["input_channels"]) != group_input_channels(groups[0])):
            raise ValueError(
                "来源 U1 与当前数据集输入通道数不同；请指定当前数据集对应的 U1 输出目录。"
            )

    def matches_dataset(summary):
        saved_root = summary.get("data_root")
        if saved_root is not None:
            same_root = Path(saved_root).resolve() == current_root
        else:
            # 兼容旧版 U1 审计：仅允许沿用默认 dataset_unfixed 的旧结果。
            same_root = (
                current_root is not None
                and current_root.name == Path(DATA_ROOT).name
            )
        same_format = summary.get("data_format") in (None, group_format(groups[0]))
        same_channels = int(summary.get("channels", -1)) == group_input_channels(groups[0])
        return same_root and same_format and same_channels

    target = output_dir / "forward_audit" / "forward_summary.json"
    if target.is_file():
        saved = json.loads(target.read_text(encoding="utf-8"))
        if (saved.get("audit_pass")
                and int(saved.get("samples", -1)) == len(groups)
                and matches_dataset(saved)):
            print(f"复用 S1 输出目录中的前向审计：{target}", flush=True)
            return saved

    source = source_output_dir / "forward_audit" / "forward_summary.json"
    if source.is_file():
        summary = json.loads(source.read_text(encoding="utf-8"))
        if (summary.get("audit_pass")
                and int(summary.get("samples", -1)) == len(groups)
                and matches_dataset(summary)):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            print(
                f"复用 U1 的通过审计（{len(groups)} 组）：{source}", flush=True
            )
            return summary

    print("未找到组数匹配且通过的已有审计，开始对当前数据集执行前向审计。", flush=True)
    return forward_audit(output_dir, groups)


def main():
    parser = argparse.ArgumentParser(
        description="训练并评估波前 MSE + 物理强度 MSE + TV 的有监督波前 U-Net。"
    )
    parser.add_argument(
        "--phase", choices=("forward", "train", "test", "all"), default="all",
        help="forward 审计物理模型；train 训练并测试；test 只重算测试；all 先审计再训练并测试",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source-output-dir", type=Path, default=DEFAULT_SOURCE_OUTPUT)
    parser.add_argument(
        "--data-root", type=Path, default=DATA_ROOT,
        help="当前实验数据集根目录；支持原四方向与 hd/vl 八通道格式",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--checkpoint-every-steps", type=int, default=25)
    parser.add_argument("--expected-groups", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="要求存在 S1 检查点并续训")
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
        expected_experiment="S1_supervised_wavefront_reconstruction",
    )
    source_split = args.source_output_dir / "split_manifest.json"
    if source_split.is_file():
        load_split_manifest(source_split, groups)

    try:
        ensure_training_output_state(
            args.output_dir, args.phase, args.resume, args.fresh,
            "S1 有监督实验",
        )
    except (FileNotFoundError, FileExistsError) as exc:
        parser.error(str(exc))

    if args.phase == "forward":
        args.output_dir.mkdir(parents=True, exist_ok=True)
        forward_audit(args.output_dir, groups)
    if args.phase in ("train", "all"):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _ensure_forward_audit(args.output_dir, args.source_output_dir, groups)
        train_supervised(
            output_dir=args.output_dir,
            source_output_dir=args.source_output_dir,
            groups=groups,
            epochs=args.epochs,
            checkpoint_interval=args.checkpoint_every_steps,
            allow_resume=not args.fresh,
        )
    if args.phase == "test":
        evaluate_saved_model(args.output_dir, groups)


if __name__ == "__main__":
    main()
