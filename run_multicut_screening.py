"""阶段二固定四方向的刀口值配置筛选入口。"""

import argparse
import json
from pathlib import Path

import torch

from dataset import discover_groups, group_format, load_group_measurements
from experiment_common.data import ensure_training_output_state, load_split_manifest
from run_direction_screening import _seed_everything
from shape_experiment.audit import forward_audit
from shape_experiment.config import CONFIG_EPOCHS, RANDOM_SEED
from shape_experiment.direction_screening_config import LR_SCHEDULER_CONFIG
from shape_experiment.training import evaluate_saved_model, train_unsupervised


CONFIGURATIONS = {
    "left": (0,),
    "left_zero": (0, 1),
    "left_zero_right": (0, 1, 2),
}
DEFAULT_OUTPUT = Path("experiments/U_multicut_screening")
DEFAULT_BASELINE = Path(
    "experiments/U_direction_screening_dataset_fixed_20261207/"
    "four_0_hd_1_hu_2_vl_3_vr/training/test_summary.json"
)


def write_comparison(root, baseline):
    """汇总已完成的测试，RMS Ratio 以百分数显示。"""
    sources = []
    if baseline and baseline.is_file():
        sources.append(("0（历史基准）", baseline))
    for name in CONFIGURATIONS:
        path = root / name / "training" / "test_summary.json"
        if path.is_file():
            sources.append((name, path))
    if not sources:
        return
    lines = [
        "# 阶段二刀口值配置筛选", "",
        "各指标为逐样本去 piston 后的 RMS Ratio，单位为百分数。", "",
        "| 配置 | 均值 | 标准差 | 中位数 | P95 | 最大值 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, path in sources:
        summary = json.loads(path.read_text(encoding="utf-8"))
        ratio = summary["rms_ratio"]
        values = " | ".join(f"{100 * ratio[key]:.2f}" for key in
                            ("mean", "std", "median", "p95", "max"))
        lines.append(f"| {name} | {values} |")
    lines += [
        "", "## 配置与来源", "",
        "`left` 为四方向各取左侧一刀，`left_zero` 各取左侧和零位，"
        "`left_zero_right` 各取左侧、零位和右侧。", "",
        "历史基准来自此前固定零刀口实验。跨数据集比较前应确认同组 GT、"
        "零位阴影图及划分一致。此脚本未自动核验跨数据集数组相等。", "",
    ]
    lines.extend(f"- {name}：`{path}`" for name, path in sources)
    root.mkdir(parents=True, exist_ok=True)
    (root / "刀口值配置对比.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def prepare_audit(root, groups, run_if_missing):
    """所有配置共用完整十二通道的前向审计。"""
    path = root / "forward_audit" / "forward_summary.json"
    if not path.is_file():
        if not run_if_missing:
            raise FileNotFoundError("缺少前向审计，请先运行 --phase forward 或 --phase all。")
        forward_audit(root, groups)
    summary = json.loads(path.read_text(encoding="utf-8"))
    if (not summary.get("audit_pass") or summary.get("samples") != len(groups)
            or summary.get("channels") != 12
            or summary.get("data_format") != "multicut_four_direction"
            or Path(summary["data_root"]).resolve() != groups[0].resolve().parent):
        raise ValueError("已有审计未通过或与当前多刀口数据集不一致，请使用独立输出目录。")
    return path


def check_run(path, groups, name, cuts):
    config = path / "training" / "run_config.json"
    if not config.is_file():
        return
    saved = json.loads(config.read_text(encoding="utf-8"))
    if (saved.get("experiment") != f"U_multicut_{name}"
            or saved.get("selected_cut_indices") != list(cuts)
            or Path(saved["data_root"]).resolve() != groups[0].resolve().parent):
        raise ValueError(f"{path} 中的实验配置或数据集不匹配。")


def main():
    parser = argparse.ArgumentParser(description="阶段二无监督刀口值配置筛选")
    parser.add_argument("--data-root", type=Path, default=Path("./dataset_multicut"))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--phase", choices=("forward", "train", "test", "all"), default="all")
    parser.add_argument("--config", choices=(*CONFIGURATIONS, "all"), default="all")
    parser.add_argument("--reuse-split-from", type=Path, default=None)
    parser.add_argument("--baseline-summary", type=Path, default=DEFAULT_BASELINE,
                        help="历史零刀口测试摘要路径，存在时加入对比表")
    parser.add_argument("--epochs", type=int, default=CONFIG_EPOCHS)
    parser.add_argument("--checkpoint-every-steps", type=int, default=25)
    parser.add_argument("--expected-groups", type=int, default=50000)
    parser.add_argument("--resume", action="store_true", help="从已有检查点继续训练")
    args = parser.parse_args()
    if args.epochs < 1 or args.checkpoint_every_steps < 1 or args.expected_groups < 0:
        parser.error("轮数和检查点间隔必须为正数，预期组数不能为负数。")
    if args.resume and args.phase not in ("train", "all"):
        parser.error("--resume 仅适用于 train 或 all。")
    if args.reuse_split_from and args.phase not in ("train", "all"):
        parser.error("--reuse-split-from 仅适用于 train 或 all。")

    groups = discover_groups(args.data_root)
    if not groups or group_format(groups[0]) != "multicut_four_direction":
        parser.error("需要每组 12 通道的四方向多刀口数据。")
    if args.expected_groups and len(groups) != args.expected_groups:
        parser.error(f"预期 {args.expected_groups} 组，实际 {len(groups)} 组。")
    # 首组提前检查格式，完整审计和加载时继续检查各组的方向及刀口顺序。
    load_group_measurements(groups[0])
    if args.reuse_split_from:
        load_split_manifest(args.reuse_split_from, groups)
    audit = None
    if args.phase != "test":
        audit = prepare_audit(args.output_root, groups, args.phase in ("forward", "all"))
    if args.phase == "forward":
        return
    selected = CONFIGURATIONS if args.config == "all" else {args.config: CONFIGURATIONS[args.config]}
    if args.resume and not any(
        (args.output_root / name / "training" / "last_checkpoint.pth").is_file()
        for name in selected
    ):
        parser.error("所选配置均没有可续训的检查点。")
    for name, cuts in selected.items():
        output = args.output_root / name
        check_run(output, groups, name, cuts)
        if args.phase == "test":
            evaluate_saved_model(output, groups)
            write_comparison(args.output_root, args.baseline_summary)
            continue
        if args.resume and (output / "training" / "test_summary.json").is_file():
            print(f"配置 {name} 已有测试结果，跳过。", flush=True)
            continue
        resume_this = args.resume and (output / "training" / "last_checkpoint.pth").is_file()
        try:
            ensure_training_output_state(output, "train", resume_this, False, name)
            if not args.resume and (output / "training" / "last_checkpoint.pth").exists():
                raise FileExistsError(f"{output} 已有检查点，请使用 --resume 或新的输出目录。")
        except (FileExistsError, FileNotFoundError) as exc:
            parser.error(str(exc))
        print(f"开始 {name}，刀口序号 {cuts}，四方向共 {4 * len(cuts)} 个通道。", flush=True)
        _seed_everything(RANDOM_SEED)
        result = train_unsupervised(
            output, groups, epochs=args.epochs, checkpoint_interval=args.checkpoint_every_steps,
            allow_resume=resume_this, split_source=args.reuse_split_from,
            direction_codes=(0, 1, 2, 3), cut_indices=cuts,
            audit_summary_path=audit, experiment_name=f"U_multicut_{name}",
            lr_scheduler_config=LR_SCHEDULER_CONFIG,
        )
        if isinstance(result, dict) and result.get("interrupted"):
            print("训练已中断，使用相同配置和 --resume 继续。", flush=True)
            return
        write_comparison(args.output_root, args.baseline_summary)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
