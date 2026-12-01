"""对 U1、S1、B1 最佳检查点统一重算原始和形状对齐误差。"""

import argparse
import json

from experiment_common.dual_metrics_evaluation import evaluate_dataset_models


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "读取一个数据集和 U1/S1/B1 最佳检查点，在同一测试组上计算未去整体偏置 "
            "误差及分别去光瞳均值后的形状误差。U1 使用已保存双口径指标；S1/B1 重新推理。"
            "结果写入新的输出目录，不覆盖原测试结果。"
        )
    )
    parser.add_argument("--dataset-root", required=True, help="当前数据集目录")
    parser.add_argument(
        "--dataset-name",
        required=True,
        help="数据集目录名，如 dataset_unfixed、dataset_unfixed_bidir 或 dataset_fixed",
    )
    parser.add_argument("--u1-dir", required=True, help="U1 实验输出目录，包含 training/best_model.pth")
    parser.add_argument("--s1-dir", required=True, help="S1 实验输出目录，包含 training/best_model.pth")
    parser.add_argument("--b1-dir", required=True, help="B1 实验输出目录，包含 training/best_model.pth")
    parser.add_argument("--output-dir", required=True, help="新的结果目录，必须尚不存在")
    parser.add_argument("--batch-size", type=int, default=1, help="测试批次大小，默认 1")
    parser.add_argument("--workers", type=int, default=0, help="数据加载进程数，默认 0")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="推理设备，默认自动使用 CUDA（若可用）",
    )
    return parser


def main():
    args = build_parser().parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size 必须至少为 1。")
    if args.workers < 0:
        raise ValueError("--workers 不能小于 0。")

    device_name = None if args.device == "auto" else args.device
    result = evaluate_dataset_models(
        data_root=args.dataset_root,
        dataset_name=args.dataset_name,
        model_dirs={"U1": args.u1_dir, "S1": args.s1_dir, "B1": args.b1_dir},
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        device_name=device_name,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"双口径测试结果已保存至：{args.output_dir}")


if __name__ == "__main__":
    main()
