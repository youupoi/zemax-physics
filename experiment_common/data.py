"""监督与无监督实验共用的数据划分和归一化契约。"""

import json
from collections import Counter
from pathlib import Path

import torch

from config import DATA_ROOT, RANDOM_SEED
from dataset import group_format, group_input_channels, training_input_stats
from .masks import pupil_mask_numpy
from .splits import make_split


def groups_by_name(groups):
    """将数据组路径映射到唯一组名。"""
    return {Path(group).name: Path(group) for group in groups}


def validate_split_manifest(split, groups):
    """验证清单覆盖当前数据组一次且仅一次，再返回清单与组路径映射。"""
    available = groups_by_name(groups)
    for key in ("train", "validation", "test"):
        if not isinstance(split.get(key), list) or not split[key]:
            raise ValueError(f"数据划分中的 {key} 列表为空或格式错误。")
    all_names = [name for key in ("train", "validation", "test") for name in split[key]]
    duplicates = sorted(name for name, count in Counter(all_names).items() if count > 1)
    missing = sorted(set(all_names) - set(available))
    unassigned = sorted(set(available) - set(all_names))
    if duplicates or missing or unassigned:
        raise ValueError(
            "划分清单与当前数据集组名不一致："
            f"重复项={duplicates[:5]}，数据集中不存在={missing[:5]}，"
            f"未分配数据组={unassigned[:5]}。"
        )
    return split, available


def load_split_manifest(source, groups):
    """从目录或 JSON 文件读取并验证可复用的数据划分清单。"""
    source = Path(source)
    path = source / "split_manifest.json" if source.is_dir() else source
    if not path.is_file():
        raise FileNotFoundError(f"找不到待复用的数据划分清单：{path}")
    split = json.loads(path.read_text(encoding="utf-8"))
    split, _available = validate_split_manifest(split, groups)
    return split, path


def ensure_output_dataset_compatible(output_dir, groups, expected_experiment=None):
    """拒绝把既有实验目录复用于另一个数据集，避免覆盖旧结果。"""
    output_dir = Path(output_dir)
    if not groups:
        return
    current_root = Path(groups[0]).resolve().parent
    expected_format = group_format(groups[0])
    expected_channels = group_input_channels(groups[0])
    metadata_paths = (
        output_dir / "training" / "run_config.json",
        output_dir / "forward_audit" / "forward_summary.json",
    )
    for path in metadata_paths:
        if not path.is_file():
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved_root = saved.get("data_root")
        if saved_root is not None:
            if Path(saved_root).resolve() != current_root:
                raise ValueError(
                    f"输出目录 {output_dir} 已包含其他数据集的结果（{saved_root}）；"
                    "请为当前数据集指定新的输出目录。"
                )
        elif current_root.name != Path(DATA_ROOT).name:
            raise ValueError(
                f"输出目录 {output_dir} 中的旧结果未记录数据集路径，不能安全确认其归属；"
                "请为当前数据集指定新的输出目录。"
            )
        saved_format = saved.get("dataset_format", saved.get("data_format"))
        if saved_format is not None and saved_format != expected_format:
            raise ValueError(
                f"输出目录 {output_dir} 的数据格式与当前数据集不同；请指定新的输出目录。"
            )
        saved_channels = saved.get("input_channels", saved.get("channels"))
        if saved_channels is not None and int(saved_channels) != expected_channels:
            raise ValueError(
                f"输出目录 {output_dir} 的输入通道数与当前数据集不同；请指定新的输出目录。"
            )
        saved_experiment = saved.get("experiment")
        if (expected_experiment is not None and saved_experiment is not None
                and saved_experiment != expected_experiment):
            raise ValueError(
                f"输出目录 {output_dir} 已包含 {saved_experiment} 的结果，"
                f"不能用于 {expected_experiment}；请指定独立输出目录。"
            )


def ensure_training_output_state(output_dir, phase, resume, fresh, experiment):
    """防止从头训练时覆盖已有结果，或误将不可续训目录当作新目录。"""
    if phase not in ("train", "all"):
        return
    train_dir = Path(output_dir) / "training"
    checkpoint = train_dir / "last_checkpoint.pth"
    has_training_artifacts = train_dir.is_dir() and any(train_dir.iterdir())

    if resume and not checkpoint.is_file():
        raise FileNotFoundError(
            f"已指定 --resume，但找不到 {experiment} 检查点：{checkpoint}"
        )
    if fresh and has_training_artifacts:
        raise FileExistsError(
            f"{experiment} 输出目录已有训练文件：{train_dir}。"
            "为避免覆盖，请改用新的 --output-dir。"
        )
    if not resume and not fresh and has_training_artifacts and not checkpoint.is_file():
        raise FileExistsError(
            f"{experiment} 输出目录已有训练文件但没有可续训检查点：{train_dir}。"
            "为避免覆盖，请检查该目录或改用新的 --output-dir。"
        )


def load_source_data_contract(source_output_dir, groups):
    """读取既有实验的数据划分和训练集归一化统计量。"""
    source_output_dir = Path(source_output_dir)
    split_path = source_output_dir / "split_manifest.json"
    config_path = source_output_dir / "training" / "run_config.json"
    if split_path.is_file():
        split = json.loads(split_path.read_text(encoding="utf-8"))
    else:
        train, val, test = make_split(groups)
        split = {
            "seed": RANDOM_SEED,
            "train": [Path(path).name for path in train],
            "validation": [Path(path).name for path in val],
            "test": [Path(path).name for path in test],
        }

    split, available = validate_split_manifest(split, groups)

    source_config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file() else {}
    )
    if groups:
        current_root = Path(groups[0]).resolve().parent
        source_root = source_config.get("data_root")
        if source_root is not None:
            if Path(source_root).resolve() != current_root:
                raise ValueError(
                    "来源实验的数据根目录与当前数据集不同；请指定同一数据集对应的来源实验目录。"
                )
        elif current_root.name != Path(DATA_ROOT).name:
            raise ValueError(
                "来源实验没有记录 data_root，无法确认其归一化统计量适用于当前数据集；"
                "请先为该数据集运行 U1 并将其输出目录作为来源。"
            )
        source_format = source_config.get("dataset_format")
        if source_format is not None and source_format != group_format(groups[0]):
            raise ValueError(
                "来源实验与当前数据集格式不同；请使用相同数据集格式对应的来源实验目录。"
            )
        source_channels = source_config.get("input_channels")
        if source_channels is not None and int(source_channels) != group_input_channels(groups[0]):
            raise ValueError(
                "来源实验与当前数据集的输入通道数不同，不能直接复用其数据契约。"
            )
    train_groups = [available[name] for name in split["train"]]
    mean = source_config.get("input_mean_train_only")
    std = source_config.get("input_std_train_only")
    if mean is None or std is None:
        pupil_mask = torch.from_numpy(pupil_mask_numpy()).float()
        mean, std = training_input_stats(train_groups, pupil_mask)
    return split, float(mean), float(std), available


def save_split_manifest(output_dir, split):
    """将当前实验实际使用的数据划分写入其独立输出目录。"""
    path = Path(output_dir) / "split_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8"
    )
