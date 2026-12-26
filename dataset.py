"""傅科数据集的通用加载器与辅助函数。

支持原四方向格式，以及由 hd/vl 两个方向、各四个刀口位置组成的八通道格式。
刀口位置保留 float64，避免严格边界比较丢失离散采样点的侧别。
"""

import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from config import N


# 原数据和固定刀口数据使用的目录格式。
GROUP_FILES = ("inputs.npy", "gt.npy", "knife_pos.npy", "dir_idx.npy")
# 双方向数据：hd 对应方向代码 0，vl 对应方向代码 2。
BIDIR_GROUP_FILES = (
    "inputs_hd.npy", "inputs_vl.npy", "knife_pos_hd.npy",
    "knife_pos_vl.npy", "gt.npy", "mask.npy",
)

# 四个刀口方向的项目内固定编码；实验入口按代码筛选，不依赖文件通道顺序。
DIRECTION_NAMES = {0: "hd", 1: "hu", 2: "vl", 3: "vr"}


def normalize_direction_codes(direction_codes):
    """校验并标准化方向代码序列；None 表示沿用文件中的全部通道顺序。"""
    if direction_codes is None:
        return None
    codes = tuple(int(code) for code in direction_codes)
    if not codes:
        raise ValueError("方向代码列表不能为空。")
    if len(set(codes)) != len(codes):
        raise ValueError(f"方向代码不能重复：{codes}。")
    invalid = [code for code in codes if code not in DIRECTION_NAMES]
    if invalid:
        raise ValueError(f"方向代码必须属于 0、1、2、3；无效值：{invalid}。")
    return codes


def _select_direction_channels(raw, pos, dirs, direction_codes, group_name):
    """按明确的方向代码顺序选取阴影图、刀口位置和方向元数据。"""
    codes = normalize_direction_codes(direction_codes)
    if codes is None:
        return raw, pos, dirs
    indices = []
    for code in codes:
        matches = np.flatnonzero(dirs == code)
        if matches.size != 1:
            raise ValueError(
                f"{group_name} 中方向代码 {code} 应恰好出现一次，"
                f"实际出现 {matches.size} 次。"
            )
        indices.append(int(matches[0]))
    index = np.asarray(indices, dtype=np.int64)
    return raw[index], pos[index], dirs[index]


def numeric_group_key(path):
    """按编号排序，使 group_2 排在 group_10 前；无法解析编号时按名称排序。"""
    try:
        return (0, int(path.name.split("_")[1]))
    except (IndexError, ValueError):
        return (1, path.name)


def group_format(group):
    """返回组目录的数据格式；不完整目录返回 None。"""
    group = Path(group)
    if all((group / filename).is_file() for filename in GROUP_FILES):
        # 多刀口格式以方向代码的重复次数区分，旧四方向格式保持不变。
        dirs = np.load(group / "dir_idx.npy", allow_pickle=False, mmap_mode="r")
        if dirs.shape == (12,):
            return "multicut_four_direction"
        return "four_direction"
    if all((group / filename).is_file() for filename in BIDIR_GROUP_FILES):
        return "bidir_hd_vl"
    return None


def discover_groups(data_root, required_files=None):
    """稳定排序有效数据组；默认识别原四方向与 hd/vl 双方向格式。"""
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(f"找不到数据集目录：{root}")
    candidates = [
        path for path in root.iterdir()
        if path.is_dir() and path.name.startswith("group_")
    ]
    if required_files is None:
        groups = [path for path in candidates if group_format(path) is not None]
    else:
        groups = [
            path for path in candidates
            if all((path / filename).is_file() for filename in required_files)
        ]
    groups = sorted(groups, key=numeric_group_key)
    formats = {group_format(path) for path in groups}
    if len(formats) > 1:
        raise ValueError(
            f"{root} 中混有多种组格式：{sorted(formats)}；每次实验请使用单一数据集格式。"
        )
    return groups


def load_array(group, filename):
    """读取 NumPy 数组，并拒绝包含 NaN 或无穷大的数据。"""
    path = Path(group) / filename
    array = np.load(path, allow_pickle=False)
    if not np.isfinite(array).all():
        raise ValueError(f"文件中包含 NaN 或无穷大：{path}")
    return array


def group_input_channels(group):
    """返回数据组的阴影图通道数，不读取图像数组。"""
    kind = group_format(group)
    if kind == "four_direction":
        return 4
    if kind == "multicut_four_direction":
        return 12
    if kind == "bidir_hd_vl":
        return 8
    raise FileNotFoundError(f"数据组缺少已支持格式所需的文件：{group}")


def load_group_measurements(group, direction_codes=None, cut_indices=None):
    """读取 (阴影图, 刀口位置, 方向代码)，可按方向代码及指定顺序筛选。"""
    group = Path(group)
    kind = group_format(group)
    if kind in ("four_direction", "multicut_four_direction"):
        raw = load_array(group, "inputs.npy")
        pos = load_array(group, "knife_pos.npy")
        dirs_saved = load_array(group, "dir_idx.npy")
        if not np.issubdtype(dirs_saved.dtype, np.integer):
            raise TypeError(f"{group / 'dir_idx.npy'} 必须保存为整数方向代码。")
        dirs = dirs_saved.astype(np.int64, copy=False)
        channels = 12 if kind == "multicut_four_direction" else 4
        if raw.ndim != 3 or raw.shape[0] != channels:
            raise ValueError(
                f"{group / 'inputs.npy'} 应为 ({channels},{N},{N})，当前为 {raw.shape}。"
            )
        if pos.shape != (channels,) or dirs.shape != (channels,):
            raise ValueError(
                f"{group.name} 的 knife_pos.npy 和 dir_idx.npy 应均为 ({channels},)。"
            )
    elif kind == "bidir_hd_vl":
        hd = load_array(group, "inputs_hd.npy")
        vl = load_array(group, "inputs_vl.npy")
        pos_hd = load_array(group, "knife_pos_hd.npy")
        pos_vl = load_array(group, "knife_pos_vl.npy")
        if hd.dtype != np.float64 or vl.dtype != np.float64:
            raise TypeError(f"{group.name} 的 hd/vl 阴影图必须分别保存为 float64。")
        if pos_hd.dtype != np.float64 or pos_vl.dtype != np.float64:
            raise TypeError(f"{group.name} 的 hd/vl 刀口位置必须分别保存为 float64。")
        if hd.shape != (4, N, N) or vl.shape != (4, N, N):
            raise ValueError(
                f"{group.name} 的 inputs_hd.npy 和 inputs_vl.npy 应各为 "
                f"(4,{N},{N})，当前为 {hd.shape} 和 {vl.shape}。"
            )
        if pos_hd.shape != (4,) or pos_vl.shape != (4,):
            raise ValueError(
                f"{group.name} 的 knife_pos_hd.npy 和 knife_pos_vl.npy 应各为 (4,)。"
            )
        # 保持可复现的通道顺序：先四个 hd，再四个 vl；刀口位置数组顺序不变。
        raw = np.concatenate((hd, vl), axis=0)
        pos = np.concatenate((pos_hd, pos_vl), axis=0)
        dirs = np.asarray([0] * 4 + [2] * 4, dtype=np.int64)
    else:
        raise FileNotFoundError(f"数据组缺少已支持格式所需的文件：{group}")

    if raw.shape[1:] != (N, N):
        raise ValueError(
            f"{group.name} 的阴影图空间尺寸应为 ({N},{N})，当前为 {raw.shape[1:]}。"
        )
    if raw.dtype != np.float64:
        raise TypeError(
            f"{group.name} 的阴影图必须保存为 float64；将旧 float32 提升为 float64 "
            "无法恢复已丢失的刀口边界精度。"
        )
    if pos.dtype != np.float64:
        raise TypeError(
            f"{group.name} 的刀口位置必须为 float64；转换旧 float32 无法恢复原始精度。"
        )
    if np.any((dirs < 0) | (dirs > 3)):
        raise ValueError(f"{group.name} 的方向代码必须为 0、1、2 或 3。")
    if kind == "multicut_four_direction":
        # 每个方向在文件中出现的顺序必须为左侧、零、右侧。
        # 不使用位置的正负号推断左右，避免混淆不同方向的坐标符号。
        codes = normalize_direction_codes(direction_codes) or (0, 1, 2, 3)
        cuts = (0, 1, 2) if cut_indices is None else tuple(cut_indices)
        if not cuts or len(set(cuts)) != len(cuts) or any(c not in (0, 1, 2) for c in cuts):
            raise ValueError(f"刀口序号必须从 0、1、2 中选取且不能重复：{cuts}。")
        indices = []
        for code in range(4):
            matches = np.flatnonzero(dirs == code)
            if len(matches) != 3 or pos[matches[1]] != 0 or np.any(pos[matches[[0, 2]]] == 0):
                raise ValueError(
                    f"{group.name} 方向 {code} 必须出现三次，顺序为左侧、0、右侧，"
                    f"实际位置 {pos[matches].tolist()}。"
                )
            if code in codes:
                indices.extend(int(matches[c]) for c in cuts)
        # 输出顺序固定为方向代码顺序，每个方向内部按所选刀口序号排列。
        index = np.asarray(indices, dtype=np.int64)
        raw, pos, dirs = raw[index], pos[index], dirs[index]
    else:
        if cut_indices is not None:
            raise ValueError(f"{group.name} 不支持多刀口序号筛选。")
        raw, pos, dirs = _select_direction_channels(raw, pos, dirs, direction_codes, group.name)
    return raw, pos, dirs


def load_group_ground_truth(group):
    """读取波前标签并检查其空间尺寸。"""
    gt = load_array(group, "gt.npy")
    if gt.shape != (N, N):
        raise ValueError(f"{Path(group).name} 的 gt.npy 应为 ({N},{N})，当前为 {gt.shape}。")
    return gt


def load_group_mask(group):
    """读取可选的组级光瞳掩膜；原四方向格式可以不保存该文件。"""
    path = Path(group) / "mask.npy"
    if not path.is_file():
        return None
    mask = load_array(group, "mask.npy")
    if mask.shape != (N, N):
        raise ValueError(f"{path} 应为 ({N},{N})，当前为 {mask.shape}。")
    if mask.dtype != np.bool_:
        if not np.isin(mask, (0, 1)).all():
            raise TypeError(f"{path} 必须为布尔掩膜或仅包含 0/1 的数组。")
        mask = mask.astype(bool)
    return mask


def validate_group_mask(group, expected_mask):
    """若组内保存了 mask.npy，则要求其与传播器光瞳掩膜完全一致。"""
    stored = load_group_mask(group)
    if stored is None:
        return False
    expected = np.asarray(expected_mask, dtype=bool)
    if not np.array_equal(stored, expected):
        mismatch = int(np.count_nonzero(stored != expected))
        raise ValueError(
            f"{Path(group).name}/mask.npy 与 physics.py 的光瞳掩膜不一致："
            f"有 {mismatch} 个像素不同。"
        )
    return True


class FoucaultGroupDataset(Dataset):
    """为物理实验读取阴影图、刀口元数据及可选 GT。

    网络输入会按训练集统计量归一化并转为 float32；物理损失使用的阴影图和
    刀口位置保留 float64。GT 仅在显式指定 include_gt=True 时加载。
    """

    def __init__(self, groups, input_mean=0.0, input_std=1.0, include_gt=False,
                 direction_codes=None, cut_indices=None):
        self.groups = [Path(group) for group in groups]
        if not self.groups:
            raise ValueError("数据组列表为空。")
        self.input_mean = float(input_mean)
        self.input_std = float(input_std)
        self.include_gt = bool(include_gt)
        self.direction_codes = normalize_direction_codes(direction_codes)
        self.cut_indices = tuple(cut_indices) if cut_indices is not None else None
        self.input_channels = (
            len(self.direction_codes or (0, 1, 2, 3)) * len(self.cut_indices or (0, 1, 2))
            if group_format(self.groups[0]) == "multicut_four_direction" else
            len(self.direction_codes) if self.direction_codes is not None
            else group_input_channels(self.groups[0])
        )
        if not np.isfinite(self.input_mean):
            raise ValueError("输入均值 input_mean 必须是有限数值。")
        if not np.isfinite(self.input_std) or self.input_std <= 0:
            raise ValueError("输入标准差 input_std 必须是大于零的有限数值。")

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        group = self.groups[index]
        raw, pos, dirs = load_group_measurements(
            group, direction_codes=self.direction_codes, cut_indices=self.cut_indices
        )
        if raw.shape[0] != self.input_channels:
            raise ValueError(f"{group.name} 的通道数与当前数据集其他组不一致。")
        normalized = ((raw - self.input_mean) / self.input_std).astype(np.float32)
        sample = (
            torch.from_numpy(normalized),
            torch.from_numpy(raw),
            torch.from_numpy(pos),
            torch.from_numpy(dirs),
            group.name,
        )
        if self.include_gt:
            gt = load_group_ground_truth(group).astype(np.float32, copy=False)
            sample += (torch.from_numpy(gt)[None],)
        return sample


class WavefrontOnlyDataset(Dataset):
    """只读取归一化阴影图和波前标签，不返回物理传播元数据。"""

    def __init__(self, groups, input_mean=0.0, input_std=1.0,
                 direction_codes=None):
        self.groups = [Path(group) for group in groups]
        if not self.groups:
            raise ValueError("数据组列表为空。")
        self.input_mean = float(input_mean)
        self.input_std = float(input_std)
        self.direction_codes = normalize_direction_codes(direction_codes)
        self.input_channels = (
            len(self.direction_codes) if self.direction_codes is not None
            else group_input_channels(self.groups[0])
        )
        if not np.isfinite(self.input_mean):
            raise ValueError("输入均值 input_mean 必须是有限数值。")
        if not np.isfinite(self.input_std) or self.input_std <= 0:
            raise ValueError("输入标准差 input_std 必须是大于零的有限数值。")

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        group = self.groups[index]
        raw, _pos, _dirs = load_group_measurements(
            group, direction_codes=self.direction_codes
        )
        normalized = ((raw - self.input_mean) / self.input_std).astype(np.float32)
        gt = load_group_ground_truth(group).astype(np.float32, copy=False)
        return torch.from_numpy(normalized), torch.from_numpy(gt[None]), group.name


def training_input_stats(groups, mask, direction_codes=None, cut_indices=None):
    """仅用传入训练组的所有通道，计算光瞳内强度均值和标准差。"""
    total = 0
    sum_x = 0.0
    sum_x2 = 0.0
    mask_np = mask.cpu().numpy().astype(bool)
    for group in groups:
        raw, _pos, _dirs = load_group_measurements(
            group, direction_codes=direction_codes, cut_indices=cut_indices
        )
        values = raw[:, mask_np]
        sum_x += float(values.sum())
        sum_x2 += float(np.square(values).sum())
        total += values.size
    if total == 0:
        raise ValueError("数据组列表或光瞳掩膜为空，无法计算输入统计量。")
    mean = sum_x / total
    variance = max(sum_x2 / total - mean * mean, 1e-12)
    return mean, math.sqrt(variance)


def load_index_batch(dataset, indices):
    """按索引组装一个小批次；仅在数据集显式启用时追加 GT。"""
    items = [dataset[int(index)] for index in indices]
    columns = (0, 1, 2, 3, 5) if dataset.include_gt else (0, 1, 2, 3)
    return tuple(torch.stack([item[column] for item in items]) for column in columns)
