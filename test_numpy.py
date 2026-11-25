import argparse
from pathlib import Path

import numpy as np
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from config import DATA_ROOT, D, N, R, WAVELENGTH


# 相对路径以本脚本所在项目目录为基准解析，避免受启动命令当前目录影响。
_configured_data_root = Path(DATA_ROOT)
DEFAULT_DATA_ROOT = (
    _configured_data_root
    if _configured_data_root.is_absolute()
    else Path(__file__).resolve().parent / _configured_data_root
)

# 使用 NumPy 默认 float64 生成物理坐标，与 physics.py 的刀口边界比较精度约定一致。
def make_grids():
    x = np.linspace(-D / 2, D / 2, N)
    y = np.linspace(D / 2, -D / 2, N)
    xp_grid, yp_grid = np.meshgrid(x, y, indexing="xy")
    pupil_mask = np.sqrt(xp_grid**2 + yp_grid**2) <= D / 2

    dx = D / N
    dy = D / N
    freq_x = (np.arange(N) - N // 2) / (N * dx)
    freq_y = (np.arange(N) - N // 2) / (N * dy)
    xknife, yknife = np.meshgrid(
        freq_x * WAVELENGTH * R,
        -freq_y * WAVELENGTH * R,
    )
    return pupil_mask, xknife, yknife


def make_knife_mask(dir_idx, knife_pos, xknife, yknife):
    """按数据生成器的严格不等号，为单个方向生成刀口透光掩膜。"""
    if dir_idx == 0:  # hori_down
        return yknife < knife_pos
    if dir_idx == 1:  # hori_up
        return yknife > knife_pos
    if dir_idx == 2:  # vert_left
        return xknife < knife_pos
    if dir_idx == 3:  # vert_right
        return xknife > knife_pos
    raise ValueError(f"方向编号 dir_idx 必须为 0、1、2 或 3；当前为 {dir_idx}。")


def numpy_forward(phase, knife_mask, pupil_mask):
    """使用给定刀口掩膜执行 NumPy 前向传播，作为独立数值核对。"""
    U1 = pupil_mask * np.exp(1j * 2 * np.pi * phase)
    U1_shifted = ifftshift(U1)
    U2 = fftshift(fft2(U1_shifted) / np.sqrt(N * N))

    U2_masked = U2 * knife_mask
    U2_masked_shifted = ifftshift(U2_masked)
    U3 = fftshift(ifft2(U2_masked_shifted) * np.sqrt(N * N))

    intensity = np.abs(U3) ** 2
    return intensity * pupil_mask


def resolve_group(data_root, group_arg):
    """接受组号（如 14）或目录名（如 group_14），并检查必要文件。"""
    candidate = Path(group_arg)
    if candidate.is_absolute():
        group_dir = candidate
    elif candidate.name.startswith("group_"):
        group_dir = data_root / candidate.name
    else:
        group_dir = data_root / f"group_{candidate.name}"

    if not group_dir.is_dir():
        raise FileNotFoundError(f"找不到数据组目录：{group_dir}")
    required = ("gt.npy", "inputs.npy", "knife_pos.npy", "dir_idx.npy")
    missing = [name for name in required if not (group_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"数据组目录 {group_dir} 缺少文件：{', '.join(missing)}")
    return group_dir


def report_channel(channel, gt, raw_inputs, knife_pos, dir_idx, pupil_mask, xknife, yknife):
    # 对比当前 float64 边界规则与旧 float32 规则产生的掩膜及前向误差。
    # 将旧 float32 元数据提升为 float64 只能保留已舍入的数值，无法恢复保存前的原始刀口位置。
    stored_pos = knife_pos[channel]
    pos64 = np.float64(stored_pos)
    mask_numpy64 = make_knife_mask(
        int(dir_idx[channel]), pos64, xknife, yknife
    )

    # 当前实现使用 float64 刀口值和 float64 坐标执行严格边界比较。
    mask_physics64 = make_knife_mask(
        int(dir_idx[channel]), pos64, xknife, yknife
    )

    # 保留 float32 对照项，用来诊断旧数据的精度边界问题。
    mask_legacy32 = make_knife_mask(
        int(dir_idx[channel]),
        np.float32(stored_pos),
        xknife.astype(np.float32),
        yknife.astype(np.float32),
    )

    sim_numpy64 = numpy_forward(gt, mask_numpy64, pupil_mask)
    sim_physics64_mask = numpy_forward(gt, mask_physics64, pupil_mask)
    sim_legacy32_mask = numpy_forward(gt, mask_legacy32, pupil_mask)
    target = raw_inputs[channel]

    mae64 = np.mean(np.abs(target - sim_numpy64))
    mae_physics64 = np.mean(np.abs(target - sim_physics64_mask))
    mae_legacy32 = np.mean(np.abs(target - sim_legacy32_mask))
    differing_pixels = int(np.count_nonzero(mask_numpy64 != mask_physics64))
    legacy_differing_pixels = int(np.count_nonzero(mask_numpy64 != mask_legacy32))

    # 检查存储值相邻的 float32 数值是否会改变边界侧；这只能诊断，不能还原原值。
    stored_pos32 = np.float32(stored_pos)
    neighbor_results = []
    for label, toward in (
        ("lower", np.float32(-np.inf)),
        ("upper", np.float32(np.inf)),
    ):
        candidate_pos = np.nextafter(stored_pos32, toward)
        candidate_mask = make_knife_mask(
            int(dir_idx[channel]), np.float64(candidate_pos), xknife, yknife
        )
        candidate_sim = numpy_forward(gt, candidate_mask, pupil_mask)
        candidate_mae = float(np.mean(np.abs(target - candidate_sim)))
        neighbor_results.append((candidate_mae, label, float(candidate_pos)))
    best_neighbor = min(neighbor_results)

    print(
        f"通道 {channel} | dir_idx={int(dir_idx[channel])} | "
        f"knife_pos={float(stored_pos):.10g} mm "
        f"(存储 dtype={knife_pos.dtype})"
    )
    print(f"  当前 physics.py float64 掩膜与 NumPy 不同像素数: {differing_pixels}")
    print(f"  NumPy float64 坐标掩膜前向 MAE: {mae64:.9g}")
    print(f"  当前 physics.py float64 掩膜前向 MAE: {mae_physics64:.9g}")
    print(f"  旧 float32 掩膜与 NumPy 不同像素数: {legacy_differing_pixels}")
    print(f"  旧 float32 掩膜前向 MAE: {mae_legacy32:.9g}")
    print(
        "  NumPy float64 坐标 + 相邻 float32 刀口值中的最佳 MAE: "
        f"{best_neighbor[0]:.9g} ({best_neighbor[1]}, "
        f"knife_pos={best_neighbor[2]:.10g} mm)"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "用 NumPy 检查指定数据组和通道的前向结果，并对比当前 float64 "
            "边界掩膜与旧 float32 边界掩膜。"
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"数据集根目录（默认：{DEFAULT_DATA_ROOT}）",
    )
    parser.add_argument(
        "--group",
        default="14",
        help="样本组编号（例如 14）或目录名（例如 group_14）；默认 14。",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=3,
        help="从 0 开始的通道编号 0～3；默认 3。与 --all-channels 互斥。",
    )
    parser.add_argument(
        "--all-channels",
        action="store_true",
        help="检查该组的全部通道。",
    )
    return parser.parse_args()


def main():
    # 支持检查任意数据组的单个通道或全部通道，方便定位边界差异。
    args = parse_args()
    data_root = args.data_root.resolve()
    group_dir = resolve_group(data_root, args.group)

    gt = np.load(group_dir / "gt.npy").astype(np.float64)
    raw_inputs = np.load(group_dir / "inputs.npy")
    knife_pos = np.load(group_dir / "knife_pos.npy")
    dir_idx = np.load(group_dir / "dir_idx.npy").astype(np.int64)

    if raw_inputs.ndim != 3 or raw_inputs.shape[1:] != (N, N):
        raise ValueError(f"inputs 的形状应为 (C, {N}, {N})；当前为 {raw_inputs.shape}。")
    channels = raw_inputs.shape[0]
    if knife_pos.shape != (channels,) or dir_idx.shape != (channels,):
        raise ValueError(
            "通道元数据形状不一致："
            f"inputs={raw_inputs.shape}, knife_pos={knife_pos.shape}, dir_idx={dir_idx.shape}"
        )

    if args.all_channels:
        selected = range(channels)
    else:
        if not 0 <= args.channel < channels:
            raise ValueError(f"通道编号必须在 0 到 {channels - 1} 之间；当前为 {args.channel}。")
        selected = (args.channel,)

    pupil_mask, xknife, yknife = make_grids()
    print(f"组目录：{group_dir}")
    print(f"GT 数据类型={np.load(group_dir / 'gt.npy', mmap_mode='r').dtype}；"
          f"输入数据类型={raw_inputs.dtype}；刀口位置数据类型={knife_pos.dtype}；"
          f"通道数={channels}")
    for channel in selected:
        report_channel(
            channel, gt, raw_inputs, knife_pos, dir_idx,
            pupil_mask, xknife, yknife,
        )


if __name__ == "__main__":
    main()
