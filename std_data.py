import numpy as np
import os
from tqdm import tqdm
from config import DATA_ROOT, N

def compute_masked_stats():
    """流式统计默认数据集的光瞳内输入强度，仅用于整体数据诊断。"""
    # 1. 找到所有名称以 group_ 开头的数据目录。
    group_dirs = sorted([os.path.join(DATA_ROOT, d) for d in os.listdir(DATA_ROOT) 
                         if d.startswith('group_') and os.path.isdir(os.path.join(DATA_ROOT, d))])
    
    if not group_dirs:
        print(f"未在 {DATA_ROOT} 找到有效数据。")
        return

    # 2. 读取第一组的掩膜；当前脚本假设各组的光瞳掩膜相同。
    mask_path = os.path.join(group_dirs[0], 'mask.npy')
    if not os.path.exists(mask_path):
        # 如果数据中没有 mask.npy，则按已有默认参数构造圆形掩膜作为兜底。
        print("警告：未找到 mask.npy，将根据 D=400、N=256 生成圆形掩膜。")
        y, x = np.meshgrid(np.linspace(-1, 1, N), np.linspace(-1, 1, N))
        mask = (x**2 + y**2) <= 1.0
    else:
        mask = np.load(mask_path)
    
    print(f"开始计算光瞳内全局统计量，共找到 {len(group_dirs)} 组数据……")
    print(f"每张图的光瞳内有效像素数：{mask.sum()}（占全图 {mask.sum()/mask.size*100:.1f}%）")

    # 3. 逐组累加统计量，避免将整个数据集一次性读入内存。
    total_sum = 0.0
    total_sq_sum = 0.0
    total_count = 0

    for gdir in tqdm(group_dirs, desc="扫描数据"):
        path = os.path.join(gdir, 'inputs.npy')
        if not os.path.exists(path):
            continue
            
        data = np.load(path).astype(np.float64)  # (C, H, W)，统计时统一用双精度。
        
        # 仅提取光瞳内像素；data[:, mask] 的结果形状为 (C, 光瞳内像素数)。
        masked_data = data[:, mask] 
        
        # 将当前数据组的和、平方和及像素数累计到全局统计量。
        total_sum += np.sum(masked_data)
        total_sq_sum += np.sum(masked_data ** 2)
        total_count += masked_data.size

    if total_count == 0:
        print("未提取到有效像素，请检查数据和掩膜。")
        return

    # 4. 根据一阶、二阶矩计算全局均值和标准差；该脚本不负责训练归一化。
    global_mean = total_sum / total_count
    variance = (total_sq_sum / total_count) - (global_mean ** 2)
    # 防止浮点舍入误差使理论上非负的方差出现极小负数。
    variance = max(0.0, variance) 
    global_std = np.sqrt(variance)

    print("\n" + "="*50)
    print("✅ 光瞳内统计量计算完成（数据集整体诊断值）：")
    print("="*50)
    print(f"均值 = {global_mean:.6f}")
    print(f"标准差 = {global_std:.6f}")
    print("="*50)

    print("训练归一化参数应从当前实验的训练集划分单独计算，不要将该整体统计量用于验证集或测试集。")

    # 检查其他数据集时，可修改共享 DATA_ROOT，或为脚本增加路径参数。

if __name__ == '__main__':
    compute_masked_stats()
