"""用已知波前 GT 检查傅科物理前向传播与数据集阴影图的一致性。"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from config import DATA_ROOT
from dataset import FoucaultGroupDataset, discover_groups
from physics import DifferentiableFoucaultPropagator

def test_ideal_phy_loss():
    """将真实 GT 输入传播器，估算数据生成流程可达到的物理误差下限。"""
    print(">>> 正在检测物理前向模型的理论误差下限……")
    
    # 只取排序后的前 16 组作快速诊断；完整审计由实验模块另行执行。
    groups = discover_groups(DATA_ROOT)[:16]
    if not groups:
        raise RuntimeError(f"在 {DATA_ROOT} 下没有找到有效的数据组。")
    dataset = FoucaultGroupDataset(groups, include_gt=True)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False)
    
    # 实例化硬刀口传播器；GT 仅用于验证物理模型，不是网络训练步骤。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    propagator = DifferentiableFoucaultPropagator().to(device)
    
    total_ideal_loss = 0.0
    total_batches = 0
    vis_data = None

    with torch.no_grad():
        for batch_idx, (_norm, raw_inputs, knife_pos, dir_idx, _names, gt) in enumerate(dataloader):
            raw_inputs = raw_inputs.to(device)  # (B, 4, H, W)
            gt = gt.to(device)                  # (B, 1, H, W)
            knife_pos = knife_pos.to(device)    # (B, 4)
            dir_idx = dir_idx.to(device)        # (B, 4)
            
            # 将真实波前作为已知输入，检查传播器能否重现对应的观测强度。
            sim = propagator(gt, dir_idx, knife_pos)
            
            # 计算四通道强度图的整体 L1 误差，作为数据集级快速汇总。
            batch_phy_loss = F.l1_loss(sim, raw_inputs)
            
            print(f"批次 {batch_idx + 1} 的理想物理损失：{batch_phy_loss.item():.6f}")
            total_ideal_loss += batch_phy_loss.item()
            total_batches += 1
            
            # 保存首批次首个样本的第 0 通道，用于查看观测、模拟和差值。
            if batch_idx == 0 and vis_data is None:
                vis_data = {
                    'sim': sim[0, 0].cpu().numpy(),         # 只取第 0 个通道 (hd) 展示
                    'inp': raw_inputs[0, 0].cpu().numpy()   # 对应的真实阴影图
                }

    avg_ideal_loss = total_ideal_loss / total_batches
    print("\n" + "="*50)
    print(f"平均理想物理损失（纯硬掩膜）：{avg_ideal_loss:.6f}")
    
    if avg_ideal_loss < 0.05:
        print("✅ 结论：理论误差下限极低，表明纯硬掩膜前向模型与数据生成高度一致。")
        print("   （训练时物理损失降到 0.02～0.03 即说明已完美收敛。）")
    else:
        print("⚠️ 结论：理论误差下限偏高，请检查物理坐标、符号或单位是否对齐。")
    print("="*50)

    # 绘制观测强度、模拟强度和两者绝对差值，并保存首个样本的对比图。
    if vis_data is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("Pure Hard-Mask Physics Verification", fontsize=16)
        
        inp = vis_data['inp']
        sim = vis_data['sim']
        
        axes[0].imshow(inp, cmap='gray'); axes[0].set_title('Observed Shadowgram (Channel 0)')
        axes[1].imshow(sim, cmap='gray'); axes[1].set_title('Simulated from GT (Hard Mask)')
        axes[2].imshow(np.abs(inp - sim), cmap='hot'); axes[2].set_title('Absolute Difference')
        
        plt.tight_layout()
        save_path = "debug_phy_visual.png"
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"\n✅ 对比图已保存至: {os.path.abspath(save_path)}")

if __name__ == "__main__":
    test_ideal_phy_loss()
