import torch
import numpy as np
from config import D, R, WAVELENGTH, N

class DifferentiableFoucaultPropagator(torch.nn.Module):
    """实现可微的傅科传播、焦面刀口遮挡和回传至像面的强度计算。"""
    def __init__(self):
        super().__init__()
        self.D = D
        self.R = R
        self.wavelength = WAVELENGTH
        self.N = N
        
        # ==========================================================
        # 坐标与掩膜生成：严格对齐底层 numpy 生成方式
        # ==========================================================
        # 1. 用 NumPy 构造与数据生成器相同的光瞳坐标和圆形孔径掩膜。
        # 为了保持坐标系绝对一致，此处用 numpy 生成后再转 tensor。
        x_coords = np.linspace(-D/2, D/2, N)
        y_coords = np.linspace(D/2, -D/2, N)
        xp_grid, yp_grid = np.meshgrid(x_coords, y_coords, indexing='xy')
        mask_np = (xp_grid**2 + yp_grid**2) <= (D/2)**2
        
        # 2. 生成焦平面坐标；符号、采样间隔与生成端保持一致。
        dx = D / N
        dy = D / N
        freq_x = (np.arange(N) - N // 2) / (N * dx)
        freq_y = (np.arange(N) - N // 2) / (N * dy)
        x_knife_np, y_knife_np = np.meshgrid(
            freq_x * WAVELENGTH * R,
            -freq_y * WAVELENGTH * R  # demo.py 中此处有负号，必须保留
        )
        
        # 3. 坐标网格及刀口位置均保留 float64 后再比较，避免舍入使刀口
        #    附近的离散采样点从边界一侧变成“恰好相等”。
        self.register_buffer('mask', torch.from_numpy(mask_np).float())
        self.register_buffer('x_knife', torch.from_numpy(x_knife_np.astype(np.float64, copy=False)))
        self.register_buffer('y_knife', torch.from_numpy(y_knife_np.astype(np.float64, copy=False)))

    def forward(self, phase_cycles, dir_idx, knife_pos_mm):
        """
        使用硬刀口掩膜进行傅科前向传播。刀口位置仅用于离散遮挡判断，
        不对其求梯度；波前相位仍可通过 FFT 传播路径反向传播。

        参数:
            phase_cycles: (B, 1, H, W) 预测的波前相位，单位：波长（cycles）
            dir_idx: (B, C) 每幅阴影图对应的刀口方向 (0:hd, 1:hu, 2:vl, 3:vr)
            knife_pos_mm: (B, C) 每幅阴影图对应的刀口位置，单位：毫米（mm）
        返回:
            intensity: (B, C, H, W) 模拟出的各方向傅科阴影图
        """
        if phase_cycles.ndim != 4 or phase_cycles.shape[1:] != (1, self.N, self.N):
            raise ValueError(
                f"phase_cycles 的形状应为 (B, 1, {self.N}, {self.N})；"
                f"当前为 {tuple(phase_cycles.shape)}。"
            )
        B = phase_cycles.shape[0]
        if self.x_knife.dtype != torch.float64 or self.y_knife.dtype != torch.float64:
            raise TypeError(
                "刀口坐标缓存必须保持 float64；可以移动模块所在设备（例如 propagator.to(device)），"
                "但不要将其转换为其他浮点精度。"
            )
        if knife_pos_mm.dtype != torch.float64:
            raise TypeError(
                "knife_pos_mm 必须是重新生成数据集中的 float64；将旧 float32 刀口位置转为双精度，"
                "无法恢复已经丢失的边界侧信息。"
            )
        if dir_idx.ndim != 2 or knife_pos_mm.shape != dir_idx.shape:
            raise ValueError(
                f"dir_idx 和 knife_pos_mm 的形状应相同，均为 (B, C)；"
                f"当前分别为 {tuple(dir_idx.shape)} 和 {tuple(knife_pos_mm.shape)}。"
            )
        if dir_idx.shape[0] != B:
            raise ValueError(f"元数据批次大小必须与波前批次大小 {B} 相同。")
        channels = dir_idx.shape[1]
        if channels < 1:
            raise ValueError("至少需要一个方向/刀口通道。")
        if torch.any((dir_idx < 0) | (dir_idx > 3)):
            raise ValueError("dir_idx 的取值必须是 0、1、2 或 3。")
        
        # 将固定光瞳掩膜扩展到可与批次波前广播的形状。
        mask = self.mask.unsqueeze(0).unsqueeze(0).float()
        
        # ==========================================================
        # 1. 构建出瞳复振幅：单位振幅乘以由相位得到的复指数。
        # ==========================================================
        U1 = mask * torch.exp(1j * 2 * torch.pi * phase_cycles.float())
        
        # ==========================================================
        # 2. 夫琅禾费衍射传播；shift 操作用于对齐中心采样坐标与 FFT 原点。
        # ==========================================================
        # ifftshift: 将光瞳中心从图像中心移到左上角 (0,0)
        # fft2: 执行二维傅里叶变换 (代表衍射到焦平面)
        # fftshift: 将零频移回图像中心，方便后续与刀口坐标对齐
        U1_shifted = torch.fft.ifftshift(U1, dim=(-2, -1))
        U2 = torch.fft.fftshift(torch.fft.fft2(U1_shifted, norm='ortho'), dim=(-2, -1)) # (B, 1, H, W)
        
        # 将焦平面复振幅扩展到当前批次的 C 个方向/刀口通道
        U2 = U2.expand(-1, channels, -1, -1)
        
        # ==========================================================
        # 3. 按每个样本、每个方向的位置构造刀口二值掩膜。
        # ==========================================================
        # 调整形状方便后续广播：(B, C) -> (B, C, 1, 1)
        pos = knife_pos_mm.to(device=phase_cycles.device).view(B, channels, 1, 1)
        d = dir_idx.to(device=phase_cycles.device).view(B, channels, 1, 1)
        
        x_c = self.x_knife.unsqueeze(0).unsqueeze(0) # (1, 1, H, W), float64
        y_c = self.y_knife.unsqueeze(0).unsqueeze(0) # (1, 1, H, W), float64
        
        # 判断当前通道使用的是 y 轴 (hd/hu) 还是 x 轴 (vl/vr)
        is_y = (d == 0) | (d == 1)
        coord = torch.where(is_y, y_c, x_c)
        
        # 判断当前通道是“大于透光” (hu/vr) 还是“小于透光” (hd/vl)
        # 通过统一符号，确保所有方向的“透光区域”对应的差值都是正数
        is_greater = (d == 1) | (d == 3)
        # 保持与生成器一致的严格比较语义：相等的采样点不透光。
        # 比较完成后再转成传播场的 float32 精度，不让边界坐标参与降精度。
        knife_mask = torch.where(is_greater, coord > pos, coord < pos)
        
        # ==========================================================
        # 4. 施加刀口遮挡，并逆传播回像面。
        # ==========================================================
        U2_masked = U2 * knife_mask.to(dtype=U2.real.dtype)
        
        # ifftshift: 将焦平面中心移回左上角
        # ifft2: 执行逆傅里叶变换
        # fftshift: 将空间域中心移回图像中心
        U2_masked_shifted = torch.fft.ifftshift(U2_masked, dim=(-2, -1))
        U3 = torch.fft.fftshift(torch.fft.ifft2(U2_masked_shifted, norm='ortho'), dim=(-2, -1))
        
        # ==========================================================
        # 5. 复振幅模平方得到强度；光瞳外按成像几何置零。
        # ==========================================================
        intensity = (U3.abs() ** 2).real # (B, C, H, W)
        intensity = intensity * mask      # 圆外物理上无光，置零
        
        return intensity
