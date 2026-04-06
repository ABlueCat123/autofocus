"""
L_physics = L_mono + α₂·L_OTF: 物理信息损失

双层设计:
    L_mono: 单调性损失（核心，不依赖PSF模型）
        - 确保特征距离随离焦量单调递增
    L_OTF: OTF能量一致性损失（辅助软引导 + 可学习残差 g_φ）
        - 引导特征空间距离与OTF解析能量对齐
"""
import torch
import torch.nn as nn
import numpy as np
from utils.optics import compute_otf_energy


class MonotonicityLoss(nn.Module):
    """
    单调性损失 L_mono

    核心物理约束: 离焦越大 → 特征距离越大
    对于三元组 (z_a, z_near, z_far)，其中 |z_a - z_near| < |z_a - z_far|:
        L_mono = max(0, d(f_a, f_near) - d(f_a, f_far) + margin)

    其中 d 为特征空间的欧氏距离
    """

    def __init__(self, margin: float = 0.1):
        """
        参数:
            margin: 单调性margin
        """
        super().__init__()
        self.margin = margin

    def forward(self, features_anchor: torch.Tensor,
                features_near: torch.Tensor,
                features_far: torch.Tensor) -> torch.Tensor:
        """
        参数:
            features_anchor: (B, D) anchor骨干特征
            features_near: (B, D) 离焦较近的样本特征
            features_far: (B, D) 离焦较远的样本特征
        返回:
            loss: 标量
        """
        # 特征空间欧氏距离
        d_near = torch.norm(features_anchor - features_near, dim=-1)  # (B,)
        d_far = torch.norm(features_anchor - features_far, dim=-1)    # (B,)

        # hinge loss: 希望 d_near < d_far
        loss = torch.clamp(d_near - d_far + self.margin, min=0).mean()
        return loss


class OTFLoss(nn.Module):
    """
    OTF能量一致性损失 L_OTF

    辅助软引导: 特征空间距离应与OTF能量差成正比
        L_OTF = MSE( ||f_a - f_b||, |E_OTF(Δz_a) - E_OTF(Δz_b)| + g_φ(Δz) )

    其中:
        - E_OTF(Δz) 是OTF解析能量
        - g_φ(Δz) 是可学习残差补偿
        - Δz = |z_a - z_b|

    作为辅助损失使用（权重α₂较小），即使OTF模型不精确也不会主导训练
    """

    def __init__(self, residual_net: nn.Module = None,
                 wavelength: float = 0.55, NA: float = 0.75, n: float = 1.0):
        """
        参数:
            residual_net: 残差补偿网络 g_φ（可选，None则不使用残差）
            wavelength, NA, n: 光学参数
        """
        super().__init__()
        self.residual_net = residual_net
        self.wavelength = wavelength
        self.NA = NA
        self.n = n

        # 预计算OTF能量查找表（加速训练）
        self._build_lut()

    def _build_lut(self, z_max: float = 200.0, n_points: int = 2000):
        """构建OTF能量查找表"""
        z_values = np.linspace(0, z_max, n_points)
        energies = np.array([compute_otf_energy(z, self.wavelength, self.NA, self.n)
                             for z in z_values])
        # 归一化到[0, 1]
        e_max = energies.max()
        if e_max > 0:
            energies = energies / e_max

        self.register_buffer('lut_z', torch.from_numpy(z_values).float())
        self.register_buffer('lut_energy', torch.from_numpy(energies).float())

    def _lookup_energy(self, dz: torch.Tensor) -> torch.Tensor:
        """通过线性插值查找OTF能量"""
        dz_abs = dz.abs()
        # 线性插值
        idx_float = dz_abs / (self.lut_z[-1] / (len(self.lut_z) - 1))
        idx_float = torch.clamp(idx_float, 0, len(self.lut_z) - 2)
        idx_low = idx_float.long()
        idx_high = idx_low + 1
        frac = idx_float - idx_low.float()
        energy = self.lut_energy[idx_low] * (1 - frac) + self.lut_energy[idx_high] * frac
        return energy

    def forward(self, features_a: torch.Tensor, features_b: torch.Tensor,
                z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """
        参数:
            features_a, features_b: (B, D) 两个样本的骨干特征
            z_a, z_b: (B,) 两个样本的z位置 (μm)
        返回:
            loss: 标量
        """
        # 确保float32类型一致
        z_a = z_a.float()
        z_b = z_b.float()

        # 特征空间距离
        feat_dist = torch.norm(features_a - features_b, dim=-1)  # (B,)

        # OTF能量差（target）
        energy_a = self._lookup_energy(z_a)
        energy_b = self._lookup_energy(z_b)
        energy_diff = (energy_a - energy_b).abs()  # (B,)

        # 可学习残差补偿
        if self.residual_net is not None:
            dz = (z_a - z_b).abs().float()
            residual = self.residual_net(dz)  # (B,)
            target = energy_diff + residual
        else:
            target = energy_diff

        # 归一化特征距离到相似尺度
        feat_dist_norm = feat_dist / (feat_dist.detach().max() + 1e-8)
        target_norm = target / (target.detach().max() + 1e-8)

        loss = nn.functional.mse_loss(feat_dist_norm, target_norm)
        return loss


class PhysicsLoss(nn.Module):
    """
    组合物理损失: L_physics = L_mono + α₂·L_OTF
    """

    def __init__(self, residual_net: nn.Module = None,
                 alpha2: float = 0.3, mono_margin: float = 0.1,
                 wavelength: float = 0.55, NA: float = 0.75, n: float = 1.0):
        super().__init__()
        self.mono_loss = MonotonicityLoss(margin=mono_margin)
        self.otf_loss = OTFLoss(residual_net, wavelength, NA, n)
        self.alpha2 = alpha2

    def forward(self, features_anchor, features_near, features_far,
                z_anchor, z_near, z_far):
        """
        参数:
            features_*: (B, D) 骨干特征
            z_*: (B,) z位置
        返回:
            total_loss, mono_loss, otf_loss
        """
        l_mono = self.mono_loss(features_anchor, features_near, features_far)
        l_otf = self.otf_loss(features_anchor, features_far, z_anchor, z_far)
        total = l_mono + self.alpha2 * l_otf
        return total, l_mono, l_otf
