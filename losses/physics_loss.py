"""
L_physics = L_mono + α₂·L_OTF: 物理信息损失

双层设计:
    L_mono: 单调性损失（核心，不依赖PSF模型）
        - 确保特征距离随离焦量单调递增
    L_OTF: OTF距离一致性损失（辅助软引导 + 可学习残差 g_φ）
        - 引导特征空间距离与理论OTF函数L2距离对齐
"""
import torch
import torch.nn as nn
import numpy as np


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
    OTF距离一致性损失 L_OTF

    按方案公式:
        L_OTF = (1/|Q|) Σ_{(i,j)∈Q} ( ||f_i - f_j||_2 - γ · D̂_PSF(Δz_i, Δz_j) )^2

    其中:
        - D̂_PSF(Δz_i, Δz_j) = D_PSF(Δz_i, Δz_j) + g_φ(Δz_i, Δz_j)
        - D_PSF = ||OTF(Δz_i) - OTF(Δz_j)||_2  （OTF函数的L2距离）
        - g_φ 为可学习残差补偿网络
        - γ 为缩放系数

    OTF函数L2距离通过查找表实现（预计算并缓存）
    """

    def __init__(self, residual_net: nn.Module = None,
                 wavelength: float = 0.55, NA: float = 0.75, n: float = 1.0,
                 gamma: float = 1.0):
        """
        参数:
            residual_net: 残差补偿网络 g_φ（可选，None则不使用残差）
            wavelength, NA, n: 光学参数
            gamma: 缩放系数，使物理距离与特征距离在同一量级
        """
        super().__init__()
        self.residual_net = residual_net
        self.wavelength = wavelength
        self.NA = NA
        self.n = n
        self.gamma = gamma

        # 预计算OTF向量查找表
        self._build_otf_lut()

    def _build_otf_lut(self, z_max: float = 200.0, n_points: int = 500,
                       freq_samples: int = 64):
        """
        构建OTF向量查找表：对每个离焦量Δz，存储离散化的OTF向量

        D_PSF(Δz_i, Δz_j) = ||OTF_vec(Δz_i) - OTF_vec(Δz_j)||_2
        """
        z_values = np.linspace(0, z_max, n_points)

        # 构建频率网格（一维径向采样足够计算L2距离）
        f_cutoff = 2.0 * self.NA / self.wavelength
        rho = np.linspace(0, 1, freq_samples)  # 归一化径向频率

        # 为每个Δz计算OTF径向剖面
        otf_profiles = np.zeros((n_points, freq_samples), dtype=np.float32)
        for i, dz in enumerate(z_values):
            W20 = dz * self.n * (1.0 - np.sqrt(1.0 - (self.NA / self.n) ** 2)) / self.wavelength
            otf_infocus = np.where(
                rho < 1.0,
                (2.0 / np.pi) * (np.arccos(rho.clip(0, 1 - 1e-8)) -
                                  rho * np.sqrt(np.maximum(1.0 - rho ** 2, 0))),
                0.0
            )
            defocus_mod = np.sinc(W20 * rho ** 2)
            otf_profiles[i] = otf_infocus * defocus_mod

        self.register_buffer('lut_z', torch.from_numpy(z_values).float())
        self.register_buffer('lut_otf', torch.from_numpy(otf_profiles).float())
        self.z_step = z_max / (n_points - 1)

    def _lookup_otf_vector(self, dz: torch.Tensor) -> torch.Tensor:
        """通过线性插值查找OTF向量"""
        dz_abs = dz.abs()
        idx_float = dz_abs / self.z_step
        idx_float = torch.clamp(idx_float, 0, len(self.lut_z) - 2)
        idx_low = idx_float.long()
        idx_high = idx_low + 1
        frac = (idx_float - idx_low.float()).unsqueeze(-1)  # (B, 1)
        otf_low = self.lut_otf[idx_low]   # (B, freq_samples)
        otf_high = self.lut_otf[idx_high]  # (B, freq_samples)
        return otf_low * (1 - frac) + otf_high * frac  # (B, freq_samples)

    def forward(self, features_a: torch.Tensor, features_b: torch.Tensor,
                z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """
        参数:
            features_a, features_b: (B, D) 两个样本的骨干特征
            z_a, z_b: (B,) 两个样本的z位置（相对焦面的离焦量）(μm)
        返回:
            loss: 标量
        """
        z_a = z_a.float()
        z_b = z_b.float()

        # 特征空间距离
        feat_dist = torch.norm(features_a - features_b, dim=-1)  # (B,)

        # OTF函数L2距离: D_PSF = ||OTF(Δz_a) - OTF(Δz_b)||_2
        otf_a = self._lookup_otf_vector(z_a)  # (B, freq_samples)
        otf_b = self._lookup_otf_vector(z_b)  # (B, freq_samples)
        d_psf = torch.norm(otf_a - otf_b, dim=-1)  # (B,)

        # 可学习残差补偿: D̂_PSF = D_PSF + g_φ(Δz_a, Δz_b)
        if self.residual_net is not None:
            residual = self.residual_net(z_a, z_b)  # (B,)
            d_psf_hat = d_psf + residual
        else:
            d_psf_hat = d_psf

        # 使用γ缩放系数对齐物理距离与特征距离的量级，避免batch-dependent归一化
        target = self.gamma * d_psf_hat
        loss = nn.functional.mse_loss(feat_dist, target.detach())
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
        # OTF损失覆盖 anchor-far 和 anchor-near 两对
        l_otf_far = self.otf_loss(features_anchor, features_far, z_anchor, z_far)
        l_otf_near = self.otf_loss(features_anchor, features_near, z_anchor, z_near)
        l_otf = (l_otf_far + l_otf_near) / 2.0
        total = l_mono + self.alpha2 * l_otf
        return total, l_mono, l_otf
