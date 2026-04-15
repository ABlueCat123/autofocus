"""
PI-CL总损失: L_PI-CL = α₁·L_contrast + L_physics + α₃·L_order
其中 L_physics = L_mono + α₂·L_OTF
"""
import torch
import torch.nn as nn

from losses.contrastive_loss import ContrastiveLoss
from losses.physics_loss import PhysicsLoss
from losses.order_loss import OrderLoss


class PICLLoss(nn.Module):
    """
    PI-CL 总损失

    L_PI-CL = α₁·L_contrast + L_mono + α₂·L_OTF + α₃·L_order

    各分量作用:
        L_contrast: InfoNCE对比损失，学习离焦感知表征
        L_mono: 单调性约束，核心物理损失
        L_OTF: OTF能量对齐，辅助软引导
        L_order: 有序triplet，保持特征空间距离序关系
    """

    def __init__(self, residual_net: nn.Module = None,
                 alpha1: float = 1.0, alpha2: float = 0.3, alpha3: float = 0.5,
                 temperature: float = 0.07,
                 mono_margin: float = 0.1, order_margin: float = 0.2,
                 wavelength: float = 0.55, NA: float = 0.75, n: float = 1.0):
        """
        参数:
            residual_net: OTF残差补偿网络 g_φ
            alpha1: L_contrast权重
            alpha2: L_OTF权重
            alpha3: L_order权重
            temperature: InfoNCE温度
            mono_margin: 单调性margin
            order_margin: 有序triplet margin
            wavelength, NA, n: 光学参数
        """
        super().__init__()
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.alpha3 = alpha3

        self.contrast_loss = ContrastiveLoss(temperature)
        self.physics_loss = PhysicsLoss(
            residual_net, alpha2, mono_margin, wavelength, NA, n
        )
        self.order_loss = OrderLoss(order_margin)

    def forward(self, projections_anchor, projections_pos, projections_neg,
                features_anchor, features_pos, features_neg,
                z_anchor, z_pos, z_neg,
                dz_pos, dz_neg):
        """
        参数:
            projections_*: (B, proj_dim) 投影特征（用于对比损失）
            features_*: (B, feat_dim) 骨干特征（用于物理损失和有序损失）
            z_*: (B,) z位置
            dz_pos: (B,) 正样本Δz
            dz_neg: (B,) 负样本Δz
        返回:
            total_loss, loss_dict
        """
        # 对比损失（传入Δz用于负样本加权）
        l_contrast = self.contrast_loss(projections_anchor, projections_pos,
                                        projections_neg,
                                        dz_pos=dz_pos, dz_neg=dz_neg)

        # 物理损失（L_mono + α₂·L_OTF）
        l_physics, l_mono, l_otf = self.physics_loss(
            features_anchor, features_pos, features_neg,
            z_anchor, z_pos, z_neg
        )

        # 有序triplet损失（传入Z坐标实现方向敏感性）
        l_order = self.order_loss(features_anchor, features_pos, features_neg,
                                  dz_pos, dz_neg,
                                  z_anchor=z_anchor, z_pos=z_pos, z_neg=z_neg)

        # 总损失
        total = self.alpha1 * l_contrast + l_physics + self.alpha3 * l_order

        loss_dict = {
            'total': total.item(),
            'contrast': l_contrast.item(),
            'mono': l_mono.item(),
            'otf': l_otf.item(),
            'order': l_order.item(),
            'physics': l_physics.item(),
        }

        return total, loss_dict
