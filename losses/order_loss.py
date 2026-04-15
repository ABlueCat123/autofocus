"""
L_order: 有序Triplet损失
确保特征空间中的距离保持Z轴方向的有序性（区分"上方离焦"和"下方离焦"）
"""
import torch
import torch.nn as nn


class OrderLoss(nn.Module):
    """
    有序Triplet损失 L_order

    核心功能: 保持特征空间中Z轴方向的有序关系。

    给定三元组 (anchor, pos, neg)，利用它们的Z坐标关系:
        如果 pos 在Z轴上比 neg 离 anchor 更近（不区分方向），
        则要求 d(f_anchor, f_pos) < d(f_anchor, f_neg)

    方向敏感性增强:
        同时利用Z坐标的符号信息（相对于焦面的方向），
        对"同方向近距离对"和"跨方向远距离对"施加不同的margin。
        跨方向的对（一个在焦面上方，一个在焦面下方）应有更大的特征距离间隔。
    """

    def __init__(self, margin: float = 0.2):
        """
        参数:
            margin: 基础margin
        """
        super().__init__()
        self.margin = margin

    def forward(self, features_anchor: torch.Tensor,
                features_pos: torch.Tensor,
                features_neg: torch.Tensor,
                dz_pos: torch.Tensor,
                dz_neg: torch.Tensor,
                z_anchor: torch.Tensor = None,
                z_pos: torch.Tensor = None,
                z_neg: torch.Tensor = None) -> torch.Tensor:
        """
        参数:
            features_anchor: (B, D) anchor特征
            features_pos: (B, D) 正样本特征（Z距离较近）
            features_neg: (B, D) 负样本特征（Z距离较远）
            dz_pos: (B,) |z_anchor - z_pos|
            dz_neg: (B,) |z_anchor - z_neg|
            z_anchor: (B,) anchor的绝对Z坐标（用于方向判断）
            z_pos: (B,) 正样本的绝对Z坐标
            z_neg: (B,) 负样本的绝对Z坐标
        返回:
            loss: 标量
        """
        # 特征距离
        d_pos = torch.norm(features_anchor - features_pos, dim=-1)  # (B,)
        d_neg = torch.norm(features_anchor - features_neg, dim=-1)  # (B,)

        # 基础margin: 按离焦量比值缩放
        ratio = (dz_neg.float() - dz_pos.float()) / (dz_neg.float() + 1e-8)
        dynamic_margin = self.margin * ratio  # (B,)

        # 方向敏感性增强: 如果提供了绝对Z坐标
        if z_anchor is not None and z_pos is not None and z_neg is not None:
            # 判断pos和neg是否在anchor的同一侧（同方向离焦）
            sign_pos = torch.sign(z_pos.float() - z_anchor.float())  # +1或-1
            sign_neg = torch.sign(z_neg.float() - z_anchor.float())
            # 跨方向时（符号不同），加大margin（鼓励更大的特征间隔）
            cross_direction = (sign_pos * sign_neg < 0).float()  # 1=跨方向, 0=同方向
            direction_boost = 1.0 + 0.5 * cross_direction  # 跨方向时margin×1.5
            dynamic_margin = dynamic_margin * direction_boost

        # Triplet loss
        loss = torch.clamp(d_pos - d_neg + dynamic_margin, min=0).mean()
        return loss
