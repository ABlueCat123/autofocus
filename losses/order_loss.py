"""
L_order: 有序Triplet损失
确保特征空间中的距离保持离焦量的有序性
"""
import torch
import torch.nn as nn


class OrderLoss(nn.Module):
    """
    有序Triplet损失 L_order

    给定三个样本 (a, p, n)，其离焦量满足 |Δz_a - Δz_p| < |Δz_a - Δz_n|:
        L_order = max(0, d(f_a, f_p) - d(f_a, f_n) + margin · (|Δz_n| - |Δz_p|) / |Δz_n|)

    与标准triplet loss的区别:
        - margin根据离焦量差异动态调整（离焦差越大，要求的间隔越大）
        - 使用离焦量比值缩放，避免绝对值差异过大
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
                dz_neg: torch.Tensor) -> torch.Tensor:
        """
        参数:
            features_anchor: (B, D) anchor特征
            features_pos: (B, D) 正样本特征（离焦近）
            features_neg: (B, D) 负样本特征（离焦远）
            dz_pos: (B,) |Δz_anchor - Δz_pos|
            dz_neg: (B,) |Δz_anchor - Δz_neg|
        返回:
            loss: 标量
        """
        # 特征距离
        d_pos = torch.norm(features_anchor - features_pos, dim=-1)  # (B,)
        d_neg = torch.norm(features_anchor - features_neg, dim=-1)  # (B,)

        # 动态margin: 离焦差越大，要求间隔越大
        ratio = (dz_neg.float() - dz_pos.float()) / (dz_neg.float() + 1e-8)
        dynamic_margin = self.margin * ratio  # (B,)

        # Triplet loss
        loss = torch.clamp(d_pos - d_neg + dynamic_margin, min=0).mean()
        return loss
