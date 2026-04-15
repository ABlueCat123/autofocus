"""
L_contrast: 离焦感知对比损失
基于InfoNCE，使用离焦距离调制负样本权重
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    离焦感知对比损失 L_contrast

    公式:
        L = -(1/|P|) Σ_{(i,j)∈P} log(
            exp(sim(z_i, z_j) / τ)
            / Σ_{k≠i} w_ik · exp(sim(z_i, z_k) / τ)
        )

    其中:
        - z_i, z_j: anchor和positive的L2归一化投影特征
        - τ: 温度系数
        - w_ik = min(|z_i - z_k| / z_max, 1): Z距离越远的负样本权重越高
        - 正样本对P: 同一Z-stack中Z坐标差异小的图像对
    """

    def __init__(self, temperature: float = 0.07):
        """
        参数:
            temperature: InfoNCE温度系数 τ
        """
        super().__init__()
        self.temperature = temperature

    def forward(self, z_anchor: torch.Tensor, z_positive: torch.Tensor,
                z_negative: torch.Tensor,
                dz_pos: torch.Tensor = None,
                dz_neg: torch.Tensor = None) -> torch.Tensor:
        """
        参数:
            z_anchor: (B, D) anchor投影特征（已L2归一化）
            z_positive: (B, D) 正样本投影特征
            z_negative: (B, D) 负样本投影特征
            dz_pos: (B,) anchor与正样本的|Δz| (μm)，用于排除同stack近距离帧
            dz_neg: (B,) anchor与负样本的|Δz| (μm)，用于计算负样本权重
        返回:
            loss: 标量损失
        """
        B = z_anchor.size(0)

        # 正样本对的相似度
        pos_sim = torch.sum(z_anchor * z_positive, dim=-1) / self.temperature  # (B,)

        # 构造负样本池：显式负样本 + batch内cross-sample负样本
        # 1. 显式负样本相似度 (B,)
        explicit_neg_sim = torch.sum(z_anchor * z_negative, dim=-1) / self.temperature

        # 2. Batch内cross-sample负样本: anchor_i vs negative_j (B, B)
        cross_neg_sim = torch.mm(z_anchor, z_negative.t()) / self.temperature

        # ---------- Z距离加权 ----------
        if dz_neg is not None:
            # 确保float32类型一致
            dz_neg = dz_neg.float()

            # 估计z_max: batch内最大Δz
            z_max = dz_neg.max().clamp(min=1.0)

            # 显式负样本权重: w_ik = min(|Δz| / z_max, 1)
            explicit_w = (dz_neg / z_max).clamp(max=1.0)  # (B,)

            # Cross-sample负样本：不同batch样本来自不同Z-stack，
            # 视为"远距离"负样本，权重为1.0
            cross_w = torch.ones(B, B, device=z_anchor.device)

            # 对角线位置使用显式负样本权重
            cross_w[range(B), range(B)] = explicit_w

            # 加权logits
            cross_neg_sim = cross_neg_sim + torch.log(cross_w + 1e-8)

        # 拼接: [pos_sim(1), cross_neg_sim(B)]
        logits = torch.cat([pos_sim.unsqueeze(1), cross_neg_sim], dim=1)  # (B, B+1)

        # 目标：第0位是正样本
        labels = torch.zeros(B, dtype=torch.long, device=z_anchor.device)

        loss = F.cross_entropy(logits, labels)
        return loss
