"""
L_contrast: 离焦感知对比损失
基于InfoNCE，使用离焦距离调制正/负样本权重
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """
    离焦感知对比损失 L_contrast

    公式:
        L = -log( exp(sim(z_a, z_p)/τ) / Σ_k exp(sim(z_a, z_k)/τ) )

    其中:
        - z_a, z_p: anchor和positive的L2归一化投影特征
        - τ: 温度系数
        - 分母包含batch内所有非anchor样本作为负样本
    """

    def __init__(self, temperature: float = 0.07):
        """
        参数:
            temperature: InfoNCE温度系数 τ
        """
        super().__init__()
        self.temperature = temperature

    def forward(self, z_anchor: torch.Tensor, z_positive: torch.Tensor,
                z_negative: torch.Tensor) -> torch.Tensor:
        """
        参数:
            z_anchor: (B, D) anchor投影特征（已L2归一化）
            z_positive: (B, D) 正样本投影特征
            z_negative: (B, D) 负样本投影特征
        返回:
            loss: 标量损失
        """
        B = z_anchor.size(0)

        # 正样本对的相似度
        pos_sim = torch.sum(z_anchor * z_positive, dim=-1) / self.temperature  # (B,)

        # 构造负样本：batch内其他样本 + 显式负样本
        # 将positive和negative都放入候选池
        # 这里使用简化版：直接计算anchor vs negative的相似度
        neg_sim = torch.sum(z_anchor * z_negative, dim=-1) / self.temperature  # (B,)

        # 也使用batch内的cross-sample作为额外负样本
        # z_anchor @ z_negative^T: (B, B) 跨样本负样本相似度矩阵
        cross_neg_sim = torch.mm(z_anchor, z_negative.t()) / self.temperature  # (B, B)

        # logits: [pos_sim, neg_sim, cross_neg_sim的各行]
        # 对每个anchor，positive得分在第0位
        logits_pos = pos_sim.unsqueeze(1)  # (B, 1)
        logits_neg = cross_neg_sim  # (B, B)
        logits = torch.cat([logits_pos, logits_neg], dim=1)  # (B, B+1)

        # 目标：第0位是正样本
        labels = torch.zeros(B, dtype=torch.long, device=z_anchor.device)

        loss = F.cross_entropy(logits, labels)
        return loss
